#include "Processing/ScriptGenerator.h"
#include "Export/ImageExporter.h"

#include "Data/LayerTree.h"
#include "Kernels/BlendModes.cuh"
#include "Persistence/FileDialogs.h"
#include "Persistence/ProjectStore.h"
#include "Processing/LayerAdjustments.h"
#include "Script/CommandRegistry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <system_error>
#include <vector>

namespace Kui {

namespace {

using Kscript::CommandId;
using Kscript::CommandRegistry;
using Kscript::Language;
using Kscript::ValueType;

bool differs(float value, float neutral) {
    return std::fabs(value - neutral) > 1e-4f;
}

std::string number(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.4g", value);
    return text;
}

// Komut zinciri: hedef.a(1).b(2). Başına "metin yazi1 = " gibi bir ön ek alabilir.
class Chain {
public:
    Chain(Language scriptLanguage, std::string variable) : language(scriptLanguage), target(std::move(variable)) {}

    // mask: boş değilse son argüman olarak eklenir (maskeli ayar).
    void add(CommandId id, std::vector<std::string> arguments, const std::string& mask = {}) {
        if (!mask.empty()) arguments.push_back(mask);
        std::string call = std::string(".") + CommandRegistry::get(id).name(language) + "(";
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            if (i > 0) call += ", ";
            call += arguments[i];
        }
        calls.push_back(call + ")");
    }

    [[nodiscard]] bool empty() const { return calls.empty(); }
    void clear() { calls.clear(); }

    // Uzun zincirler alt satırlara bölünür (her satırda en çok 3 çağrı).
    void write(std::string& out, const std::string& indent, const std::string& prefix = {}, bool always = false) const {
        if (calls.empty() && !always) return;
        out += indent + prefix + target;
        const std::string continuation = indent + std::string(prefix.size() + target.size(), ' ');
        for (std::size_t i = 0; i < calls.size(); ++i) {
            if (i > 0 && i % 3 == 0) out += "\n" + continuation;
            out += calls[i];
        }
        out += "\n";
    }

private:
    Language language;
    std::string target;
    std::vector<std::string> calls;
};

const Kdata::Layer* background(const Kdata::WorkspaceStateData& state) {
    for (const Kdata::Layer& layer : state.layers.layers) {
        if (layer.isBackground) return &layer;
    }
    return nullptr;
}

const char* formatName(Kdata::ExportFormat format, int bitDepth, bool lossless) {
    switch (format) {
        case Kdata::ExportFormat::PNG: return bitDepth == 16 ? "png16" : "png";
        case Kdata::ExportFormat::TIFF: return bitDepth == 16 ? "tiff16" : "tiff";
        case Kdata::ExportFormat::JPEG: return "jpeg";
        case Kdata::ExportFormat::WEBP: return lossless ? "webp-lossless" : "webp";
        case Kdata::ExportFormat::BMP: return "bmp";
        case Kdata::ExportFormat::TGA: return "tga";
        case Kdata::ExportFormat::PDF: return "pdf";
        default: return "png";
    }
}

// Çok satırlı metin üç tırnakla yazılır; kapanış girintisiz kendi satırındadır, böylece metin aynen geri okunur.
std::string quoteText(const std::string& text) {
    const bool block = text.find('\n') != std::string::npos;
    std::string out = block ? "\"\"\"\n" : "\"";
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char next = i + 1 < text.size() ? text[i + 1] : (block ? '\n' : '"');
        // Ters bölü yalnızca kaçış sanılacağı yerde ikilenir ("C:\new" olduğu gibi kalır).
        if (text[i] == '\\' && (next == '\\' || next == '"')) out += '\\';
        if (text[i] == '"' && (!block || next == '"')) out += '\\';
        out += text[i];
    }
    return out + (block ? "\n\"\"\"" : "\"");
}

std::string name(CommandId id, Language language) {
    return CommandRegistry::get(id).name(language);
}

// fn(a, b, …) çağrısı
std::string call(CommandId id, Language language, const std::vector<std::string>& arguments) {
    std::string text = name(id, language) + "(";
    for (std::size_t i = 0; i < arguments.size(); ++i) text += (i > 0 ? ", " : "") + arguments[i];
    return text + ")";
}

std::string channel255(float value) {
    return std::to_string(static_cast<int>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f)));
}

bool isAxisRectangle(const Kutil::SelectionShape& shape) {
    if (shape.points.size() != 4) return false;
    const auto& p = shape.points;
    return (p[0].y == p[1].y && p[1].x == p[2].x && p[2].y == p[3].y && p[3].x == p[0].x) ||
           (p[0].x == p[1].x && p[1].y == p[2].y && p[2].x == p[3].x && p[3].y == p[0].y);
}

// Tek şekil: dikdörtgen → kutu, diğerleri → serbest (noktalar normalize).
std::string shapeExpression(const Kutil::SelectionShape& shape, Language language) {
    if (isAxisRectangle(shape)) {
        float left = 1.0f, top = 1.0f, right = 0.0f, bottom = 0.0f;
        for (const Kutil::RoiPoint& point : shape.points) {
            left = std::min(left, point.x); top = std::min(top, point.y);
            right = std::max(right, point.x); bottom = std::max(bottom, point.y);
        }
        return call(CommandId::MASK_BOX, language, {number(left), number(top), number(right), number(bottom)});
    }
    std::vector<std::string> values;
    for (const Kutil::RoiPoint& point : shape.points) {
        values.push_back(number(point.x));
        values.push_back(number(point.y));
    }
    return call(CommandId::MASK_FREEFORM, language, values);
}

// Seçim şekilleri sırasıyla birleştirilir: REPLACE yeniden başlatır, ADD / SUBTRACT / INTERSECT
// topla / eksilt / ortak olur.
std::string maskExpression(const std::vector<Kutil::SelectionShape>& shapes, float feather, Language language) {
    std::string expression;
    for (const Kutil::SelectionShape& shape : shapes) {
        if (!shape.isValid()) continue;
        const std::string piece = shapeExpression(shape, language);
        if (expression.empty() || shape.operation == Kutil::SelectionOperation::REPLACE) {
            if (shape.operation == Kutil::SelectionOperation::SUBTRACT || shape.operation == Kutil::SelectionOperation::INTERSECT) {
                if (expression.empty()) continue;   // boş seçimden çıkarma / kesişim boştur
            }
            expression = piece;
            continue;
        }
        CommandId operation = CommandId::MASK_UNION;
        if (shape.operation == Kutil::SelectionOperation::SUBTRACT) operation = CommandId::MASK_SUBTRACT;
        else if (shape.operation == Kutil::SelectionOperation::INTERSECT) operation = CommandId::MASK_INTERSECT;
        expression += "." + call(operation, language, {piece});
    }
    if (!expression.empty() && feather > 0.0f) expression += "." + call(CommandId::MASK_FEATHER, language, {number(feather)});
    return expression;
}

std::string declaration(ValueType type, const std::string& variable, Language language) {
    return std::string(Kscript::typeKeyword(type, language)) + " " + variable + " = ";
}

// Satır sonu yorumu yerine ayrı yorum satırı
void comment(std::string& out, const std::string& indent, const std::string& text) {
    out += indent + "# " + text + "\n";
}

} // namespace

bool ScriptGenerator::hasEdits(const Kdata::WorkspaceStateData& state) {
    if (state.crop.isCropped()) return true;
    if (state.layers.layers.size() > 1) return true;
    const Kdata::Layer* base = background(state);
    return base != nullptr && !base->adjustments.empty();
}

std::string ScriptGenerator::fromWorkspace(const Kdata::WorkspaceStateData& state, Language language) {
    if (!hasEdits(state)) return {};

    const bool english = language == Language::ENGLISH;
    const std::string image = english ? "image" : "foto";
    const std::string procedure = english ? "edit" : "duzenle";
    const std::string indent = "    ";

    // Proje pikseli → kaynak resim pikseli (betik özgün çözünürlükte çalışır).
    const Kdata::ProjectData& project = state.project;
    const float pixelScale = project.projectWidth > 0 && project.size.x > 0
                                 ? static_cast<float>(project.size.x) / static_cast<float>(project.projectWidth)
                                 : 1.0f;

    // Kaynak görsel. Yol eski ANSI pencereden gelmiş olabilir: önce UTF-8'e çevrilir; klasör
    // metin üzerinde ayrılır (std::filesystem'e geçersiz UTF-8 verilince istisna atar).
    std::string imagePath;
    std::string sourceFolder;
    if (!project.imagePath.empty()) {
        imagePath = FileDialogs::systemToUtf8(project.imagePath);
        for (char& c : imagePath) if (c == '\\') c = '/';
        const std::size_t slash = imagePath.find_last_of('/');
        if (slash != std::string::npos) {
            sourceFolder = imagePath.substr(0, slash);
        }
    }
    if (imagePath.empty()) imagePath = english ? "C:/path/to/image.png" : "C:/klasor/resim.png";
    if (sourceFolder.empty()) sourceFolder = english ? "C:/path/to/images" : "C:/klasor/resimler";
    const std::string outputFolder = sourceFolder + "/kivilcim_cikti";

    std::string out;
    out += english ? "# Kivilcim script generated from \"" + project.name + "\"\n"
                   : "# \"" + project.name + "\" çalışma alanından üretildi\n";
    out += english ? "# The edits are in the '" + procedure + "' block; it is applied to the project image below.\n\n"
                   : "# Düzenlemeler '" + procedure + "' bloğunda; aşağıda projenin görseline uygulanır.\n\n";

    std::string block;
    std::vector<std::string> notes;
    const auto note = [&](const std::string& turkish, const std::string& englishText) {
        notes.push_back(english ? englishText : turkish);
    };

    // Projenin kayıtlı içerik dosyası (katman_3.png, maske_2.png …); kaydedilmemişse boş.
    const auto savedFile = [&](const std::string& name) {
        std::string path;
        try {
            std::error_code error;
            const int pageId = state.pages.valid(state.pages.activeIndex) ? state.pages.pages[state.pages.activeIndex].id : 0;
            const std::filesystem::path file = ProjectStore::pageFolder(project, pageId) / name;
            if (std::filesystem::is_regular_file(file, error)) {
                const std::u8string text = file.u8string();
                path.assign(text.begin(), text.end());
                for (char& c : path) if (c == '\\') c = '/';
            }
        } catch (...) {
            path.clear();
        }
        return path;
    };
    const auto pixelMaskExpression = [&](const Kdata::PixelMask& mask) {
        if (!mask.exists() || !mask.enabled) return std::string();
        const std::string path = savedFile("maske_" + std::to_string(mask.id) + ".png");
        return path.empty() ? std::string() : call(CommandId::MASK_IMAGE, language, {quoteText(path)});
    };

    // Katmanın ve gruplarının dönüşümleri: katman(…) / ekle(…) zincirine içten dışa eklenir.
    const auto transformCalls = [&](int index) {
        const auto precise = [](float value) {
            char text[32];
            std::snprintf(text, sizeof(text), "%.7g", value);
            return std::string(text);
        };
        std::string calls;
        const Kutil::TransformChain transforms = Kdata::LayerTree::transformChain(state.layers, index, 1.0f);
        for (const Kutil::LayerTransform& t : transforms.getSteps()) {
            const std::string separator = "\n" + indent + indent + ".";
            if (t.isWarped()) {
                std::vector<std::string> points = {precise(t.warp.left), precise(t.warp.top), precise(t.warp.right), precise(t.warp.bottom)};
                for (const Kutil::RoiPoint& point : t.warp.points) {
                    points.push_back(precise(point.x));
                    points.push_back(precise(point.y));
                }
                calls += separator + call(CommandId::WARP_POINTS, language, points);
            }
            Kutil::LayerTransform affine = t;
            affine.warp = {};
            if (!affine.isIdentity()) {
                calls += separator + call(CommandId::TRANSFORM, language, {precise(t.posX), precise(t.posY), precise(t.scaleX), precise(t.scaleY),
                                                                           precise(t.rotation), precise(t.pivotX), precise(t.pivotY)});
            }
        }
        return calls;
    };

    // ---------------------------------------------------------------- arka plan ayarları
    Chain chain(language, image);
    int maskCount = 0;
    const Kdata::Layer* base = background(state);
    if (base != nullptr) {
        for (const Kdata::LayerAdjustment& adjustment : base->adjustments) {
            if (!adjustment.isVisible) continue;

            std::string mask;
            if (adjustment.hasMask()) {
                const bool pixelMask = adjustment.pixelMask.exists();
                const std::string expression = pixelMask ? pixelMaskExpression(adjustment.pixelMask)
                                                         : maskExpression(adjustment.maskShapes, adjustment.maskFeather, language);
                if (pixelMask && adjustment.pixelMask.enabled && expression.empty()) {
                    note("fırçayla boyanan ayar maskesi için önce projeyi kaydedin; ayar maskesiz yazıldı",
                         "save the project first to use painted adjustment masks; the adjustment was written without its mask");
                }
                if (!expression.empty()) {
                    // Maske ayrı değişkendir; zincir maskeden önce yazılır ki sıra korunsun.
                    chain.write(block, indent);
                    chain.clear();
                    mask = (english ? "mask" : "maske") + std::to_string(++maskCount);
                    block += indent + declaration(ValueType::MASK, mask, language) + expression + "\n";
                }
            }

            // Değerler tanımın sırasıyla (verilmeyenler etkisiz). Yerleşikler kendi komutlarına çevrilir.
            const Krender::AdjustmentValues v = LayerAdjustments::registryValues(adjustment);
            const Krender::AdjustmentDefinition* definition = LayerAdjustments::definition(adjustment);
            namespace Ids = Krender::AdjustmentIds;
            const std::string& kind = adjustment.kind;
            if (definition == nullptr) {
                note("\"" + kind + "\" ayarının eklentisi kurulu değil, atlandı",
                     "the plugin of adjustment \"" + kind + "\" is not installed, skipped");
            } else if (kind == Ids::BRIGHTNESS_CONTRAST) {
                if (differs(v[0], 0.0f)) chain.add(CommandId::BRIGHTNESS, {number(v[0])}, mask);
                if (differs(v[1], 1.0f)) chain.add(CommandId::CONTRAST, {number(v[1])}, mask);
            } else if (kind == Ids::COLOR_BALANCE) {
                if (differs(v[0], 0.0f) || differs(v[1], 0.0f)) {
                    chain.add(CommandId::WHITE_BALANCE, {number(v[0]), number(v[1])}, mask);
                }
            } else if (kind == Ids::EXPOSURE_GAMMA) {
                if (differs(v[0], 0.0f)) chain.add(CommandId::EXPOSURE, {number(v[0])}, mask);
                if (differs(v[1], 1.0f)) chain.add(CommandId::GAMMA, {number(v[1])}, mask);
            } else if (kind == Ids::SHADOWS_HIGHLIGHTS) {
                if (differs(v[0], 0.0f)) chain.add(CommandId::SHADOWS, {number(v[0])}, mask);
                if (differs(v[1], 0.0f)) chain.add(CommandId::HIGHLIGHTS, {number(v[1])}, mask);
            } else if (kind == Ids::HUE_SATURATION) {
                if (differs(v[0], 0.0f)) chain.add(CommandId::HUE, {number(v[0])}, mask);
                if (differs(v[1], 1.0f)) chain.add(CommandId::SATURATION, {number(v[1])}, mask);
                if (differs(v[2], 1.0f)) {
                    note("açıklık " + number(v[2]) + " için betikte henüz komut yok",
                         "lightness " + number(v[2]) + " has no script command yet");
                }
            } else if (kind == Ids::BLUR_SHARPEN) {
                if (std::lround(v[0]) > 0) chain.add(CommandId::BLUR, {number(std::round(v[0]))}, mask);
                if (differs(v[1], 0.0f)) chain.add(CommandId::SHARPEN, {number(v[1])}, mask);
            } else if (kind == Ids::LUT && !definition->isNeutral(v) && !v.text(0).empty()) {
                chain.add(CommandId::LUT, {quoteText(v.text(0)), number(v[1])}, mask);
            } else if (!definition->isNeutral(v)) {
                // Eklenti ayarı: genel ayar komutu. Metin parametresi (eğri, renk, LUT) varsa ya da parametre çoksa
                // yalnızca değişenler "anahtar=değer" olarak, yoksa değerler parametre sırasıyla.
                std::vector<std::string> arguments = {quoteText(kind)};
                const std::vector<Krender::ParameterDefinition>& parameters = definition->parameters;
                const bool named = parameters.size() > 6 || std::any_of(parameters.begin(), parameters.end(),
                                                                        [](const auto& parameter) { return parameter.isText(); });
                for (std::size_t p = 0; p < parameters.size(); ++p) {
                    if (!named) arguments.push_back(number(v[p]));
                    else if (parameters[p].isText() ? !v.text(p).empty() && v.text(p) != parameters[p].neutralText
                                                    : differs(v[p], parameters[p].neutral)) {
                        arguments.push_back(quoteText(parameters[p].key + "=" + (parameters[p].isText() ? v.text(p) : number(v[p]))));
                    }
                }
                chain.add(CommandId::ADJUST, arguments, mask);
            }
        }
    }
    chain.write(block, indent);

    // ---------------------------------------------------------------- katmanlar (alttan üste)
    std::map<int, std::string> depthVariables;   // fiziksel katman id → değişken
    int textCount = 0, lightCount = 0, depthCount = 0;
    for (int index = 0; index < static_cast<int>(state.layers.layers.size()); ++index) {
        const Kdata::Layer& layer = state.layers.layers[index];
        if (layer.liquify != nullptr && Kdata::LayerTree::isShown(state.layers, index)) {
            note("\"" + layer.name + "\": sıvılaştırma betikte yok, katman sıvılaştırılmadan yazıldı",
                 "\"" + layer.name + "\": liquify is not in scripts, the layer was written without it");
        }
        if (layer.isBackground) continue;
        if (!Kdata::LayerTree::isShown(state.layers, index)) {
            note("\"" + layer.name + "\" gizli olduğu için atlandı", "\"" + layer.name + "\" is hidden and was skipped");
            continue;
        }

        if (Kdata::LayerTree::clipBase(state.layers, index) >= 0) {
            note("\"" + layer.name + "\": kırpma maskesi betikte yok, katman kırpılmadan yazıldı",
                 "\"" + layer.name + "\": clipping masks are not in scripts, the layer was written unclipped");
        }
        if (layer.pixelMask.exists() && layer.type != Kdata::LayerType::PIXEL && layer.type != Kdata::LayerType::GROUP) {
            note("\"" + layer.name + "\": katman maskesi betikte uygulanmaz", "\"" + layer.name + "\": the layer mask is not applied in scripts");
        }

        switch (layer.type) {
            case Kdata::LayerType::DEPTH: {
                const std::string variable = (english ? "depth" : "derin") + std::to_string(++depthCount);
                depthVariables[layer.id] = variable;
                block += "\n" + indent + "# " + layer.name + "\n";

                // Kayıtlı proje: katmanın .kdepth dosyası (elle düzenlenen hatlar dahil). Kaydedilmemişse tahmin.
                const std::string depthPath = savedFile("derinlik_" + std::to_string(layer.id) + ".kdepth");
                if (!depthPath.empty()) {
                    block += indent + declaration(ValueType::DEPTH, variable, language) +
                             call(CommandId::READ, language, {quoteText(depthPath)}) + "\n";
                } else {
                    comment(block, indent, english ? "project not saved yet: depth is estimated (save to keep manual contours)"
                                                   : "proje henüz kaydedilmedi: derinlik tahmin edilir (elle hatlar için kaydedin)");
                    block += indent + declaration(ValueType::DEPTH, variable, language) + image + "." +
                             call(CommandId::DEPTH_MAP, language, {}) + "\n";
                }
                break;
            }

            case Kdata::LayerType::SHAPE:
                note("\"" + layer.name + "\" şekil katmanı betikte henüz yok; atlandı",
                     "shape layer \"" + layer.name + "\" is not in scripts yet; skipped");
                break;

            case Kdata::LayerType::SMART:
                note("\"" + layer.name + "\" akıllı nesnesi betikte yok; önce Katman › Pikselleştir ile çevirin",
                     "smart object \"" + layer.name + "\" is not in scripts; use Layer › Rasterize first");
                break;

            case Kdata::LayerType::TEXT: {
                const Kdata::TextContent& text = layer.text;
                if (text.text.empty()) break;
                const Kdata::TextStyle& style = text.style;
                const std::string variable = (english ? "text" : "yazi") + std::to_string(++textCount);
                block += "\n" + indent + "# " + layer.name + "\n";

                Chain textChain(language, "");
                textChain.add(CommandId::TEXT_POSITION, {number(text.x), number(text.y)});
                textChain.add(CommandId::TEXT_SIZE, {number(std::round(style.fontSize * pixelScale))});
                if (!style.fontFamily.empty()) textChain.add(CommandId::TEXT_FONT, {quoteText(style.fontFamily)});
                if (differs(style.color[0], 1.0f) || differs(style.color[1], 1.0f) || differs(style.color[2], 1.0f) ||
                    differs(style.color[3], 1.0f)) {
                    std::vector<std::string> color = {channel255(style.color[0]), channel255(style.color[1]), channel255(style.color[2])};
                    if (differs(style.color[3], 1.0f)) color.push_back(channel255(style.color[3]));
                    textChain.add(CommandId::TEXT_COLOR, color);
                }
                if (style.isBold) textChain.add(CommandId::TEXT_BOLD, {});
                if (style.isItalic) textChain.add(CommandId::TEXT_ITALIC, {});
                if (style.alignment != Kdata::TextAlignment::LEFT) {
                    const bool center = style.alignment == Kdata::TextAlignment::CENTER;
                    textChain.add(CommandId::TEXT_ALIGN, {quoteText(center ? (english ? "center" : "orta") : (english ? "right" : "sag"))});
                }
                if (text.boxWidth > 0.0f) textChain.add(CommandId::TEXT_WIDTH, {number(text.boxWidth)});
                if (style.hasOutline) {
                    textChain.add(CommandId::TEXT_OUTLINE, {number(style.outlineWidth * pixelScale), channel255(style.outlineColor[0]),
                                                            channel255(style.outlineColor[1]), channel255(style.outlineColor[2])});
                }
                if (style.hasShadow) {
                    textChain.add(CommandId::TEXT_SHADOW, {number(style.shadowOffsetX * pixelScale), number(style.shadowOffsetY * pixelScale),
                                                           number(style.shadowBlur * pixelScale)});
                }
                if (style.isUnderline || style.isStrikethrough || differs(style.letterSpacing, 0.0f) || differs(style.lineSpacing, 1.0f)) {
                    note("\"" + layer.name + "\": alt / üst çizgi ve harf / satır aralığı betikte henüz yok",
                         "\"" + layer.name + "\": underline / strikethrough and letter / line spacing are not in scripts yet");
                }

                block += indent + declaration(ValueType::TEXT, variable, language) + quoteText(text.text) + "\n";
                textChain.write(block, indent, variable);
                block += indent + image + "." + call(CommandId::ADD_TEXT, language, {variable}) + transformCalls(index) + "\n";
                if (differs(layer.opacity, 1.0f)) {
                    note("\"" + layer.name + "\" katman opaklığı betikte uygulanmaz", "\"" + layer.name + "\" layer opacity is not applied");
                }
                break;
            }

            case Kdata::LayerType::MATERIAL:
                note("\"" + layer.name + "\" materyal katmanı betikte henüz yok; atlandı",
                     "\"" + layer.name + "\" material layer is not in scripts yet; skipped");
                break;

            case Kdata::LayerType::ADJUSTMENT:
                note("\"" + layer.name + "\" ayar katmanı betikte henüz yok; atlandı",
                     "\"" + layer.name + "\" adjustment layer is not in scripts yet; skipped");
                break;

            case Kdata::LayerType::LIGHT: {
                const auto depth = depthVariables.find(layer.lightDepthLayerId);
                if (depth == depthVariables.end()) {
                    note("\"" + layer.name + "\" ışık katmanının fiziksel katmanı yok ya da üstünde; atlandı",
                         "\"" + layer.name + "\" has no depth layer below it; skipped");
                    break;
                }
                const Klight::LightingSettings& lighting = layer.lighting;
                const Klight::LightingSettings defaults;
                block += "\n" + indent + "# " + layer.name + "\n";

                std::vector<std::string> lightVariables;
                for (const Klight::LightSource& light : lighting.lights) {
                    if (!light.enabled) continue;
                    const Klight::LightSource neutral;
                    const std::string variable = (english ? "light" : "isik") + std::to_string(++lightCount);
                    lightVariables.push_back(variable);

                    std::string constructor;
                    if (light.type == Klight::LightType::DIRECTIONAL) {
                        constructor = call(CommandId::PARALLEL_LIGHT, language, {number(light.azimuth), number(light.elevation)});
                    } else if (light.type == Klight::LightType::SPOT) {
                        constructor = call(CommandId::SPOT_LIGHT, language,
                                           {number(light.x), number(light.y), number(light.targetX), number(light.targetY)});
                    } else {
                        constructor = call(CommandId::POINT_LIGHT, language, {number(light.x), number(light.y)});
                    }
                    Chain lightChain(language, "");
                    if (differs(light.color[0], neutral.color[0]) || differs(light.color[1], neutral.color[1]) ||
                        differs(light.color[2], neutral.color[2])) {
                        lightChain.add(CommandId::LIGHT_COLOR, {channel255(light.color[0]), channel255(light.color[1]), channel255(light.color[2])});
                    }
                    if (differs(light.intensity, neutral.intensity)) lightChain.add(CommandId::LIGHT_POWER, {number(light.intensity)});
                    if (light.type != Klight::LightType::DIRECTIONAL) {
                        if (differs(light.height, neutral.height)) lightChain.add(CommandId::LIGHT_HEIGHT, {number(light.height)});
                        if (differs(light.radius, neutral.radius)) lightChain.add(CommandId::LIGHT_REACH, {number(light.radius)});
                    }
                    if (light.type == Klight::LightType::SPOT &&
                        (differs(light.coneAngle, neutral.coneAngle) || differs(light.coneSoftness, neutral.coneSoftness))) {
                        lightChain.add(CommandId::LIGHT_CONE, {number(light.coneAngle), number(light.coneSoftness)});
                    }
                    lightChain.write(block, indent, declaration(ValueType::LIGHT, variable, language) + constructor, true);
                }
                if (lightVariables.empty()) break;

                std::vector<std::string> arguments = {depth->second};
                arguments.insert(arguments.end(), lightVariables.begin(), lightVariables.end());
                std::string line = indent + image + "." + call(CommandId::ILLUMINATE, language, arguments);
                if (differs(lighting.ambientIntensity, defaults.ambientIntensity)) {
                    line += "." + call(CommandId::AMBIENT, language, {number(lighting.ambientIntensity)});
                }
                const float shadow = lighting.shadows ? lighting.shadowStrength : 0.0f;
                if (differs(shadow, defaults.shadowStrength)) line += "." + call(CommandId::SHADOW_STRENGTH, language, {number(shadow)});
                if (lighting.portrait) line += "." + call(CommandId::PORTRAIT_LIGHT, language, {});
                block += line + "\n";

                if (differs(lighting.reliefHeight, defaults.reliefHeight) || differs(lighting.surfaceSmoothing, defaults.surfaceSmoothing) ||
                    differs(lighting.specularStrength, defaults.specularStrength) || differs(lighting.shininess, defaults.shininess) ||
                    differs(lighting.shadowSoftness, defaults.shadowSoftness) || differs(layer.opacity, 1.0f) ||
                    lighting.keepEdges != defaults.keepEdges) {
                    note("\"" + layer.name + "\": kabartma, yumuşatma, parlama, gölge yumuşaklığı ve opaklık betikte varsayılandır",
                         "\"" + layer.name + "\": relief, smoothing, specular, shadow softness and opacity use defaults in scripts");
                }
                break;
            }

            case Kdata::LayerType::GROUP:
                // Geçirgen, tam opak grup görünümü değiştirmez: üyeleri olduğu gibi yazılır.
                if (layer.blendMode != Kdata::BlendMode::PASS_THROUGH || differs(layer.opacity, 1.0f) || layer.pixelMask.exists() ||
                    LayerAdjustments::hasVisible(layer.adjustments)) {
                    note("\"" + layer.name + "\" grubunun karışım modu, opaklığı, maskesi ve ayarları betikte yok; üyeleri tek tek yazıldı",
                         "blend mode, opacity, mask and adjustments of group \"" + layer.name + "\" are not in scripts; its layers were written one by one");
                }
                break;

            case Kdata::LayerType::PIXEL: {
                // Katmanın kayıtlı PNG'si saydamlığı, karışım modu ve maskesiyle üste konur.
                const std::string path = savedFile("katman_" + std::to_string(layer.id) + ".png");
                if (path.empty()) {
                    note("\"" + layer.name + "\" piksel katmanı için önce projeyi kaydedin; atlandı",
                         "save the project first to use pixel layer \"" + layer.name + "\"; skipped");
                    break;
                }
                if (layer.styles.active()) {
                    note("\"" + layer.name + "\" katmanının stilleri (gölge, kontur gibi) betikte yok; katman stilsiz yazıldı",
                         "styles of layer \"" + layer.name + "\" (shadow, outline etc.) are not in scripts; the layer was written without them");
                }
                if (LayerAdjustments::hasVisible(layer.adjustments)) {
                    note("\"" + layer.name + "\" katmanının kendi ayarları betikte uygulanmaz",
                         "adjustments of layer \"" + layer.name + "\" are not applied in scripts");
                }
                block += "\n" + indent + "# " + layer.name + "\n";
                std::vector<std::string> arguments = {quoteText(path)};
                const bool blended = layer.blendMode != Kdata::BlendMode::NORMAL;
                if (blended || differs(layer.opacity, 1.0f)) arguments.push_back(number(layer.opacity));
                if (blended) {
                    for (const LayerBlendInfo& info : LAYER_BLEND_LIST) {
                        if (info.id == static_cast<int>(layer.blendMode)) arguments.push_back(quoteText(english ? info.english : info.turkish));
                    }
                }
                const std::string mask = pixelMaskExpression(layer.pixelMask);
                if (!mask.empty()) arguments.push_back(mask);
                else if (layer.pixelMask.exists() && layer.pixelMask.enabled) {
                    note("\"" + layer.name + "\" katmanının maskesi için projeyi kaydedin", "save the project to use the mask of \"" + layer.name + "\"");
                }
                block += indent + image + "." + call(CommandId::LAYER, language, arguments) + transformCalls(index) + "\n";
                break;
            }
        }
    }

    // ---------------------------------------------------------------- dışa aktarma: kırpma, ölçek
    Chain exportChain(language, image);
    if (state.crop.isCropped()) {
        exportChain.add(CommandId::CROP, {number(state.crop.left), number(state.crop.top), number(state.crop.right), number(state.crop.bottom)});
    }
    const Kdata::ExportContext& exportSettings = state.editors.exportCtx;
    if (!exportSettings.customSize && differs(exportSettings.scale, 1.0f)) {
        exportChain.add(CommandId::RESIZE, {number(exportSettings.scale)});
    }
    if (!exportChain.empty()) {
        block += "\n";
        exportChain.write(block, indent);
    }
    if (exportSettings.format == Kdata::ExportFormat::PPTX || exportSettings.format == Kdata::ExportFormat::ODP) {
        note("sunum çıktısı betikte yok; png kaydedilir", "presentation export is not available in scripts; saving as png");
    }

    if (!notes.empty()) {
        out += english ? "# Notes:\n" : "# Notlar:\n";
        for (const std::string& line : notes) out += "#   - " + line + "\n";
        out += "\n";
    }

    // islem bloğu
    out += std::string(Kscript::Keywords::procedure(language)) + " " + procedure + "(" + image + ") {\n";
    out += block;
    out += "}\n\n";

    // Tek resim: projenin görseli
    const std::string save = name(CommandId::SAVE, language) + "(";
    std::string saveArguments = "\"" + std::string(formatName(exportSettings.format, exportSettings.bitDepth, exportSettings.lossless)) + "\"";
    const bool withProfile = exportSettings.outputProfile > 0 && exportSettings.outputProfile != Kdata::ExportContext::CMYK && Kio::ImageExporter::supportsIcc(exportSettings.format);
    if (exportSettings.format == Kdata::ExportFormat::JPEG || exportSettings.format == Kdata::ExportFormat::PDF ||
        (exportSettings.format == Kdata::ExportFormat::WEBP && !exportSettings.lossless) || withProfile) {
        saveArguments += ", " + std::to_string(exportSettings.quality);
    }
    if (withProfile) saveArguments += exportSettings.outputProfile == 1 ? ", \"p3\"" : ", \"adobergb\"";
    const std::string target = english ? "output" : "hedef";
    out += declaration(ValueType::IMAGE, image, language) + call(CommandId::READ, language, {quoteText(imagePath)}) + "\n";
    out += target + " = " + quoteText(outputFolder) + "\n";
    out += procedure + "(" + image + ")\n";
    out += image + "." + save + target + ", " + saveArguments + ")\n\n";

    // Klasör döngüsü (yorumda)
    const std::string loopImage = english ? "img" : "resim";
    out += english ? "# To apply to every image in the folder, uncomment:\n"
                   : "# Klasördeki her resme uygulamak için yorumdan çıkarın:\n";
    out += "# " + std::string(Kscript::Keywords::loop(language)) + " " + loopImage + " : " + quoteText(sourceFolder) + " {\n";
    out += "#     " + procedure + "(" + loopImage + ")\n";
    out += "#     " + loopImage + "." + save + target + ", " + saveArguments + ")\n";
    out += "# }\n";
    return out;
}

} // namespace Kui
