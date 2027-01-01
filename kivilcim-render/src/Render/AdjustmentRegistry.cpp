#include "Render/AdjustmentRegistry.h"

#include "EngineFactory/EngineFactory.cuh"
#include "ContributionParsing.h"
#include "Depth/DepthEffects.h"
#include "KernelProgram.h"
#include "Plugin/PluginRegistry.h"
#include "Render/ColorRanges.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <system_error>

namespace Krender {

namespace {

constexpr float EPSILON = 1e-4f;

// Arayüz kaydırıcılarından kernel parametrelerine dönüşüm.
// Sıcaklık ve ton arayüzde -100..100'dür; kernel kanala doğrudan ekler (0..1).
constexpr float WHITE_BALANCE_SCALE = 0.15f / 100.0f;

bool isNot(float value, float neutral) {
    return std::fabs(value - neutral) > EPSILON;
}

bool sameColor(const std::string& a, const std::string& b) {
    const auto normalized = [](const std::string& text) {
        std::string result;
        for (const char c : text) {
            if (c != '#') result += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        return result;
    };
    return normalized(a) == normalized(b);
}

// Tüm parametreler etkisiz değerinde mi (renk için: varsayılanında).
bool allNeutral(const std::vector<ParameterDefinition>& parameters, const AdjustmentValues& values) {
    for (std::size_t i = 0; i < parameters.size() && i < values.size(); ++i) {
        const ParameterDefinition& parameter = parameters[i];
        const std::string& text = values.text(i);
        switch (parameter.type) {
            case ParameterType::NUMBER:
                if (isNot(values[i], parameter.neutral)) return false;
                break;
            case ParameterType::CURVE: {
                ToneCurve curve;
                std::string ignored;
                if (!text.empty() && ToneCurve::parse(text, parameter.curve, curve, ignored) && !curve.isNeutral()) return false;
                break;
            }
            case ParameterType::COLOR:
                if (!text.empty() && !sameColor(text, parameter.neutralText)) return false;
                break;
            case ParameterType::LUT:
                if (!text.empty()) return false;
                break;
        }
    }
    return true;
}

// Parlaklık, kontrast, gölge/ışık ve gama RGB'de yapılır: HSV'de yalnızca V
// değişince siyaha yakın piksellerin kararsız S/H değerleri renkli lekeye
// dönüşür (JPEG'in karanlık bloklarında gri yama + renkli benek).
void brightnessContrast(EngineFactory& vision, const AdjustmentValues& v) {
    if (isNot(v[0], 0.0f)) vision.applyBrightnessRgb(v[0]);
    if (isNot(v[1], 1.0f)) vision.applyContrastRgb(v[1], 0.5f);
}

void colorBalance(EngineFactory& vision, const AdjustmentValues& v) {
    if (isNot(v[0], 0.0f)) vision.applyTemperature(v[0] * WHITE_BALANCE_SCALE);
    if (isNot(v[1], 0.0f)) vision.applyTint(v[1] * WHITE_BALANCE_SCALE);
}

void exposureGamma(EngineFactory& vision, const AdjustmentValues& v) {
    if (isNot(v[0], 0.0f)) vision.applyExposure(v[0]);
    // Kernel c^gamma uygular; kaydırıcı sağa gittikçe aydınlatsın diye tersi verilir.
    if (isNot(v[1], 1.0f)) vision.applyGammaRgb(1.0f / std::fmax(v[1], 0.01f));
}

void shadowsHighlights(EngineFactory& vision, const AdjustmentValues& v) {
    if (isNot(v[0], 0.0f) || isNot(v[1], 0.0f)) vision.applyShadowsHighlightsRgb(v[0], v[1]);
}

// HSV yalnızca renk işlemleri için.
void hueSaturation(EngineFactory& vision, const AdjustmentValues& v) {
    if (!isNot(v[0], 0.0f) && !isNot(v[1], 1.0f) && !isNot(v[2], 1.0f)) return;
    vision.rgbToHsv();
    if (isNot(v[0], 0.0f)) vision.applyHueShift(v[0]);
    if (isNot(v[1], 1.0f)) vision.applySaturation(v[1]);
    if (isNot(v[2], 1.0f)) vision.applyLightness(v[2]);
    vision.hsvToRgb();
}

void blurSharpen(EngineFactory& vision, const AdjustmentValues& v) {
    const int blurRadius = static_cast<int>(std::lround(v[0]));
    if (blurRadius > 0) vision.applyBoxBlur(blurRadius);
    if (isNot(v[1], 0.0f)) vision.applySharpen(v[1]);
}

// Yarıçap uzun kenarı 2000 piksel olan görüntüye göredir: önizleme ile tam çözünürlük aynı görünür.
void depthBlur(EngineFactory& vision, const AdjustmentValues& v, const Kdepth::DepthMap& depth) {
    Kdepth::FocusBlurSettings settings;
    settings.radius = v[0] * static_cast<float>(std::max(vision.getWidth(), vision.getHeight())) / 2000.0f;
    settings.focus = v[1];
    settings.range = v[2];
    settings.glow = v[3];
    Kdepth::DepthEffects::focusBlur(vision.getDeviceData(), vision.getWidth(), vision.getHeight(), vision.getChannels(), depth, settings);
}

void depthFog(EngineFactory& vision, const AdjustmentValues& v, const Kdepth::DepthMap& depth) {
    Kdepth::FogSettings settings;
    settings.density = v[0];
    settings.start = v[1];
    const std::string& text = v.text(2);
    if (!text.empty()) {
        const unsigned long code = std::strtoul(text.c_str() + (text.front() == '#' ? 1 : 0), nullptr, 16);
        for (int c = 0; c < 3; ++c) settings.color[c] = static_cast<float>((code >> (16 - 8 * c)) & 0xFF) / 255.0f;
    }
    Kdepth::DepthEffects::fog(vision.getDeviceData(), vision.getWidth(), vision.getHeight(), vision.getChannels(), depth, settings);
}

// Derinlik kullanan yerleşik ayarlar. İlk parametre miktardır: sıfırken ayar etkisizdir.
const std::map<std::string, DepthAdjustmentFunction>& depthFunctions() {
    static const std::map<std::string, DepthAdjustmentFunction> functions = {
        {"derinlik_bulaniklik", depthBlur},
        {"sis", depthFog},
    };
    return functions;
}

// Yerleşik ayarların uygulama fonksiyonları (manifestte YERLESIK <ad>).
const std::map<std::string, AdjustmentFunction>& builtinFunctions() {
    static const std::map<std::string, AdjustmentFunction> functions = {
        {"parlaklik_kontrast", brightnessContrast},
        {"renk_dengesi", colorBalance},
        {"pozlama_gama", exposureGamma},
        {"golge_isik", shadowsHighlights},
        {"ton_doygunluk", hueSaturation},
        {"bulaniklik_netlik", blurSharpen},
    };
    return functions;
}

// Yerleşik ayarlar da eklenti sözleşmesiyle kaydolur: bu manifest programa gömülüdür.
// Sıra, sağ araç panelindeki ve Filtreler menüsündeki sıradır.
constexpr const char* BUILTIN_MANIFEST = R"KVLCM(KVLCM_EKLENTI 1
KIMLIK kivilcim.yerlesik
AD "Yerleşik ayarlar" "Built-in adjustments"
ACIKLAMA "Sırça'nın kendi ayarları" "Sırça's own adjustments"
SURUM 1.0.0
MOTOR_API 1
KADEME yerel
YAYINCI "Kıvılcım"

AYAR ayar.parlaklik_kontrast "Parlaklık / Kontrast" "Brightness / Contrast"
  ACIKLAMA "Görüntünün parlaklığını ve kontrastını ayarlar." "Adjusts the brightness and contrast of the image."
  YERLESIK parlaklik_kontrast
  NOKTASAL
  PARAMETRE parlaklik "Parlaklık" "Brightness" 0 -1 1 "%.2f"
  PARAMETRE kontrast "Kontrast" "Contrast" 1 0 2 "%.2f"
SON

AYAR ayar.renk_dengesi "Sıcaklık / Ton" "Temperature / Tint"
  ACIKLAMA "Renk sıcaklığını ve yeşil-macenta tonunu ayarlar." "Adjusts colour temperature and green-magenta tint."
  YERLESIK renk_dengesi
  NOKTASAL
  PARAMETRE sicaklik "Sıcaklık" "Temperature" 0 -100 100 "%.0f"
  PARAMETRE ton "Ton" "Tint" 0 -100 100 "%.0f"
SON

AYAR ayar.ton_doygunluk "Ton / Doygunluk" "Hue / Saturation"
  ACIKLAMA "Renk tonunu, doygunluğu ve açıklığı ayarlar." "Adjusts hue, saturation and lightness."
  YERLESIK ton_doygunluk
  NOKTASAL
  PARAMETRE aci "Ton açısı" "Hue" 0 -180 180 "%.0f°"
  PARAMETRE doygunluk "Doygunluk" "Saturation" 1 0 2 "%.2f"
  PARAMETRE aciklik "Açıklık" "Lightness" 1 0 2 "%.2f"
SON

AYAR ayar.pozlama_gama "Pozlama / Gama" "Exposure / Gamma"
  ACIKLAMA "Pozlamayı ve gama eğrisini ayarlar." "Adjusts exposure and the gamma curve."
  YERLESIK pozlama_gama
  NOKTASAL
  PARAMETRE pozlama "Pozlama" "Exposure" 0 -5 5 "%.2f EV"
  PARAMETRE gama "Gama" "Gamma" 1 0.1 3 "%.2f"
SON

AYAR ayar.golge_isik "Gölgeler / Işıklar" "Shadows / Highlights"
  ACIKLAMA "Koyu ve açık bölgeleri ayrı ayrı ayarlar." "Adjusts dark and bright areas separately."
  YERLESIK golge_isik
  NOKTASAL
  PARAMETRE golge "Gölgeler" "Shadows" 0 -1 1 "%.2f"
  PARAMETRE isik "Işıklar" "Highlights" 0 -1 1 "%.2f"
SON

AYAR ayar.bulaniklik_netlik "Bulanıklık / Netlik" "Blur / Sharpen"
  ACIKLAMA "Görüntüyü yumuşatır veya keskinleştirir." "Softens or sharpens the image."
  YERLESIK bulaniklik_netlik
  PARAMETRE bulaniklik "Bulanıklık" "Blur" 0 0 20 "%.0f px"
  PARAMETRE netlik "Netlik" "Sharpen" 0 0 2 "%.2f"
SON

AYAR ayar.derinlik_bulaniklik "Derinlikle bulanıklık" "Depth blur"
  ACIKLAMA "Odaktaki nesneyi net bırakır, gerisini uzaklığına göre bulanıklaştırır. Belgede fiziksel katman varsa onun derinliği kullanılır, yoksa derinlik tahmin edilir." "Keeps the subject in focus and blurs the rest by distance. Uses the physical layer's depth if the document has one; otherwise depth is estimated."
  YERLESIK derinlik_bulaniklik
  PARAMETRE miktar "Miktar" "Amount" 0 0 60 "%.0f px"
  PARAMETRE odak "Odak" "Focus" 0.8 0 1 "%.2f"
  PARAMETRE alan "Net alan" "Focus range" 0.1 0 0.5 "%.2f"
  PARAMETRE parlama "Işık parlaması" "Highlight glow" 0.3 0 1 "%.2f"
SON

AYAR ayar.sis "Sis" "Fog"
  ACIKLAMA "Uzaktaki yerleri sise karıştırır. Belgede fiziksel katman varsa onun derinliği kullanılır, yoksa derinlik tahmin edilir." "Fades distant areas into fog. Uses the physical layer's depth if the document has one; otherwise depth is estimated."
  YERLESIK sis
  PARAMETRE yogunluk "Yoğunluk" "Density" 0 0 1 "%.2f"
  PARAMETRE baslangic "Başlangıç uzaklığı" "Start distance" 0.2 0 0.95 "%.2f"
  RENK renk "Sis rengi" "Fog color" "#d6dee6"
SON
)KVLCM";

struct RegistryState {
    std::mutex mutex;
    std::vector<std::unique_ptr<AdjustmentDefinition>> definitions;
};

RegistryState& state() {
    static RegistryState instance;
    return instance;
}

bool isIdentifier(const std::string& text) {
    if (text.empty() || !(std::isalpha(static_cast<unsigned char>(text[0])) || text[0] == '_')) return false;
    return std::all_of(text.begin(), text.end(), [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; });
}

// Katkının tam kimliği: yerleşik eklentide olduğu gibi, diğerlerinde "<eklenti>/<yerel kimlik>".
bool adjustmentId(const Kplugin::PluginInfo& plugin, const std::string& local, std::string& id, std::string& error) {
    if (plugin.origin == Kplugin::Origin::BUILTIN) {
        if (!Kplugin::isValidPluginId(local)) {
            error = "geçersiz ayar kimliği '" + local + "'";
            return false;
        }
        id = local;
        return true;
    }
    if (!Kplugin::isValidLocalId(local)) {
        error = "geçersiz ayar kimliği '" + local + "' (küçük harf, rakam, _)";
        return false;
    }
    id = plugin.manifest.id + "/" + local;
    return true;
}

} // namespace

namespace ContributionParsing {

bool parseParameter(const std::vector<std::string>& tokens, ParameterDefinition& out, std::string& error) {
    // PARAMETRE anahtar "Ad" "Name" nötr en_az en_çok ["%.2f"]
    if (tokens.size() != 7 && tokens.size() != 8) {
        error = "biçim: PARAMETRE <anahtar> \"Ad\" \"Name\" <nötr> <en az> <en çok> [\"%.2f\"]";
        return false;
    }
    out.key = tokens[1];
    out.nameTr = tokens[2];
    out.nameEn = tokens[3];
    if (!Kplugin::isValidLocalId(out.key)) {
        error = "geçersiz parametre anahtarı '" + out.key + "'";
        return false;
    }
    if (!Kplugin::parseNumber(tokens[4], out.neutral) || !Kplugin::parseNumber(tokens[5], out.minimum) ||
        !Kplugin::parseNumber(tokens[6], out.maximum)) {
        error = "parametre değerleri sayı olmalı ('.' ayraçlı)";
        return false;
    }
    if (!(out.minimum < out.maximum) || out.neutral < out.minimum || out.neutral > out.maximum) {
        error = "parametre aralığı geçersiz (en az < en çok, nötr aralıkta olmalı): " + out.key;
        return false;
    }
    if (tokens.size() == 8) {
        // Biçim dizgesi tek bir %f içermeli (printf'e kullanıcı verisi gider).
        const std::string& format = tokens[7];
        std::size_t specifiers = 0;
        bool valid = true;
        for (std::size_t i = 0; i < format.size(); ++i) {
            if (format[i] != '%') continue;
            if (i + 1 < format.size() && format[i + 1] == '%') {
                ++i;
                continue;
            }
            std::size_t j = i + 1;
            if (j < format.size() && format[j] == '+') ++j;   // "%+.0f": işaret her zaman gösterilir
            while (j < format.size() && (std::isdigit(static_cast<unsigned char>(format[j])) || format[j] == '.')) ++j;
            if (j >= format.size() || format[j] != 'f') valid = false;
            ++specifiers;
            i = j;
        }
        if (!valid || specifiers != 1) {
            error = "parametre biçimi tek bir %f içermeli (ör. \"%.2f\"): " + format;
            return false;
        }
        out.format = format;
    }
    return true;
}

bool isTextParameter(const std::string& word) {
    return word == "EGRI" || word == "RENK" || word == "LUT";
}

bool parseTextParameter(const std::vector<std::string>& tokens, ParameterDefinition& out, std::string& error) {
    const std::string& word = tokens.front();
    const std::size_t count = tokens.size();
    if (word == "EGRI" ? (count != 4 && count != 5) : word == "RENK" ? count != 5 : count != 4) {
        error = word == "EGRI"   ? "biçim: EGRI <anahtar> \"Ad\" \"Name\" [ton | renk | duz]"
                : word == "RENK" ? "biçim: RENK <anahtar> \"Ad\" \"Name\" \"#rrggbb\""
                                 : "biçim: LUT <anahtar> \"Ad\" \"Name\"";
        return false;
    }
    out.key = tokens[1];
    out.nameTr = tokens[2];
    out.nameEn = tokens[3];
    if (!Kplugin::isValidLocalId(out.key)) {
        error = "geçersiz parametre anahtarı '" + out.key + "'";
        return false;
    }
    if (word == "EGRI") {
        out.type = ParameterType::CURVE;
        const std::string kind = count == 5 ? tokens[4] : "ton";
        if (kind == "ton") out.curve = CurveKind::TONE;
        else if (kind == "renk") out.curve = CurveKind::HUE;
        else if (kind == "duz") out.curve = CurveKind::FLAT;
        else {
            error = "bilinmeyen eğri türü '" + kind + "' (ton, renk, duz)";
            return false;
        }
    } else if (word == "RENK") {
        out.type = ParameterType::COLOR;
        if (tokens[4].empty() || !out.accepts(tokens[4], error)) {
            error = "varsayılan renk \"#rrggbb\" biçiminde olmalı";
            return false;
        }
        out.neutralText = tokens[4].front() == '#' ? tokens[4] : "#" + tokens[4];
    } else {
        out.type = ParameterType::LUT;
    }
    return true;
}

bool resolveKernel(const Kplugin::PluginInfo& plugin, const std::string& sourcePath, const std::string& entry,
                   std::filesystem::path& file, std::string& error) {
    if (sourcePath.empty() || entry.empty()) {
        error = "KAYNAK (CUDA dosyası) ve GIRIS (çekirdek adı) satırları gerekli";
        return false;
    }
    if (!Kplugin::isSafeRelativePath(sourcePath)) {
        error = "KAYNAK paketin içinde ve göreli olmalı: " + sourcePath;
        return false;
    }
    if (!isIdentifier(entry)) {
        error = "GIRIS geçerli bir C tanımlayıcısı olmalı: " + entry;
        return false;
    }
    std::error_code code;
    file = plugin.file(sourcePath);
    if (!std::filesystem::is_regular_file(file, code)) {
        error = "KAYNAK bulunamadı: " + sourcePath;
        return false;
    }
    return true;
}

std::string packageFile(const Kplugin::PluginInfo& plugin, const std::string& relative) {
    const std::u8string text = plugin.file(relative).u8string();
    return std::string(text.begin(), text.end());
}

} // namespace ContributionParsing

namespace {

bool applyAdjustmentContribution(const Kplugin::PluginInfo& plugin, const Kplugin::Contribution& contribution,
                                 std::string& error) {
    const std::vector<std::string>& args = contribution.arguments;
    if (args.empty() || args.size() > 3) {
        error = "biçim: AYAR <kimlik> \"Ad\" [\"Name\"]";
        return false;
    }
    if (plugin.manifest.tier == Kplugin::Tier::CONTENT) {
        error = "içerik paketi ayar ekleyemez (KADEME cekirdek gerekir)";
        return false;
    }

    AdjustmentDefinition definition;
    if (!adjustmentId(plugin, args[0], definition.id, error)) return false;
    definition.nameTr = args.size() > 1 ? args[1] : args[0];
    if (args.size() > 2) definition.nameEn = args[2];
    definition.pluginId = plugin.manifest.id;

    // Arayüz ikonu bu dosyadan dokuya yükler.
    const auto packageFile = [&](const std::string& relative) { return ContributionParsing::packageFile(plugin, relative); };
    if (!plugin.manifest.icon.empty() && !plugin.folder.empty()) definition.iconFile = packageFile(plugin.manifest.icon);

    std::string builtinName;
    std::string sourcePath;
    std::string entry;
    for (const Kplugin::KvlcmLine& line : contribution.body) {
        const std::string& word = line.tokens.front();
        const std::size_t count = line.tokens.size();
        const std::string where = std::to_string(line.number) + ". satır: ";
        if (word == "ACIKLAMA" && (count == 2 || count == 3)) {
            definition.descriptionTr = line.tokens[1];
            if (count == 3) definition.descriptionEn = line.tokens[2];
        } else if (word == "PARAMETRE" || ContributionParsing::isTextParameter(word)) {
            ParameterDefinition parameter;
            const bool parsed = word == "PARAMETRE" ? ContributionParsing::parseParameter(line.tokens, parameter, error)
                                                    : ContributionParsing::parseTextParameter(line.tokens, parameter, error);
            if (!parsed) {
                error = where + error;
                return false;
            }
            if (definition.parameterIndex(parameter.key) >= 0) {
                error = where + "aynı parametre iki kez: " + parameter.key;
                return false;
            }
            parameter.group = static_cast<int>(definition.groups.size()) - 1;
            definition.parameters.push_back(std::move(parameter));
        } else if (word == "GRUP" && (count == 2 || count == 3)) {
            definition.groups.push_back({line.tokens[1], count == 3 ? line.tokens[2] : std::string()});
        } else if (word == "NOKTASAL" && count == 1) {
            definition.pointwise = true;
        } else if (word == "GORUNUM" && count == 2) {
            if (line.tokens[1] == "seviyeler") definition.view = AdjustmentView::LEVELS;
            else if (line.tokens[1] == "renk_araliklari") definition.view = AdjustmentView::RANGES;
            else if (line.tokens[1] == "lens_profili") definition.view = AdjustmentView::LENS;
            else {
                error = where + "bilinmeyen görünüm '" + line.tokens[1] + "' (seviyeler, renk_araliklari, lens_profili)";
                return false;
            }
        } else if (word == "YERLESIK" && count == 2) {
            builtinName = line.tokens[1];
        } else if (word == "KAYNAK" && count == 2) {
            sourcePath = line.tokens[1];
        } else if (word == "GIRIS" && count == 2) {
            entry = line.tokens[1];
        } else if (word == "IKON" && count == 2) {
            if (!Kplugin::isSafeRelativePath(line.tokens[1]) || plugin.folder.empty()) {
                error = where + "IKON paketin içinde ve göreli olmalı: " + line.tokens[1];
                return false;
            }
            definition.iconFile = packageFile(line.tokens[1]);
        } else {
            error = where + "AYAR bloğunda beklenmeyen satır '" + word + "' (ACIKLAMA, PARAMETRE, EGRI, RENK, LUT, GRUP, GORUNUM, NOKTASAL, KAYNAK, GIRIS, IKON)";
            return false;
        }
    }
    if (definition.parameters.size() > static_cast<std::size_t>(MAX_ADJUSTMENT_PARAMETERS)) {
        error = "en çok " + std::to_string(MAX_ADJUSTMENT_PARAMETERS) + " parametre olabilir";
        return false;
    }
    // Özel düzenleyiciler her grupta belli sayıda PARAMETRE bekler.
    if (definition.view == AdjustmentView::LEVELS || definition.view == AdjustmentView::RANGES) {
        const int wanted = definition.view == AdjustmentView::LEVELS ? 5 : ColorRanges::COUNT;
        std::vector<int> counts(definition.groups.size(), 0);
        bool valid = !definition.groups.empty();
        for (const ParameterDefinition& parameter : definition.parameters) {
            if (parameter.group < 0 || parameter.isText()) valid = false;
            else ++counts[parameter.group];
        }
        if (!valid || std::any_of(counts.begin(), counts.end(), [&](int n) { return n != wanted; })) {
            error = "bu GORUNUM için her GRUP'ta " + std::to_string(wanted) + " PARAMETRE olmalı";
            return false;
        }
    }

    if (!builtinName.empty()) {
        if (plugin.origin != Kplugin::Origin::BUILTIN) {
            error = "YERLESIK yalnızca programa gömülü eklentide kullanılabilir";
            return false;
        }
        const auto function = builtinFunctions().find(builtinName);
        const auto depthFunction = depthFunctions().find(builtinName);
        if (function != builtinFunctions().end()) {
            definition.apply = function->second;
        } else if (depthFunction != depthFunctions().end()) {
            definition.applyWithDepth = depthFunction->second;
            definition.apply = [withDepth = depthFunction->second](EngineFactory& engine, const AdjustmentValues& values) {
                if (!isNot(values[0], 0.0f)) return;
                Kdepth::DepthMap depth;
                if (Kdepth::DepthEffects::estimate(engine.getDeviceData(), engine.getWidth(), engine.getHeight(), engine.getChannels(), depth)) {
                    withDepth(engine, values, depth);
                }
            };
        } else {
            error = "bilinmeyen yerleşik ayar '" + builtinName + "'";
            return false;
        }
    } else {
        if (plugin.manifest.tier != Kplugin::Tier::KERNEL) {
            error = "KAYNAK ile ayar yalnızca çekirdek eklentisinde (KADEME cekirdek)";
            return false;
        }
        std::filesystem::path file;
        if (!ContributionParsing::resolveKernel(plugin, sourcePath, entry, file, error)) return false;
        // İlk kullanımda derlenir; parametreler tanımdaki sırayla KvParams'a geçer.
        auto program = std::make_shared<KernelProgram>(plugin.manifest.id, definition.id, file, entry);
        const std::vector<ParameterDefinition> parameters = definition.parameters;
        definition.apply = [program, parameters](EngineFactory& engine, const AdjustmentValues& values) {
            if (!allNeutral(parameters, values) || parameters.empty()) program->run(engine, values, parameters);
        };
        definition.prepare = [program] { return program->prepare(); };
    }

    const std::string id = definition.id;
    if (!AdjustmentRegistry::add(std::move(definition))) {
        error = "aynı kimlikle bir ayar zaten kayıtlı: " + id;
        return false;
    }
    return true;
}

void revertAdjustmentContribution(const Kplugin::PluginInfo& plugin, const Kplugin::Contribution& contribution) {
    std::string id;
    std::string error;
    if (!contribution.arguments.empty() && adjustmentId(plugin, contribution.arguments[0], id, error)) {
        AdjustmentRegistry::remove(id);
    }
}

} // namespace

void installPluginSupport() {
    static std::once_flag once;
    std::call_once(once, [] {
        Kplugin::PluginRegistry::registerHandler("AYAR", {applyAdjustmentContribution, revertAdjustmentContribution});
        registerTransitionHandler();
        std::string error;
        if (!Kplugin::PluginRegistry::loadBuiltin(BUILTIN_MANIFEST, error)) {
            std::cerr << "[Krender] Yerleşik ayarlar yüklenemedi: " << error << "\n";
        }
    });
}

bool AdjustmentDefinition::isBuiltin() const {
    return pluginId == AdjustmentIds::BUILTIN_PLUGIN;
}

AdjustmentValues AdjustmentDefinition::neutralValues() const {
    AdjustmentValues values{};
    for (std::size_t i = 0; i < parameters.size() && i < values.size(); ++i) {
        values[i] = parameters[i].neutral;
        if (!parameters[i].neutralText.empty()) values.setText(i, parameters[i].neutralText);
    }
    return values;
}

bool AdjustmentDefinition::isNeutral(const AdjustmentValues& values) const {
    return allNeutral(parameters, values);
}

bool ParameterDefinition::accepts(const std::string& text, std::string& error) const {
    if (text.empty()) return true;
    if (type == ParameterType::CURVE) {
        ToneCurve parsed;
        return ToneCurve::parse(text, curve, parsed, error);
    }
    if (type == ParameterType::COLOR) {
        const std::size_t start = text.front() == '#' ? 1 : 0;
        if (text.size() == start + 6 && std::all_of(text.begin() + static_cast<std::ptrdiff_t>(start), text.end(),
                                                    [](unsigned char c) { return std::isxdigit(c) != 0; })) return true;
        error = "renk \"#rrggbb\" biçiminde olmalı: " + text;
        return false;
    }
    if (type == ParameterType::LUT) return true;
    error = key + " sayı olmalı";
    return false;
}

int AdjustmentDefinition::parameterIndex(const std::string& key) const {
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i].key == key) return static_cast<int>(i);
    }
    return -1;
}

bool AdjustmentRegistry::add(AdjustmentDefinition definition) {
    if (definition.id.empty() || !definition.apply ||
        definition.parameters.size() > static_cast<std::size_t>(MAX_ADJUSTMENT_PARAMETERS)) {
        return false;
    }
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    const bool exists = std::any_of(registry.definitions.begin(), registry.definitions.end(),
                                    [&](const auto& d) { return d->id == definition.id; });
    if (exists) return false;
    registry.definitions.push_back(std::make_unique<AdjustmentDefinition>(std::move(definition)));
    return true;
}

void AdjustmentRegistry::remove(const std::string& id) {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    std::erase_if(registry.definitions, [&](const auto& d) { return d->id == id; });
}

const AdjustmentDefinition* AdjustmentRegistry::find(const std::string& id) {
    installPluginSupport();
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    for (const auto& definition : registry.definitions) {
        if (definition->id == id) return definition.get();
    }
    return nullptr;
}

std::vector<const AdjustmentDefinition*> AdjustmentRegistry::all() {
    installPluginSupport();
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    std::vector<const AdjustmentDefinition*> list;
    list.reserve(registry.definitions.size());
    for (const auto& definition : registry.definitions) list.push_back(definition.get());
    return list;
}

bool AdjustmentRegistry::apply(EngineFactory& engine, const std::string& id, const AdjustmentValues& values, const Kdepth::DepthMap* depth) {
    const AdjustmentDefinition* definition = find(id);
    if (definition == nullptr) return false;
    if (definition->usesDepth() && depth != nullptr && !depth->empty()) {
        definition->applyWithDepth(engine, values, *depth);
        return true;
    }
    definition->apply(engine, values);
    return true;
}

void loadPlugins() {
    installPluginSupport();
    Kplugin::PluginRegistry::loadInstalled();
}

} // namespace Krender
