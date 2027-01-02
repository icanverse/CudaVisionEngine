#include "Persistence/PsdImport.h"

#include "Cuda/GpuMemory.h"
#include "Import/ImageReader.h"
#include "Import/PsdReader.h"
#include "Kernels/BlendModes.cuh"
#include "Persistence/FileDialogs.h"
#include "Platform/Locale.h"
#include "Processing/SmartObjects.h"
#include "Render/ColorProfile.h"
#include "stb_image_resize.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <set>

using Kcore::tr;

namespace Kui {

namespace {

constexpr int MAX_SIDE = 8192;                  // AdjustmentPipeline::MAX_DOCUMENT_SIDE
constexpr double MEMORY_SHARE = 0.6;            // katmanlar boş belleğin en çok bu kadarını kaplar
constexpr double PI = 3.14159265358979323846;

struct BlendKey {
    const char* key;
    Kdata::BlendMode mode;
};
constexpr BlendKey BLEND_KEYS[] = {
    {"norm", Kdata::BlendMode::NORMAL}, {"diss", Kdata::BlendMode::DISSOLVE}, {"dark", Kdata::BlendMode::DARKEN},
    {"mul ", Kdata::BlendMode::MULTIPLY}, {"idiv", Kdata::BlendMode::COLOR_BURN}, {"lbrn", Kdata::BlendMode::LINEAR_BURN},
    {"dkCl", Kdata::BlendMode::DARKER_COLOR}, {"lite", Kdata::BlendMode::LIGHTEN}, {"scrn", Kdata::BlendMode::SCREEN},
    {"div ", Kdata::BlendMode::COLOR_DODGE}, {"lddg", Kdata::BlendMode::LINEAR_DODGE}, {"lgCl", Kdata::BlendMode::LIGHTER_COLOR},
    {"over", Kdata::BlendMode::OVERLAY}, {"sLit", Kdata::BlendMode::SOFT_LIGHT}, {"hLit", Kdata::BlendMode::HARD_LIGHT},
    {"vLit", Kdata::BlendMode::VIVID_LIGHT}, {"lLit", Kdata::BlendMode::LINEAR_LIGHT}, {"pLit", Kdata::BlendMode::PIN_LIGHT},
    {"hMix", Kdata::BlendMode::HARD_MIX}, {"diff", Kdata::BlendMode::DIFFERENCE_BLEND}, {"smud", Kdata::BlendMode::EXCLUSION},
    {"fsub", Kdata::BlendMode::SUBTRACT}, {"fdiv", Kdata::BlendMode::DIVIDE}, {"hue ", Kdata::BlendMode::HUE},
    {"sat ", Kdata::BlendMode::SATURATION}, {"colr", Kdata::BlendMode::COLOR}, {"lum ", Kdata::BlendMode::LUMINOSITY},
    {"pass", Kdata::BlendMode::PASS_THROUGH},
};

Kdata::BlendMode blendOf(const std::string& key) {
    for (const BlendKey& known : BLEND_KEYS) {
        if (key == known.key) return known.mode;
    }
    return Kdata::BlendMode::NORMAL;
}

// Ayar katmanının adı (dosyadaki anahtardan)
const char* adjustmentName(const std::string& key) {
    static const std::map<std::string, const char*> NAMES = {
        {"levl", "Seviyeler"}, {"curv", "Eğriler"}, {"expA", "Pozlama"}, {"vibA", "Canlılık"}, {"hue ", "Ton ve doygunluk"},
        {"hue2", "Ton ve doygunluk"}, {"blnc", "Renk dengesi"}, {"blwh", "Siyah beyaz"}, {"phfl", "Fotoğraf filtresi"},
        {"mixr", "Kanal karıştırıcı"}, {"clrL", "Renk tablosu"}, {"nvrt", "Ters çevir"}, {"post", "Posterleştir"}, {"thrs", "Eşik"},
        {"grdm", "Degrade eşlemi"}, {"selc", "Seçici renk"}, {"brit", "Parlaklık ve kontrast"}, {"CgEd", "Parlaklık ve kontrast"},
        {"GdFl", "Degrade dolgusu"}, {"PtFl", "Desen dolgusu"}};
    const auto found = NAMES.find(key);
    return found != NAMES.end() ? tr(found->second) : tr("Ayar");
}

// Belgenin renk profilinden çalışma uzayına (sRGB)
void toWorkingSpace(std::vector<unsigned char>& rgba, const std::vector<unsigned char>& profile) {
    if (profile.empty() || rgba.empty()) return;
    std::vector<float> values(rgba.size());
    std::transform(rgba.begin(), rgba.end(), values.begin(), [](unsigned char v) { return v / 255.0f; });
    std::string note;
    Krender::ColorManagement::toWorkingSpace(values.data(), values.size() / 4, 4, profile, note);
    std::transform(values.begin(), values.end(), rgba.begin(),
                   [](float v) { return static_cast<unsigned char>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); });
}

// PSD stillerini katmana yazar. Karışım kipleri ve eğri biçimleri taşınmaz: görünüm Photoshop'takine yakındır, aynı değildir.
void applyEffects(const Kio::PsdLayer& source, const std::vector<unsigned char>& profile, Kutil::LayerStyles& styles) {
    using Kind = Kio::PsdLayer::Effect::Kind;
    constexpr float BEVEL_DEPTH = 0.6f;             // Photoshop'un %100 derinliği
    const auto color = [&](const float (&from)[3], float (&to)[3]) {
        std::copy(std::begin(from), std::end(from), to);
        std::string note;
        if (!profile.empty()) Krender::ColorManagement::toWorkingSpace(to, 1, 3, profile, note);
    };
    for (const Kio::PsdLayer::Effect& effect : source.effects) {
        static const std::map<Kind, Kutil::StyleKind> KINDS = {
            {Kind::SHADOW, Kutil::StyleKind::SHADOW}, {Kind::INNER_SHADOW, Kutil::StyleKind::INNER_SHADOW}, {Kind::GLOW, Kutil::StyleKind::GLOW},
            {Kind::INNER_GLOW, Kutil::StyleKind::INNER_GLOW}, {Kind::STROKE, Kutil::StyleKind::STROKE}, {Kind::COLOR, Kutil::StyleKind::COLOR},
            {Kind::BEVEL, Kutil::StyleKind::BEVEL}};
        Kutil::StyleEffect& target = styles.at(KINDS.at(effect.kind));
        target.enabled = true;
        color(effect.color, target.color);
        if (effect.kind == Kind::BEVEL) color(effect.color2, target.color2);
        target.opacity = effect.opacity;
        target.size = effect.size;
        target.distance = effect.distance;
        target.angle = std::remainder(effect.angle, 360.0f);
        target.amount = effect.kind == Kind::BEVEL ? effect.amount * BEVEL_DEPTH : effect.amount;
        target.mode = effect.position;
    }
}

// Belge boyutunda tuvale yerleştirir (satır 0 üst → alt kenar) ve gerekiyorsa sınıra küçültür.
PageSnapshot::Pixels onCanvas(const std::vector<unsigned char>& source, int channels, int left, int top, int width, int height,
                              unsigned char outside, int documentWidth, int documentHeight, int targetWidth, int targetHeight) {
    PageSnapshot::Pixels canvas;
    canvas.width = documentWidth;
    canvas.height = documentHeight;
    canvas.rgba.assign(static_cast<std::size_t>(documentWidth) * documentHeight * channels, outside);
    const int x0 = std::max(left, 0), x1 = static_cast<int>(std::min<long long>(static_cast<long long>(left) + width, documentWidth));
    const int y0 = std::max(top, 0), y1 = static_cast<int>(std::min<long long>(static_cast<long long>(top) + height, documentHeight));
    if (!source.empty() && x1 > x0) {
        for (int y = y0; y < y1; ++y) {
            const unsigned char* in = source.data() + (static_cast<std::size_t>(y - top) * width + (x0 - left)) * channels;
            unsigned char* out = canvas.rgba.data() + (static_cast<std::size_t>(documentHeight - 1 - y) * documentWidth + x0) * channels;
            std::copy_n(in, static_cast<std::size_t>(x1 - x0) * channels, out);
        }
    }
    if (targetWidth != documentWidth || targetHeight != documentHeight) {
        std::vector<unsigned char> fitted(static_cast<std::size_t>(targetWidth) * targetHeight * channels);
        stbir_resize_uint8_generic(canvas.rgba.data(), documentWidth, documentHeight, 0, fitted.data(), targetWidth, targetHeight, 0, channels,
                                   channels == 4 ? 3 : STBIR_ALPHA_CHANNEL_NONE, 0, STBIR_EDGE_CLAMP, STBIR_FILTER_DEFAULT,
                                   STBIR_COLORSPACE_LINEAR, nullptr);
        canvas.rgba = std::move(fitted);
        canvas.width = targetWidth;
        canvas.height = targetHeight;
    }
    return canvas;
}

// Gömülü akıllı nesne: köşeleri döndürülmüş bir dikdörtgense ve görüntüsü katmanın pikselleriyle uyuşuyorsa düzenlenebilir
// gelir; değilse (eğik, bükülmüş, süzgeçli, okunamayan) Photoshop'un çizdiği pikseller kullanılır.
bool smartContent(const Kio::PsdLayer& layer, const Kio::PsdDocument& document, Kdata::SmartContent& content) {
    if (layer.smartSource < 0 || !layer.smartPlain || layer.rgba.empty()) return false;
    const double* c = layer.corners;
    const double ux = c[2] - c[0], uy = c[3] - c[1], vx = c[6] - c[0], vy = c[7] - c[1];
    const double lengthU = std::hypot(ux, uy), lengthV = std::hypot(vx, vy);
    if (lengthU < 1.0 || lengthV < 1.0) return false;
    if (std::fabs(c[2] + c[6] - c[0] - c[4]) > 0.5 || std::fabs(c[3] + c[7] - c[1] - c[5]) > 0.5) return false;     // paralelkenar değil
    if (std::fabs(ux * vx + uy * vy) / (lengthU * lengthV) > 0.002) return false;                                 // eğik

    const Kio::PsdDocument::File& file = document.files[layer.smartSource];
    Kio::FloatImage image;
    std::string error;
    if (!Kio::ImageReader::readMemory(file.bytes, file.name, 4, true, image, error) || image.width <= 0 || image.height <= 0 ||
        std::max(image.width, image.height) > SmartObjects::MAX_SOURCE_SIDE) return false;
    std::string note;
    Krender::ColorManagement::toWorkingSpace(image.pixels.data(), static_cast<std::size_t>(image.width) * image.height, 4, image.iccProfile, note);

    // Karşılaştırma: düzenli aralıklı noktalarda katmanın pikseli ile özgün görsel (yalnız iki yanda da opak olan yerler)
    double difference = 0.0;
    int compared = 0;
    constexpr int GRID = 24;
    const int blockX = std::max(1, static_cast<int>(image.width / lengthU)), blockY = std::max(1, static_cast<int>(image.height / lengthV));
    for (int j = 0; j < GRID; ++j) {
        for (int i = 0; i < GRID; ++i) {
            const double u = (i + 0.5) / GRID, v = (j + 0.5) / GRID;
            const int x = static_cast<int>(std::floor(c[0] + ux * u + vx * v)) - layer.left;
            const int y = static_cast<int>(std::floor(c[1] + uy * u + vy * v)) - layer.top;
            if (x < 0 || y < 0 || x >= layer.width || y >= layer.height) continue;
            const unsigned char* drawn = &layer.rgba[(static_cast<std::size_t>(y) * layer.width + x) * 4];
            double sum[4] = {};
            for (int by = 0; by < blockY; ++by) {
                for (int bx = 0; bx < blockX; ++bx) {
                    const int sx = std::clamp(static_cast<int>(u * image.width) + bx - blockX / 2, 0, image.width - 1);
                    const int sy = std::clamp(static_cast<int>(v * image.height) + by - blockY / 2, 0, image.height - 1);
                    const float* p = &image.pixels[(static_cast<std::size_t>(image.height - 1 - sy) * image.width + sx) * 4];
                    for (int k = 0; k < 4; ++k) sum[k] += p[k] * 255.0 / (blockX * blockY);
                }
            }
            if (drawn[3] < 250 || sum[3] < 250.0) continue;
            for (int k = 0; k < 3; ++k) difference += std::fabs(sum[k] - drawn[k]) / 3.0;
            ++compared;
        }
    }
    if (compared < GRID || difference / compared > 14.0) return false;

    std::vector<unsigned char> rgba(image.pixels.size());
    std::transform(image.pixels.begin(), image.pixels.end(), rgba.begin(),
                   [](float v) { return static_cast<unsigned char>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); });
    content.source = SmartObjects::make(FileDialogs::toUtf8(FileDialogs::fromUtf8(file.name).stem()), image.width, image.height, std::move(rgba));
    content.placement.posX = static_cast<float>(c[0] / document.width);
    content.placement.posY = static_cast<float>(c[1] / document.height);
    content.placement.scaleX = static_cast<float>(lengthU / document.width);
    content.placement.scaleY = static_cast<float>((ux * vy - uy * vx < 0.0 ? -lengthV : lengthV) / document.height);
    content.placement.rotation = static_cast<float>(std::atan2(uy, ux) * 180.0 / PI);
    return content.source != nullptr;
}

} // namespace

bool PsdImport::isPsd(const std::string& pathUtf8) {
    std::string extension = FileDialogs::toUtf8(FileDialogs::fromUtf8(pathUtf8).extension());
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return extension == ".psd" || extension == ".psb";
}

bool PsdImport::read(const std::string& pathUtf8, Result& result) {
    result = Result{};
    try {
        std::ifstream stream(FileDialogs::fromUtf8(pathUtf8), std::ios::binary);
        const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
        if (!Kio::PsdReader::isPsd(bytes)) return false;

        // Okuyucu yalnızca katmanların kendi kutularını tutar; belge boyutundaki tuvaller bellek denetiminden sonra kurulur.
        Kio::PsdDocument document;
        std::string error;
        if (!Kio::PsdReader::decodeLayers(bytes, document, error)) {
            std::cerr << "[PsdImport] " << pathUtf8 << ": " << error << "\n";
            result.notes = tr("PSD'nin katmanları okunamadı; birleşik görüntüsü açıldı.");
            return false;
        }
        const auto drawable = std::count_if(document.layers.begin(), document.layers.end(), [](const Kio::PsdLayer& layer) { return !layer.rgba.empty(); });
        if (drawable == 0) return false;
        const double scale = std::min(1.0, static_cast<double>(MAX_SIDE) / std::max(document.width, document.height));
        const int width = std::max(1, static_cast<int>(document.width * scale + 0.5));
        const int height = std::max(1, static_cast<int>(document.height * scale + 0.5));
        const auto masks = std::count_if(document.layers.begin(), document.layers.end(), [](const Kio::PsdLayer& layer) { return layer.mask.exists; });
        std::size_t available = 0;
        (void)Kcore::GpuMemory::systemMemory(&available);
        const double needed = (static_cast<double>(drawable) + 1.0 + masks * 0.25) * width * height * 4.0;
        if (available > 0 && needed > available * MEMORY_SHARE) {
            result.notes = tr("PSD'nin katmanları belleğe sığmıyor; birleşik görüntüsü açıldı.");
            return false;
        }

        auto page = std::make_shared<PageSnapshot>();
        Kdata::Layer background;
        background.id = 0;
        background.isBackground = true;
        background.isVisible = false;
        background.name = tr("Boş zemin");
        page->layers.layers.push_back(background);

        std::vector<int> ids(document.layers.size(), -1);       // PSD sırası → katman kimliği (-1: alınmadı)
        int nextId = 1, nextMask = 1;
        for (std::size_t i = 0; i < document.layers.size(); ++i) ids[i] = nextId++;
        std::map<std::string, int> adjustments;
        int styled = 0, unsupportedStyles = 0, texts = 0, shapes = 0, frozen = 0;
        std::set<int> dropped;                                  // kırpma tabanı alınmayan gruplar (üst kimliği)

        for (std::size_t i = 0; i < document.layers.size(); ++i) {
            Kio::PsdLayer& source = document.layers[i];
            const int parent = source.parent >= 0 ? ids[source.parent] : -1;
            if (!source.clipped) dropped.erase(parent);
            if (source.kind == Kio::PsdLayer::Kind::ADJUSTMENT || (source.kind == Kio::PsdLayer::Kind::SHAPE && source.rgba.empty())) {
                if (source.visible) ++adjustments[source.kind == Kio::PsdLayer::Kind::SHAPE ? tr("vektör şekil") : adjustmentName(source.adjustment)];
                if (!source.clipped) dropped.insert(parent);
                continue;
            }
            Kdata::Layer layer;
            layer.id = ids[i];
            layer.name = source.name.empty() ? tr("Katman") : source.name;
            layer.parentId = parent;
            layer.isVisible = source.visible;
            layer.isClipped = source.clipped && dropped.count(parent) == 0;
            layer.opacity = source.opacity;
            layer.blendMode = blendOf(source.blend);
            layer.isExpanded = source.expanded;
            applyEffects(source, document.iccProfile, layer.styles);
            if (source.visible && !source.effects.empty()) ++styled;
            if (source.visible && source.otherEffects) ++unsupportedStyles;
            // Dolgu opaklığı stilsiz katmanda katmanın opaklığıyla aynı işi yapar.
            if (source.effects.empty()) layer.opacity *= source.fillOpacity;
            else layer.styles.fillOpacity = source.fillOpacity;
            if (source.mask.exists && source.mask.width >= 0) {
                layer.pixelMask.id = nextMask++;
                layer.pixelMask.enabled = source.mask.enabled;
                page->masks.emplace(layer.pixelMask.id, onCanvas(source.mask.values, 1, source.mask.left, source.mask.top, source.mask.width, source.mask.height,
                                                                 source.mask.outside, document.width, document.height, width, height));
                source.mask.values = {};
            }
            if (source.kind == Kio::PsdLayer::Kind::GROUP) {
                layer.type = Kdata::LayerType::GROUP;
            } else {
                if (layer.blendMode == Kdata::BlendMode::PASS_THROUGH) layer.blendMode = Kdata::BlendMode::NORMAL;
                toWorkingSpace(source.rgba, document.iccProfile);
                if (source.kind == Kio::PsdLayer::Kind::SMART_OBJECT && smartContent(source, document, layer.smart)) {
                    layer.type = Kdata::LayerType::SMART;
                } else {
                    if (source.kind == Kio::PsdLayer::Kind::TEXT) ++texts;
                    if (source.kind == Kio::PsdLayer::Kind::SHAPE) ++shapes;
                    if (source.kind == Kio::PsdLayer::Kind::SMART_OBJECT) ++frozen;
                    page->pixels.emplace(layer.id, onCanvas(source.rgba, 4, source.left, source.top, source.width, source.height, 0,
                                                            document.width, document.height, width, height));
                }
                source.rgba = {};
            }
            page->layers.layers.push_back(std::move(layer));
        }

        // Açılışta görünümü değiştiren bir şey okunmadıysa karşılaştırma için Photoshop'un kendi görüntüsü
        bool reference = false;
        if ((!adjustments.empty() || styled > 0 || unsupportedStyles > 0) && document.hasMerged) {
            Kio::FloatImage merged;
            if (Kio::ImageReader::readMemory(bytes, "belge.psd", 4, false, merged, error) && merged.width == document.width && merged.height == document.height) {
                std::string note;
                Krender::ColorManagement::toWorkingSpace(merged.pixels.data(), static_cast<std::size_t>(merged.width) * merged.height, 4, merged.iccProfile, note);
                std::vector<unsigned char> rgba(merged.pixels.size());
                std::transform(merged.pixels.begin(), merged.pixels.end(), rgba.begin(),
                               [](float v) { return static_cast<unsigned char>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); });
                Kdata::Layer layer;
                layer.id = nextId++;
                layer.name = tr("Photoshop'taki görünüm");
                layer.isVisible = false;
                page->pixels.emplace(layer.id, onCanvas(rgba, 4, 0, 0, merged.width, merged.height, 0, document.width, document.height, width, height));
                page->layers.layers.push_back(std::move(layer));
                reference = true;
            }
        }

        // İleti: yalnız kullanıcının bilmesi gerekenler
        std::string& notes = result.notes;
        const auto add = [&notes](const std::string& text) { notes += (notes.empty() ? "" : " ") + text; };
        if (!adjustments.empty()) {
            std::string names;
            for (const auto& [name, count] : adjustments) names += (names.empty() ? "" : ", ") + name + (count > 1 ? " ×" + std::to_string(count) : "");
            add(tr("Alınamayan katmanlar: ") + names + ".");
        }
        if (styled > 0) add(std::to_string(styled) + tr(" katmanın stilleri düzenlenebilir geldi; görünümleri az da olsa farklı olabilir."));
        if (unsupportedStyles > 0) add(std::to_string(unsupportedStyles) + tr(" katmanda karşılığı olmayan stil alınamadı (degrade, desen gibi)."));
        if (texts > 0) add(std::to_string(texts) + tr(" yazı katmanı resim olarak geldi."));
        if (shapes > 0) add(std::to_string(shapes) + tr(" şekil katmanı resim olarak geldi."));
        if (frozen > 0) add(std::to_string(frozen) + tr(" akıllı nesne resim olarak geldi."));
        if (document.approximateColor) add(tr("CMYK renkler yaklaşık çevrildi."));
        if (reference) add(tr("Karşılaştırmanız için Photoshop'taki görünüm en üstte, gizli katmanda."));
        if (!notes.empty()) notes = tr("PSD katmanlarıyla açıldı. ") + notes;

        result.page = std::move(page);
        result.width = document.width;
        result.height = document.height;
        result.resolution = std::max(1, static_cast<int>(std::lround(document.resolution)));
        return true;
    } catch (const std::exception& exception) {
        std::cerr << "[PsdImport] " << pathUtf8 << ": " << exception.what() << "\n";
        result = Result{};
        result.notes = tr("PSD'nin katmanları okunamadı; birleşik görüntüsü açıldı.");
        return false;
    }
}

} // namespace Kui
