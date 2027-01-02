#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "MaskData.h"
#include "ToolData.h"
#include "Mask/SelectionShape.h"
#include "Lighting/LightTypes.h"
#include "Style/LayerStyle.h"
#include "Transform/LayerTransform.h"
#include "Transform/WarpField.h"

namespace Kdata {

    // Katman Türleri
    enum class LayerType {
        PIXEL = 0,     // Standart görsel/boyama katmanı
        TEXT = 1,      // Yazı katmanı
        ADJUSTMENT = 2, // Ayar katmanı: kendi görüntüsü yoktur, ayarları altındaki birleşime uygulanır (geçirgen olmayan grupta yalnız üyelere)
        DEPTH = 3,      // Fiziksel katman: derinlik verisi, tuvalde çizilmez (Kdepth)
        LIGHT = 4,      // Işık katmanı: fiziksel katmanın derinliğiyle altındakileri aydınlatır (Klight)
        MATERIAL = 5,   // Materyal katmanı: materyal grafiğini (Knode) maskesi kadar altındakilere uygular
        GROUP = 6,      // Katman grubu: içeriği yoktur, üyeleri Layer::parentId ile bağlanır (Kdata::LayerTree)
        SHAPE = 7,      // Şekil katmanı: düzenlenebilir daire, çizgi, dikdörtgen ya da vektör yolu
        SMART = 8       // Akıllı nesne: kendi çözünürlüğünde saklanan, değiştirilebilen görsel
    };

    // Karışım modları. Numaralar kayda yazılır ve Kernels/BlendModes.cuh ile aynıdır (adlar ve menü sırası orada):
    // değiştirilmez, yenisi sona eklenir.
    enum class BlendMode {
        NORMAL = 0, MULTIPLY, SCREEN, OVERLAY,
        DISSOLVE, DARKEN, COLOR_BURN, LINEAR_BURN, DARKER_COLOR,
        LIGHTEN, COLOR_DODGE, LINEAR_DODGE, LIGHTER_COLOR,
        SOFT_LIGHT, HARD_LIGHT, VIVID_LIGHT, LINEAR_LIGHT, PIN_LIGHT, HARD_MIX,
        DIFFERENCE_BLEND /* DIFFERENCE wingdi.h makrosu */, EXCLUSION, SUBTRACT, DIVIDE,
        HUE, SATURATION, COLOR, LUMINOSITY,
        PASS_THROUGH            // yalnızca grup: üyeler doğrudan alttakilerle karışır
    };
    inline constexpr int BLEND_MODE_COUNT = 28;

    // Fırçayla boyanan piksel maskesi (katman ya da ayar). İçerik LayerStack'tedir: belge çözünürlüğünde 8 bit,
    // 255 görünür / etkili, 0 gizli. id 0: maske yok.
    struct PixelMask {
        int id = 0;
        bool enabled = true;            // kapalıyken maske yok sayılır (silinmez)
        [[nodiscard]] bool exists() const { return id != 0; }
        bool operator==(const PixelMask&) const = default;
    };

    // Maske düğmelerinin isteği; Kui::MaskOperations seçim maskesiyle birlikte uygular. Hedef: seçili ayar,
    // ayar seçili değilse katman.
    enum class MaskRequest {
        NONE,
        ADD,                    // seçim varsa seçileni gösterir, yoksa hepsini
        ADD_HIDDEN,             // seçim varsa seçileni gizler, yoksa hepsini
        INVERT,
        REMOVE,
        APPLY,                  // piksel katmanı: maske alfaya işlenir ve kalkar
        FROM_SELECTION          // var olan maske seçimden yeniden kurulur
    };

    // Tahribatsız dönüşüm (konum, ölçek, döndürme, bükme). Pikseller değişmez; birleştirmede uygulanır.
    using Transform = Kutil::LayerTransform;

    // Ayarın bir parametresinin değeri (anahtar: Krender::ParameterDefinition::key).
    struct AdjustmentParam {
        std::string key;
        float value = 0.0f;
        std::string text;               // eğri, renk ya da LUT parametresi (Krender::ParameterType)
        bool operator==(const AdjustmentParam&) const = default;
    };

    // Katmana bağlı tahribatsız ayar (katmanlar panelinde katmanın alt öğesi); liste sırasıyla uygulanır.
    // kind: ayar kayıt defterindeki kimlik (yerleşik "ayar.parlaklik_kontrast" ya da eklentiden
    // "<eklenti>/<ayar>"). Değerler anahtar → değer listesidir: verilmeyen parametre etkisiz değerindedir;
    // tanımda olmayan anahtar (ör. eklenti kurulu değil) silinmez, kaydedilirken korunur.
    struct LayerAdjustment {
        int id = 0;
        std::string kind;
        std::vector<AdjustmentParam> params;
        bool isVisible = true;

        // Anahtarın değeri; yoksa fallback.
        float value(const std::string& key, float fallback) const {
            for (const AdjustmentParam& param : params) {
                if (param.key == key) return param.value;
            }
            return fallback;
        }
        void setValue(const std::string& key, float newValue) {
            for (AdjustmentParam& param : params) {
                if (param.key == key) {
                    param.value = newValue;
                    return;
                }
            }
            params.push_back({key, newValue, {}});
        }
        const std::string* text(const std::string& key) const {
            for (const AdjustmentParam& param : params) {
                if (param.key == key) return &param.text;
            }
            return nullptr;
        }
        void setText(const std::string& key, std::string newText) {
            for (AdjustmentParam& param : params) {
                if (param.key == key) {
                    param.text = std::move(newText);
                    return;
                }
            }
            params.push_back({key, 0.0f, std::move(newText)});
        }

        // Ayar maskesi: boşsa ayar tüm katmana uygulanır; değilse yalnızca bu
        // seçimde (normalize şekiller + kaynak pikseli cinsinden yumuşatma).
        std::vector<Kutil::SelectionShape> maskShapes;
        float maskFeather = 0.0f;

        // Fırçayla boyanan maske; varsa şekil maskesinin yerine geçer (boyamaya başlayınca şekil piksele çevrilir).
        PixelMask pixelMask;

        // Piksel seçimiyle (sihirli değnek) maskelendiyse seçimin imzası: aynı seçimle aynı ayar ikinci kez eklenmez. Kaydedilmez.
        std::uint64_t maskSource = 0;

        bool hasMask() const { return !maskShapes.empty() || pixelMask.exists(); }
    };

    // Metin katmanının içeriği (düzenlenebilir; piksel hali Kui::TextPipeline'da üretilir).
    struct TextContent {
        std::string text;
        float x = 0.1f;                 // normalize çapa: hizalamaya göre sol / orta / sağ kenar (kutuda sol kenar)
        float y = 0.1f;                 // normalize çapa: ilk satırın üst kenarı
        float boxWidth = 0.0f;          // > 0: kutu metni (normalize genişlik, x = sol kenar, satırlar sarılır)
        TextStyle style;

        // Son rasterleştirmenin normalize sınır kutusu (tuvalde seçme / düzenleme kutusu).
        // Hesaplanan değerdir; karşılaştırmaya ve kayda girmez.
        float boundsX = 0.0f;
        float boundsY = 0.0f;
        float boundsWidth = 0.0f;
        float boundsHeight = 0.0f;

        bool sameContent(const TextContent& other) const {
            return text == other.text && x == other.x && y == other.y && boxWidth == other.boxWidth &&
                   style == other.style;
        }
    };

    // Akıllı nesnenin özgün görseli. Katmanlar ve geçmiş adımları paylaşır; kurulduktan sonra değişmez.
    struct SmartSource {
        std::uint64_t serial = 0;       // içeriğin kimliği (Kui::SmartObjects verir, kaydedilmez)
        std::string name;               // özgün dosyanın adı
        int width = 0;
        int height = 0;
        std::vector<unsigned char> rgba;    // satır 0 alt kenar
    };
    // placement: özgün görselin bütününün (0-1) tuvaldeki yeri; dayanak sol üst köşe, katmanın dönüşümü üstüne uygulanır.
    struct SmartContent {
        std::shared_ptr<const SmartSource> source;
        Transform placement{0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, {}};
        bool operator==(const SmartContent&) const = default;
    };

    // Materyal katmanının dışarı açık bir girişine verilen değer.
    struct MaterialValue {
        int node = 0;
        std::string input;              // NodeCatalog port kimliği
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;

        bool operator==(const MaterialValue&) const = default;
    };

    enum class MaterialProjection { FLAT = 0, DEPTH = 1 };

    // Materyal katmanı (LayerType::MATERIAL). Grafik dosyaya bağlıdır ve kopyası
    // katmanda durur: dosya değişince güncelleme önerilir, dosya kaybolsa da katman
    // çalışır. Maske ayar maskeleriyle aynı yapıdadır (boş: tüm resim).
    struct MaterialLayerSettings {
        std::string filePath;                         // UTF-8; boş: dosyasız
        std::string graphText;                        // .kvlcm-materyal içeriği (gömülü kopya)
        std::vector<MaterialValue> values;            // dışarı açık girişlerin katmandaki değerleri

        std::vector<Kutil::SelectionShape> maskShapes;
        float maskFeather = 0.0f;                     // kaynak pikseli

        MaterialProjection projection = MaterialProjection::FLAT;
        int depthLayerId = -1;                        // derinliğe sarılı: fiziksel katman
        float relief = 0.06f;                         // derinlik 1 → görüntü genişliğinin bu kadarı
        float scale = 1.0f;
        float rotation = 0.0f;                        // derece
        float offsetX = 0.0f;                         // görüntü boyutunun oranı
        float offsetY = 0.0f;
        float time = 0.0f;                            // zaman düğümünün değeri (saniye)

        bool operator==(const MaterialLayerSettings&) const = default;
    };

    // Işık efektinin kurduğu grubun işareti: seçilince Özellikler'de aynı panel açılır (Kui::LightEffects).
    struct LightEffectTag {
        std::string package;            // içerik kimliği (Kplugin::ContentItem::id); boş: ışık efekti değil
        float color[3] = {1.0f, 0.13f, 0.19f};
        float color2[3] = {0.05f, 0.8f, 1.0f};
        float power = 1.0f;             // 0-1.5
        bool operator==(const LightEffectTag&) const = default;
    };

    struct Layer {
        int id;
        std::string name;

        LayerType type = LayerType::PIXEL;
        BlendMode blendMode = BlendMode::NORMAL;

        bool isVisible = true;
        bool isLocked = false;
        float opacity = 1.0f;

        Transform transform;           // PIXEL, TEXT, SHAPE, SMART, GROUP: tuvaldeki konum, boyut ve biçim (maskeleri birlikte taşınır)
        // Sıvılaştırma (arka plan, PIXEL, TEXT, SHAPE, SMART): katmanın kendi uzayında, dönüşümden önce. Boş: yok. Alan
        // paylaşılır ve değişmez kabul edilir; düzenleyen (Kui::LiquifyTool) kopyasını değiştirir.
        std::shared_ptr<const Kutil::WarpField> liquify;
        std::string sourcePath = "";   // Eğer dışarıdan sürüklenmiş bir PNG ise orijinal yolu

        unsigned int thumbnailTextureID = 0;  // sahibi katman değilse (ör. kütüphane küçük resmi) silinmez
        MaskData layerMask;

        int parentId = -1;             // içinde olduğu grubun kimliği (-1: kök)
        bool isExpanded = true;        // GROUP: listede açık mı
        bool isClipped = false;        // kırpma maskesi: yalnızca altındaki katmanın kapladığı yerde görünür
        PixelMask pixelMask;           // fırçayla boyanan katman maskesi

        // Katman stilleri (gölge, ışıma, kontur, neon …): PIXEL, TEXT, SHAPE, SMART ve GROUP; ADJUSTMENT'ta maskesinin alanı. Kırpılmış katmanlar da
        // dahil edildikten sonra uygulanır.
        Kutil::LayerStyles styles;

        LightEffectTag lightEffect;    // yalnızca GROUP

        // Rötuş katmanı: klonlama, iyileştirme ve doldurmanın yazıldığı piksel katmanı.
        bool isRetouch = false;

        // Arka plan: projenin görseli. Her zaman en alttadır, silinemez.
        bool isBackground = false;

        // Bu katmana uygulanan ayarlar (fiziksel katmanda boş kalır).
        std::vector<LayerAdjustment> adjustments;

        // Yalnızca TEXT katmanında anlamlıdır.
        TextContent text;

        // Yalnızca SHAPE katmanında anlamlıdır (piksel hali Kui::ShapePipeline'da üretilir).
        ShapeContent shape;

        // Yalnızca SMART katmanında anlamlıdır (piksel hali Kui::SmartObjects'te üretilir).
        SmartContent smart;

        // Yalnızca LIGHT katmanında anlamlıdır: ışıklar ve derinliğin alındığı fiziksel katman.
        Klight::LightingSettings lighting;
        int lightDepthLayerId = -1;

        // Yalnızca MATERIAL katmanında anlamlıdır.
        MaterialLayerSettings material;
    };

    // Katman stili alabilir mi? Ayar katmanında stilin kenarı maskesidir. Arka planın kenarı yoktur; ışık, materyal ve derinlik katmanı kendi görüntüsünü taşımaz.
    inline bool canStyle(const Layer& layer) {
        return !layer.isBackground && (layer.type == LayerType::PIXEL || layer.type == LayerType::TEXT || layer.type == LayerType::SHAPE ||
                                       layer.type == LayerType::SMART || layer.type == LayerType::GROUP ||
                                       (layer.type == LayerType::ADJUSTMENT && layer.pixelMask.exists()));
    }

    struct LayerData {
        std::vector<Layer> layers;      // indeks 0 en alttaki katman
        int activeLayerIndex = -1;
        int nextLayerId = 1;

        int activeAdjustmentId = -1;    // aktif katmanın seçili ayarı (-1: katmanın kendisi seçili)
        int nextAdjustmentId = 1;

        int nextMaskId = 1;
        bool maskEditing = false;       // fırça / silgi seçili katmanın ya da ayarın maskesine boyar
        bool maskOverlay = true;        // düzenlerken gizlenen yer kırmızıyla gösterilir
        MaskRequest maskRequest = MaskRequest::NONE;

        // Projenin açıldığında kayıtlı olduğu eklentiler (kimlik, sürüm). Kaydederken, kurulu olmayan
        // bir eklentinin kaydı korunur (eklenti bulunamadı: ayarları etkisiz ama silinmez).
        std::vector<std::pair<std::string, std::string>> usedPlugins;

        bool hasActiveLayer() const {
            return activeLayerIndex >= 0 && activeLayerIndex < layers.size();
        }

        // Fırçanın boyadığı maske: seçili ayarınki, ayar seçili değilse katmanınki. Seçim yoksa nullptr.
        PixelMask* activeMask() {
            if (!hasActiveLayer()) return nullptr;
            Layer& layer = layers[activeLayerIndex];
            for (LayerAdjustment& adjustment : layer.adjustments) {
                if (adjustment.id == activeAdjustmentId) return &adjustment.pixelMask;
            }
            return layer.type == LayerType::DEPTH ? nullptr : &layer.pixelMask;
        }
        const PixelMask* activeMask() const { return const_cast<LayerData*>(this)->activeMask(); }
    };
}