#pragma once
#include <string>
#include <utility>
#include <vector>
#include "MaskData.h"
#include "ToolData.h"
#include "Mask/SelectionShape.h"
#include "Lighting/LightTypes.h"

namespace Kdata {

    // Katman Türleri
    enum class LayerType {
        PIXEL = 0,     // Standart görsel/boyama katmanı
        TEXT = 1,      // Yazı katmanı
        ADJUSTMENT = 2, // Ayar katmanı (Parlaklık, Kontrast vb.)
        DEPTH = 3,      // Fiziksel katman: derinlik verisi, tuvalde çizilmez (Kdepth)
        LIGHT = 4,      // Işık katmanı: fiziksel katmanın derinliğiyle altındakileri aydınlatır (Klight)
        MATERIAL = 5    // Materyal katmanı: materyal grafiğini (Knode) maskesi kadar altındakilere uygular
    };

    // Karışım Modları (Blend Modes)
    enum class BlendMode {
        NORMAL = 0,
        MULTIPLY,
        SCREEN,
        OVERLAY
    };

    // Transform (Konum, Ölçek, Döndürme)
    struct Transform {
        float posX = 0.0f;
        float posY = 0.0f;
        float scaleX = 1.0f;
        float scaleY = 1.0f;
        float rotation = 0.0f; // Derece cinsinden açı
    };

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

        bool hasMask() const { return !maskShapes.empty(); }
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

    struct Layer {
        int id;
        std::string name;

        LayerType type = LayerType::PIXEL;
        BlendMode blendMode = BlendMode::NORMAL;

        bool isVisible = true;
        bool isLocked = false;
        float opacity = 1.0f;

        Transform transform;           // Katmanın tuvaldeki konumu ve boyutu
        std::string sourcePath = "";   // Eğer dışarıdan sürüklenmiş bir PNG ise orijinal yolu

        unsigned int thumbnailTextureID = 0;  // sahibi katman değilse (ör. kütüphane küçük resmi) silinmez
        MaskData layerMask;

        // Arka plan: projenin görseli. Her zaman en alttadır, silinemez.
        bool isBackground = false;

        // Bu katmana uygulanan ayarlar (fiziksel katmanda boş kalır).
        std::vector<LayerAdjustment> adjustments;

        // Yalnızca TEXT katmanında anlamlıdır.
        TextContent text;

        // Yalnızca LIGHT katmanında anlamlıdır: ışıklar ve derinliğin alındığı fiziksel katman.
        Klight::LightingSettings lighting;
        int lightDepthLayerId = -1;

        // Yalnızca MATERIAL katmanında anlamlıdır.
        MaterialLayerSettings material;
    };

    struct LayerData {
        std::vector<Layer> layers;      // indeks 0 en alttaki katman
        int activeLayerIndex = -1;
        int nextLayerId = 1;

        int activeAdjustmentId = -1;    // aktif katmanın seçili ayarı (-1: katmanın kendisi seçili)
        int nextAdjustmentId = 1;

        // Projenin açıldığında kayıtlı olduğu eklentiler (kimlik, sürüm). Kaydederken, kurulu olmayan
        // bir eklentinin kaydı korunur (eklenti bulunamadı: ayarları etkisiz ama silinmez).
        std::vector<std::pair<std::string, std::string>> usedPlugins;

        bool hasActiveLayer() const {
            return activeLayerIndex >= 0 && activeLayerIndex < layers.size();
        }
    };
}