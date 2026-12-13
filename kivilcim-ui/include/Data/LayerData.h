#pragma once
#include <string>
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
        LIGHT = 4       // Işık katmanı: fiziksel katmanın derinliğiyle altındakileri aydınlatır (Klight)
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

    // Katmana bağlı tahribatsız ayar (katmanlar panelinde katmanın alt öğesi).
    // params içinde yalnızca type'a ait alanlar kullanılır; liste sırasıyla uygulanır.
    struct LayerAdjustment {
        int id = 0;
        AdjustmentTool type = AdjustmentTool::NONE;
        AdjustmentContext params;
        bool isVisible = true;

        // Ayar maskesi: boşsa ayar tüm katmana uygulanır; değilse yalnızca bu
        // seçimde (normalize şekiller + kaynak pikseli cinsinden yumuşatma).
        std::vector<Kutil::SelectionShape> maskShapes;
        float maskFeather = 0.0f;

        bool hasMask() const { return !maskShapes.empty(); }
    };

    // Metin katmanının içeriği (düzenlenebilir; piksel hali Kui::TextPipeline'da üretilir).
    struct TextContent {
        std::string text;
        float x = 0.1f;                 // normalize çapa: hizalamaya göre sol / orta / sağ kenar
        float y = 0.1f;                 // normalize çapa: ilk satırın üst kenarı
        TextStyle style;

        // Son rasterleştirmenin normalize sınır kutusu (tuvalde seçme / düzenleme kutusu).
        // Hesaplanan değerdir; karşılaştırmaya ve kayda girmez.
        float boundsX = 0.0f;
        float boundsY = 0.0f;
        float boundsWidth = 0.0f;
        float boundsHeight = 0.0f;

        bool sameContent(const TextContent& other) const {
            return text == other.text && x == other.x && y == other.y && style == other.style;
        }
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
    };

    struct LayerData {
        std::vector<Layer> layers;      // indeks 0 en alttaki katman
        int activeLayerIndex = -1;
        int nextLayerId = 1;

        int activeAdjustmentId = -1;    // aktif katmanın seçili ayarı (-1: katmanın kendisi seçili)
        int nextAdjustmentId = 1;

        bool hasActiveLayer() const {
            return activeLayerIndex >= 0 && activeLayerIndex < layers.size();
        }
    };
}