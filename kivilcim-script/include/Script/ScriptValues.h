#ifndef KIVILCIM_SCRIPT_SCRIPT_SCRIPTVALUES_H
#define KIVILCIM_SCRIPT_SCRIPT_SCRIPTVALUES_H

#include <memory>
#include <string>
#include <vector>

namespace Kscript {

    using ImageHandle = int;
    inline constexpr ImageHandle NO_IMAGE = -1;

    // Metin katmanı (çalışma alanındaki TextStyle ile aynı anlamlar; konum normalize,
    // boyutlar görüntü pikseli).
    struct TextSpec {
        std::string text;
        float x = 0.1f;
        float y = 0.1f;
        float boxWidth = 0.0f;           // > 0: kutu metni (normalize genişlik)
        std::string font;                // boş: Inter
        float size = 48.0f;
        float color[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        int alignment = 0;               // 0 sol, 1 orta, 2 sağ
        bool bold = false;
        bool italic = false;
        bool outline = false;
        float outlineWidth = 2.0f;
        float outlineColor[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        bool shadow = false;
        float shadowX = 3.0f;
        float shadowY = 3.0f;
        float shadowBlur = 4.0f;
        float shadowColor[4] = {0.0f, 0.0f, 0.0f, 0.6f};
    };

    // Işık kaynağı (Klight::LightSource ile aynı anlamlar).
    struct LightSpec {
        enum class Kind { POINT = 0, PARALLEL = 1, SPOT = 2 };
        Kind kind = Kind::POINT;
        float color[3] = {1.0f, 0.86f, 0.66f};
        float intensity = 1.2f;
        float x = 0.5f;
        float y = 0.35f;
        float height = 0.22f;
        float radius = 0.75f;
        float azimuth = 135.0f;
        float elevation = 35.0f;
        float targetX = 0.5f;
        float targetY = 0.65f;
        float coneAngle = 28.0f;
        float coneSoftness = 0.35f;
    };

    // Maske: şekiller ve işlemlerden oluşan ağaç (normalize koordinat, sol üst orijin).
    // Arka uç görüntü boyutunda 0-1 kapsamaya rasterleştirir.
    struct MaskNode {
        enum class Kind { BOX, ELLIPSE, FREEFORM, UNION, SUBTRACT, INTERSECT, INVERT, FEATHER, IMAGE, PIXELS };
        Kind kind = Kind::BOX;
        std::vector<float> values;                  // şekil: köşeler / noktalar; FEATHER: [piksel]
        std::string file;                           // IMAGE: gri maske dosyası (UTF-8)
        int pixelWidth = 0;                         // PIXELS: görüntüden üretilen kapsama (0-1, üst satır önce)
        int pixelHeight = 0;
        std::vector<float> pixels;
        std::shared_ptr<const MaskNode> first;      // işlemlerin girdileri
        std::shared_ptr<const MaskNode> second;
    };
    using MaskRef = std::shared_ptr<const MaskNode>;

    // Fiziksel katman: kaynak (dosya veya tahmin edilen resim) + elle hatlar / alanlar.
    struct DepthSpec {
        struct Contour {
            float level = 0.5f;
            bool region = false;                     // true: alan (kapalı, doldurulur)
            std::vector<float> points;               // x1, y1, x2, y2, … (normalize)
        };
        std::string filePath;                        // .kdepth (UTF-8); boşsa tahmin
        ImageHandle estimatedFrom = NO_IMAGE;        // tahmin için resmin kopyası (yorumlayıcı tutar)
        std::vector<Contour> contours;
    };

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_SCRIPTVALUES_H
