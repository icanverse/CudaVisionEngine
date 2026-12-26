#ifndef KIVILCIM_UTILITY_TEXT_TEXTDETAIL_H
#define KIVILCIM_UTILITY_TEXT_TEXTDETAIL_H

#include "Text/TextRasterizer.h"
#include "Transform/LayerTransform.h"

#include <string>
#include <vector>

namespace Kutil {

    // Dönüşümle büyütülen metnin keskin kaynağı: metnin yalnızca kendi bölgesi, büyütmeye yetecek çözünürlükte çizilir.
    struct TextDetail {
        std::vector<unsigned char> rgba;    // satır 0 alt kenar, düz alfa
        int width = 0;
        int height = 0;
        LayerTransform placement;           // bölgenin katmandaki yeri: zincirin ilk adımı olarak eklenir

        // Büyütmeyi karşılayan ikinin kuvveti; 1: ayrı çizim gerekmez.
        static int factorFor(float magnification);

        // bounds: katman boyutunda (layerWidth × layerHeight) çizilmiş metnin saydam olmayan kutusu (normalize).
        // projectToBuffer: font pikselinden katman pikseline ölçek. Font yüklenemezse false.
        bool render(TextRasterizer& rasterizer, const std::string& text, float x, float y, float boxWidth,
                    const TextStyle& style, int layerWidth, int layerHeight, float projectToBuffer, int factor,
                    float left, float top, float right, float bottom);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TEXT_TEXTDETAIL_H
