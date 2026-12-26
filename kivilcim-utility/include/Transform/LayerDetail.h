#ifndef KIVILCIM_UTILITY_TRANSFORM_LAYERDETAIL_H
#define KIVILCIM_UTILITY_TRANSFORM_LAYERDETAIL_H

#include "Transform/LayerTransform.h"

#include <vector>

namespace Kutil {

    // Dönüşümle büyütülen metin ve şeklin keskin kaynağı: içeriğin yalnızca kendi bölgesi, büyütmeye yetecek
    // çözünürlükte yeniden çizilir.
    struct LayerDetail {
        std::vector<unsigned char> rgba;    // satır 0 alt kenar, düz alfa
        int width = 0;
        int height = 0;
        LayerTransform placement;           // bölgenin katmandaki yeri: zincirin ilk adımı olarak eklenir

        // Büyütmeyi karşılayan ikinin kuvveti; 1: ayrı çizim gerekmez.
        static int factorFor(float magnification);

    protected:
        // Bölgeyi ve boyutunu hesaplar; çok büyükse factor küçülür. bounds: içeriğin katman boyutundaki (normalize)
        // kutusu. Ayrı çizim gerekmiyorsa false.
        bool place(int layerWidth, int layerHeight, int& factor, float left, float top, float right, float bottom);
        // Katman uzayındaki normalize noktanın bölgedeki karşılığı.
        [[nodiscard]] float localX(float x) const { return (x - placement.posX) / placement.scaleX; }
        [[nodiscard]] float localY(float y) const { return (y - placement.posY) / placement.scaleY; }
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TRANSFORM_LAYERDETAIL_H
