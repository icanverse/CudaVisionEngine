#ifndef KIVILCIM_UTILITY_SHAPE_SHAPERASTERIZER_H
#define KIVILCIM_UTILITY_SHAPE_SHAPERASTERIZER_H

#include "Shape/ShapeStyle.h"
#include "Transform/LayerDetail.h"

#include <vector>

namespace Kutil {

    // Şekli kenarı yumuşatılmış RGBA8'e çizer (CPU, satırlar iş parçacıklarına bölünür). Satır 0 alt kenar, düz alfa.
    // Dolgu ve dikdörtgen çerçevesi tam alan kapsamasıyla, öteki çizgiler çizgiye uzaklıkla (uçlar yuvarlak) hesaplanır.
    class ShapeRasterizer {
    public:
        // projectToBuffer: proje pikselinden hedef pikseline ölçek. Çizilecek bir şey yoksa hedef saydamdır, false döner.
        static bool render(const ShapeContent& content, int width, int height, float projectToBuffer,
                           std::vector<unsigned char>& rgba);

        // Şeklin çizgisi (çerçevenin ortası) hedef pikselinde, eğriler parçalanmış; y aşağı.
        static std::vector<RoiPoint> outline(const ShapeContent& content, float width, float height, float projectToBuffer,
                                             bool& closed);

        // Kalınlık dahil normalize sınır kutusu. Nokta yoksa false.
        static bool bounds(const ShapeContent& content, float projectWidth, float projectHeight,
                           float& left, float& top, float& right, float& bottom);

        // Nokta (normalize) şeklin üstünde mi? tolerance: proje pikseli.
        static bool hit(const ShapeContent& content, float projectWidth, float projectHeight, const RoiPoint& point, float tolerance);
    };

    // Dönüşümle büyütülen şeklin keskin kaynağı (bkz. LayerDetail).
    struct ShapeDetail : LayerDetail {
        bool render(const ShapeContent& content, int layerWidth, int layerHeight, float projectToBuffer, int factor,
                    float left, float top, float right, float bottom);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_SHAPE_SHAPERASTERIZER_H
