#ifndef KIVILCIM_UTILITY_SHAPE_SHAPESTYLE_H
#define KIVILCIM_UTILITY_SHAPE_SHAPESTYLE_H

#include "Roi/RoiPolygon.h"
#include "Shape/GradientStyle.h"

#include <vector>

namespace Kutil {

    // Değerler proje dosyasına yazılır; sırası değişmez.
    enum class ShapeType { CIRCLE = 0, LINE = 1, SQUARE = 2, VECTOR = 3, GRADIENT = 4 };
    enum class ShapeDrawMode { STROKE = 0, FILL = 1 };

    // Uzunluklar proje pikseli cinsindendir.
    struct ShapeStyle {
        ShapeDrawMode drawMode = ShapeDrawMode::STROKE;
        float thickness = 4.0f;
        float cornerRadius = 0.0f;      // yalnızca dikdörtgen
        bool smooth = false;            // yalnızca vektör yolu: noktalardan geçen yumuşak eğri
        float color[4] = {1.0f, 1.0f, 1.0f, 1.0f};

        bool operator==(const ShapeStyle&) const = default;
    };

    // Düzenlenebilir şekil. Noktalar katmanda normalizedir (y aşağı):
    // daire ve dikdörtgende karşılıklı iki köşe, çizgide iki uç, vektör yolunda sırayla tüm noktalar,
    // degradede geçişin başı ve sonu (degrade tüm katmanı kaplar; rengi style değil gradient belirler).
    struct ShapeContent {
        ShapeType type = ShapeType::SQUARE;
        std::vector<RoiPoint> points;
        bool closed = false;            // vektör yolu başlangıcına bağlanır
        ShapeStyle style;
        GradientStyle gradient;         // yalnızca degrade

        bool operator==(const ShapeContent&) const = default;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_SHAPE_SHAPESTYLE_H
