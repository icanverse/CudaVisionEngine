#ifndef KIVILCIM_UTILITY_SHAPE_GRADIENTRASTERIZER_H
#define KIVILCIM_UTILITY_SHAPE_GRADIENTRASTERIZER_H

#include "Roi/RoiPolygon.h"
#include "Shape/GradientStyle.h"

#include <vector>

namespace Kutil {

    // Renk geçişini tüm alana çizer (CPU, satırlar iş parçacıklarına bölünür). start ve end normalize (y aşağı),
    // satır 0 alt kenar. 8 bite inerken düzenli gürültü eklenir: geniş geçişte bant görünmez.
    class GradientRasterizer {
    public:
        static void render(const GradientStyle& style, const RoiPoint& start, const RoiPoint& end, int width, int height,
                           std::vector<unsigned char>& rgba);

        // Maske: başlangıçta 255, bitişte 0 (reversed: tersi).
        static void mask(GradientKind kind, const RoiPoint& start, const RoiPoint& end, bool reversed, int width, int height,
                         std::vector<unsigned char>& values);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_SHAPE_GRADIENTRASTERIZER_H
