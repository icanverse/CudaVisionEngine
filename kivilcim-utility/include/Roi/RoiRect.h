#ifndef KIVILCIM_UTILITY_ROI_ROIRECT_H
#define KIVILCIM_UTILITY_ROI_ROIRECT_H

#include <algorithm>

namespace Kutil {

    // Görüntü piksel koordinatlarında eksen hizalı dikdörtgen bölge.
    // (x, y) sol üst köşedir; genişlik ve yükseklik piksel sayısıdır.
    // Seçim araçlarının sınır kutusu ve "yalnızca bu bölgede işle" (ROI)
    // çağrıları için ortak tiptir.
    struct RoiRect {
        int x = 0;
        int y = 0;
        int width = 0;
        int height = 0;

        [[nodiscard]] bool empty() const noexcept {
            return width <= 0 || height <= 0;
        }

        [[nodiscard]] long long area() const noexcept {
            return empty() ? 0 : static_cast<long long>(width) * height;
        }

        [[nodiscard]] int right() const noexcept { return x + width; }
        [[nodiscard]] int bottom() const noexcept { return y + height; }

        [[nodiscard]] bool contains(int pointX, int pointY) const noexcept {
            return pointX >= x && pointX < right() && pointY >= y && pointY < bottom();
        }

        // İki bölgenin kesişimi; kesişmiyorsa boş dikdörtgen.
        [[nodiscard]] RoiRect intersect(const RoiRect& other) const noexcept {
            const int left = std::max(x, other.x);
            const int top = std::max(y, other.y);
            const int rightEdge = std::min(right(), other.right());
            const int bottomEdge = std::min(bottom(), other.bottom());
            if (rightEdge <= left || bottomEdge <= top) return {};
            return {left, top, rightEdge - left, bottomEdge - top};
        }

        // Görüntü sınırlarına kırpar.
        [[nodiscard]] RoiRect clampTo(int imageWidth, int imageHeight) const noexcept {
            return intersect({0, 0, imageWidth, imageHeight});
        }

        // Her yönde margin kadar büyütür (yumuşatma payı için); negatif değer küçültür.
        [[nodiscard]] RoiRect expanded(int margin) const noexcept {
            return {x - margin, y - margin, width + 2 * margin, height + 2 * margin};
        }
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_ROI_ROIRECT_H
