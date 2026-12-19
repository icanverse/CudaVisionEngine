#ifndef KIVILCIM_UTILITY_MASK_SELECTIONSHAPE_H
#define KIVILCIM_UTILITY_MASK_SELECTIONSHAPE_H

#include "Roi/RoiPolygon.h"
#include "Roi/RoiRect.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace Kutil {

    // Bir şeklin mevcut seçimle nasıl birleşeceği.
    enum class SelectionOperation {
        REPLACE,      // yeni seçim
        ADD,          // birleşim
        SUBTRACT,     // fark
        INTERSECT     // kesişim
    };

    // Seçimi oluşturan tek bir kapalı şekil. Noktalar NORMALİZE görüntü
    // koordinatındadır (0-1, sol üst köşe, y aşağı); böylece seçim proxy
    // çözünürlüğünden bağımsız saklanır. Dikdörtgen seçim dört noktalı çokgendir.
    struct SelectionShape {
        std::vector<RoiPoint> points;
        SelectionOperation operation = SelectionOperation::REPLACE;

        [[nodiscard]] bool isValid() const noexcept { return points.size() >= 3; }
        bool operator==(const SelectionShape&) const = default;
    };

    // Normalize köşelerden dikdörtgen şekil.
    inline SelectionShape makeRectangleShape(float left, float top, float right, float bottom,
                                             SelectionOperation operation) {
        if (left > right) std::swap(left, right);
        if (top > bottom) std::swap(top, bottom);
        return {{{left, top}, {right, top}, {right, bottom}, {left, bottom}}, operation};
    }

    // Tüm görüntüyü kapsayan seçim.
    inline SelectionShape makeFullShape() {
        return makeRectangleShape(0.0f, 0.0f, 1.0f, 1.0f, SelectionOperation::REPLACE);
    }

    // Şekil listesi ve yumuşatmanın özeti; değişince maske yeniden üretilir.
    inline std::uint64_t selectionSignature(const std::vector<SelectionShape>& shapes, float feather = 0.0f) {
        std::uint64_t hash = 1469598103934665603ULL;
        const auto mix = [&hash](std::uint32_t value) {
            hash ^= value;
            hash *= 1099511628211ULL;
        };
        const auto mixFloat = [&mix](float value) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            mix(bits);
        };

        mix(static_cast<std::uint32_t>(shapes.size()));
        for (const SelectionShape& shape : shapes) {
            mix(static_cast<std::uint32_t>(shape.operation));
            mix(static_cast<std::uint32_t>(shape.points.size()));
            for (const RoiPoint& point : shape.points) {
                mixFloat(point.x);
                mixFloat(point.y);
            }
        }
        mixFloat(feather);
        return hash;
    }

    // Seçimin (yaklaşık) sınırı, normalize koordinatta: birleşim şekilleri büyütür,
    // kesişim daraltır, fark sınırı değiştirmez (güvenli taraf).
    inline bool selectionBounds(const std::vector<SelectionShape>& shapes,
                                float& left, float& top, float& right, float& bottom) {
        bool any = false;
        for (const SelectionShape& shape : shapes) {
            if (!shape.isValid()) continue;

            float shapeLeft = shape.points.front().x;
            float shapeTop = shape.points.front().y;
            float shapeRight = shapeLeft;
            float shapeBottom = shapeTop;
            for (const RoiPoint& point : shape.points) {
                shapeLeft = std::min(shapeLeft, point.x);
                shapeTop = std::min(shapeTop, point.y);
                shapeRight = std::max(shapeRight, point.x);
                shapeBottom = std::max(shapeBottom, point.y);
            }

            switch (shape.operation) {
                case SelectionOperation::REPLACE:
                    left = shapeLeft; top = shapeTop; right = shapeRight; bottom = shapeBottom;
                    any = true;
                    break;
                case SelectionOperation::ADD:
                    if (!any) {
                        left = shapeLeft; top = shapeTop; right = shapeRight; bottom = shapeBottom;
                    } else {
                        left = std::min(left, shapeLeft); top = std::min(top, shapeTop);
                        right = std::max(right, shapeRight); bottom = std::max(bottom, shapeBottom);
                    }
                    any = true;
                    break;
                case SelectionOperation::INTERSECT:
                    if (any) {
                        left = std::max(left, shapeLeft); top = std::max(top, shapeTop);
                        right = std::min(right, shapeRight); bottom = std::min(bottom, shapeBottom);
                        if (right <= left || bottom <= top) any = false;
                    }
                    break;
                case SelectionOperation::SUBTRACT:
                    break;
            }
        }
        if (any) {
            left = std::clamp(left, 0.0f, 1.0f);
            top = std::clamp(top, 0.0f, 1.0f);
            right = std::clamp(right, 0.0f, 1.0f);
            bottom = std::clamp(bottom, 0.0f, 1.0f);
            any = right > left && bottom > top;
        }
        return any;
    }

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MASK_SELECTIONSHAPE_H
