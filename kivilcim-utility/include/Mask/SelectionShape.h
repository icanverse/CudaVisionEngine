#ifndef KIVILCIM_UTILITY_MASK_SELECTIONSHAPE_H
#define KIVILCIM_UTILITY_MASK_SELECTIONSHAPE_H

#include "Roi/RoiPolygon.h"
#include "Roi/RoiRect.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace Kutil {

    // Bir şeklin mevcut seçimle nasıl birleşeceği.
    enum class SelectionOperation {
        REPLACE,      // yeni seçim
        ADD,          // birleşim
        SUBTRACT,     // fark
        INTERSECT     // kesişim
    };

    // Piksel tabanlı seçim parçası (sihirli değnek, renk aralığı): 8 bit kapsama, satır 0 üst kenar, yalnızca dolu bölge.
    struct SelectionRaster {
        int width = 0;
        int height = 0;
        std::vector<unsigned char> coverage;
        std::uint64_t hash = 0;             // içeriğin özeti (seçim imzasında)
        float left = 0.0f, top = 0.0f, right = 1.0f, bottom = 1.0f;   // bölgenin görüntüdeki yeri (normalize)

        // Görüntü boyutundaki kapsamadan; hiç dolu piksel yoksa nullptr.
        static std::shared_ptr<const SelectionRaster> fromImage(const std::vector<unsigned char>& image, int imageWidth, int imageHeight) {
            int x0 = imageWidth, y0 = imageHeight, x1 = -1, y1 = -1;
            for (int y = 0; y < imageHeight; ++y) {
                const unsigned char* row = image.data() + static_cast<std::size_t>(y) * imageWidth;
                int first = 0, last = imageWidth - 1;
                while (first < imageWidth && row[first] == 0) ++first;
                if (first == imageWidth) continue;
                while (row[last] == 0) --last;
                x0 = std::min(x0, first);
                x1 = std::max(x1, last);
                y0 = std::min(y0, y);
                y1 = y;
            }
            if (x1 < x0) return nullptr;
            auto raster = std::make_shared<SelectionRaster>();
            raster->width = x1 - x0 + 1;
            raster->height = y1 - y0 + 1;
            raster->coverage.resize(static_cast<std::size_t>(raster->width) * raster->height);
            std::uint64_t hash = 1469598103934665603ULL;
            for (int y = 0; y < raster->height; ++y) {
                unsigned char* target = raster->coverage.data() + static_cast<std::size_t>(y) * raster->width;
                std::memcpy(target, image.data() + static_cast<std::size_t>(y0 + y) * imageWidth + x0, raster->width);
                int i = 0;
                for (; i + 8 <= raster->width; i += 8) {
                    std::uint64_t part = 0;
                    std::memcpy(&part, target + i, 8);
                    hash = (hash ^ part) * 1099511628211ULL;
                    hash ^= hash >> 29;
                }
                for (; i < raster->width; ++i) hash = (hash ^ target[i]) * 1099511628211ULL;
            }
            raster->hash = hash;
            raster->left = static_cast<float>(x0) / imageWidth;
            raster->top = static_cast<float>(y0) / imageHeight;
            raster->right = static_cast<float>(x1 + 1) / imageWidth;
            raster->bottom = static_cast<float>(y1 + 1) / imageHeight;
            return raster;
        }
    };

    // Seçimi oluşturan tek bir kapalı şekil. Noktalar NORMALİZE görüntü
    // koordinatındadır (0-1, sol üst köşe, y aşağı); böylece seçim proxy
    // çözünürlüğünden bağımsız saklanır. Dikdörtgen seçim dört noktalı çokgendir.
    struct SelectionShape {
        std::vector<RoiPoint> points;
        SelectionOperation operation = SelectionOperation::REPLACE;

        // Doluysa şekil pikseldir; points onun dört köşesidir (sol üst, sağ üst, sağ alt, sol alt) ve onu taşır.
        // Ayar maskesi olunca piksel maskesine çevrilir (Kui::MaskOperations), projeye bu halde yazılmaz.
        std::shared_ptr<const SelectionRaster> raster;

        [[nodiscard]] bool isValid() const noexcept { return points.size() >= 3; }
        bool operator==(const SelectionShape&) const = default;
    };

    // Normalize köşelerden dikdörtgen şekil.
    inline SelectionShape makeRectangleShape(float left, float top, float right, float bottom,
                                             SelectionOperation operation) {
        if (left > right) std::swap(left, right);
        if (top > bottom) std::swap(top, bottom);
        return {{{left, top}, {right, top}, {right, bottom}, {left, bottom}}, operation, nullptr};
    }

    inline SelectionShape makeRasterShape(std::shared_ptr<const SelectionRaster> raster, SelectionOperation operation) {
        if (raster == nullptr) return {};
        SelectionShape shape = makeRectangleShape(raster->left, raster->top, raster->right, raster->bottom, operation);
        shape.raster = std::move(raster);
        return shape;
    }

    inline bool hasRasterShape(const std::vector<SelectionShape>& shapes) {
        return std::any_of(shapes.begin(), shapes.end(), [](const SelectionShape& shape) { return shape.raster != nullptr; });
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
            if (shape.raster != nullptr) {
                mix(static_cast<std::uint32_t>(shape.raster->hash));
                mix(static_cast<std::uint32_t>(shape.raster->hash >> 32));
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
