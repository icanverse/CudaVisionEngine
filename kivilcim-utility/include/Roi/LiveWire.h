#ifndef KIVILCIM_UTILITY_ROI_LIVEWIRE_H
#define KIVILCIM_UTILITY_ROI_LIVEWIRE_H

#include "Roi/RoiPolygon.h"

#include <vector>

namespace Kutil {

    // Manyetik kement için "canlı tel": maliyet haritası (güçlü kenar = düşük
    // maliyet; vision'daki edgeCostMap) üzerinde iki nokta arasındaki en ucuz
    // yolu Dijkstra (8 komşu) ile bulur. Arama iki noktayı kapsayan yerel bir
    // pencereyle sınırlıdır; böylece imleç her hareket ettiğinde hızlı kalır.
    // Koordinatlar maliyet haritası pikselindedir (sol üst köşe, y aşağı).
    class LiveWire {
    public:
        static constexpr int DEFAULT_MARGIN = 40;
        static constexpr int MAX_WINDOW_SIDE = 640;

        void setCostMap(std::vector<float> cost, int width, int height);
        void clear();

        [[nodiscard]] bool isReady() const noexcept { return width > 0 && height > 0; }
        [[nodiscard]] int getWidth() const noexcept { return width; }
        [[nodiscard]] int getHeight() const noexcept { return height; }

        // from → to yolu (iki uç dahil). Pencere çok büyükse düz çizgi döner.
        [[nodiscard]] std::vector<RoiPoint> shortestPath(const RoiPoint& from, const RoiPoint& to,
                                                         int margin = DEFAULT_MARGIN) const;

        // Douglas-Peucker sadeleştirme: tolerance pikselden yakın noktalar atılır.
        [[nodiscard]] static std::vector<RoiPoint> simplify(const std::vector<RoiPoint>& points, float tolerance);

    private:
        std::vector<float> cost;
        int width = 0;
        int height = 0;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_ROI_LIVEWIRE_H
