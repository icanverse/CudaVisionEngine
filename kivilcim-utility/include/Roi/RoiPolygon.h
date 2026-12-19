#ifndef KIVILCIM_UTILITY_ROI_ROIPOLYGON_H
#define KIVILCIM_UTILITY_ROI_ROIPOLYGON_H

#include "Roi/RoiRect.h"

#include <vector>

namespace Kutil {

    // Görüntü piksel koordinatlarında nokta (alt piksel hassasiyetli).
    struct RoiPoint {
        float x = 0.0f;
        float y = 0.0f;

        bool operator==(const RoiPoint&) const = default;
    };

    // Kapalı çokgen bölge: serbest seçim (kement) ve çokgen kement araçlarının
    // ortak tipi. Son nokta ilk noktaya otomatik bağlanır.
    class RoiPolygon {
    public:
        RoiPolygon() = default;
        explicit RoiPolygon(std::vector<RoiPoint> points);

        void addPoint(const RoiPoint& point);
        void clear() noexcept;

        [[nodiscard]] const std::vector<RoiPoint>& getPoints() const noexcept { return points; }
        [[nodiscard]] bool isValid() const noexcept { return points.size() >= 3; }

        // Çokgeni tamamen kapsayan en küçük piksel dikdörtgeni.
        [[nodiscard]] RoiRect getBounds() const noexcept;

        // Nokta çokgenin içinde mi (çift-tek kuralı)?
        [[nodiscard]] bool contains(float pointX, float pointY) const noexcept;

    private:
        std::vector<RoiPoint> points;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_ROI_ROIPOLYGON_H
