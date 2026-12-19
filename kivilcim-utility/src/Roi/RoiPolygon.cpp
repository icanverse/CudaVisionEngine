#include "Roi/RoiPolygon.h"

#include <cmath>
#include <utility>

namespace Kutil {

RoiPolygon::RoiPolygon(std::vector<RoiPoint> points)
    : points(std::move(points)) {
}

void RoiPolygon::addPoint(const RoiPoint& point) {
    points.push_back(point);
}

void RoiPolygon::clear() noexcept {
    points.clear();
}

RoiRect RoiPolygon::getBounds() const noexcept {
    if (points.empty()) return {};

    float minX = points.front().x;
    float minY = points.front().y;
    float maxX = minX;
    float maxY = minY;

    for (const RoiPoint& point : points) {
        minX = std::fmin(minX, point.x);
        minY = std::fmin(minY, point.y);
        maxX = std::fmax(maxX, point.x);
        maxY = std::fmax(maxY, point.y);
    }

    const int left = static_cast<int>(std::floor(minX));
    const int top = static_cast<int>(std::floor(minY));
    const int right = static_cast<int>(std::ceil(maxX));
    const int bottom = static_cast<int>(std::ceil(maxY));
    return {left, top, right - left, bottom - top};
}

bool RoiPolygon::contains(float pointX, float pointY) const noexcept {
    if (!isValid()) return false;

    bool inside = false;
    const std::size_t count = points.size();
    for (std::size_t i = 0, j = count - 1; i < count; j = i++) {
        const RoiPoint& a = points[i];
        const RoiPoint& b = points[j];

        const bool crosses = (a.y > pointY) != (b.y > pointY);
        if (crosses) {
            const float intersectX = (b.x - a.x) * (pointY - a.y) / (b.y - a.y) + a.x;
            if (pointX < intersectX) inside = !inside;
        }
    }
    return inside;
}

} // namespace Kutil
