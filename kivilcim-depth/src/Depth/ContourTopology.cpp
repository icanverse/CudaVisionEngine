#include "Depth/ContourTopology.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Kdepth {

namespace {

using Point = Kutil::RoiPoint;

int segmentCount(const IsoContour& contour) {
    const int count = static_cast<int>(contour.points.size());
    return contour.closed ? count : count - 1;
}

float distanceToSegment(const Point& p, const Point& a, const Point& b) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float lengthSquared = dx * dx + dy * dy;
    float t = lengthSquared > 1e-9f ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / lengthSquared : 0.0f;
    t = std::clamp(t, 0.0f, 1.0f);
    return std::hypot(p.x - (a.x + dx * t), p.y - (a.y + dy * t));
}

float distanceToContour(const Point& p, const IsoContour& contour) {
    const int count = static_cast<int>(contour.points.size());
    if (count == 0) return std::numeric_limits<float>::max();
    if (count == 1) return std::hypot(p.x - contour.points[0].x, p.y - contour.points[0].y);

    float best = std::numeric_limits<float>::max();
    for (int s = 0; s < segmentCount(contour); ++s) {
        best = std::min(best, distanceToSegment(p, contour.points[s], contour.points[(s + 1) % count]));
    }
    return best;
}

float cross(const Point& origin, const Point& a, const Point& b) {
    return (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x);
}

bool segmentsIntersect(const Point& a, const Point& b, const Point& c, const Point& d) {
    const float d1 = cross(c, d, a);
    const float d2 = cross(c, d, b);
    const float d3 = cross(a, b, c);
    const float d4 = cross(a, b, d);
    return ((d1 > 0.0f) != (d2 > 0.0f)) && ((d3 > 0.0f) != (d4 > 0.0f));
}

bool tooClose(const IsoContour& first, const IsoContour& second, float margin) {
    for (const Point& p : first.points) {
        if (distanceToContour(p, second) < margin) return true;
    }
    for (const Point& p : second.points) {
        if (distanceToContour(p, first) < margin) return true;
    }
    return false;
}

} // namespace

std::vector<int> ContourTopology::findConflicts(const std::vector<IsoContour>& contours, int index, float margin) {
    std::vector<int> conflicts;
    if (index < 0 || index >= static_cast<int>(contours.size())) return conflicts;

    const IsoContour& edited = contours[index];
    for (int k = 0; k < static_cast<int>(contours.size()); ++k) {
        if (k == index) continue;
        const IsoContour& other = contours[k];
        if (other.points.size() < 2 || std::fabs(other.level - edited.level) < 1e-4f) continue;

        if (intersects(edited, other) || tooClose(edited, other, margin)) {
            conflicts.push_back(k);
        }
    }
    return conflicts;
}

bool ContourTopology::intersects(const IsoContour& first, const IsoContour& second) {
    const int countA = static_cast<int>(first.points.size());
    const int countB = static_cast<int>(second.points.size());
    if (countA < 2 || countB < 2) return false;

    for (int i = 0; i < segmentCount(first); ++i) {
        const Point& a = first.points[i];
        const Point& b = first.points[(i + 1) % countA];
        for (int j = 0; j < segmentCount(second); ++j) {
            if (segmentsIntersect(a, b, second.points[j], second.points[(j + 1) % countB])) return true;
        }
    }
    return false;
}

float ContourTopology::averageDistance(const IsoContour& from, const IsoContour& to) {
    if (from.points.empty() || to.points.empty()) return std::numeric_limits<float>::max();
    float sum = 0.0f;
    for (const Point& p : from.points) sum += distanceToContour(p, to);
    return sum / static_cast<float>(from.points.size());
}

} // namespace Kdepth
