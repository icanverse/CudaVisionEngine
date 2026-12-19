#include "Roi/LiveWire.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <utility>

namespace Kutil {

namespace {

constexpr float LENGTH_BIAS = 0.02f;     // kenarsız bölgede kıvrılmak yerine kısa yol
constexpr float DIAGONAL = 1.41421356f;

void simplifyRange(const std::vector<RoiPoint>& points, std::size_t first, std::size_t last, float tolerance,
                   std::vector<bool>& keep) {
    if (last <= first + 1) return;
    const RoiPoint& a = points[first];
    const RoiPoint& b = points[last];
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float length = std::hypot(dx, dy);

    float worst = -1.0f;
    std::size_t worstIndex = first;
    for (std::size_t i = first + 1; i < last; ++i) {
        const float distance = length > 0.0f
            ? std::fabs(dy * (points[i].x - a.x) - dx * (points[i].y - a.y)) / length
            : std::hypot(points[i].x - a.x, points[i].y - a.y);
        if (distance > worst) {
            worst = distance;
            worstIndex = i;
        }
    }
    if (worst > tolerance) {
        keep[worstIndex] = true;
        simplifyRange(points, first, worstIndex, tolerance, keep);
        simplifyRange(points, worstIndex, last, tolerance, keep);
    }
}

} // namespace

void LiveWire::setCostMap(std::vector<float> newCost, int newWidth, int newHeight) {
    if (newWidth <= 0 || newHeight <= 0 ||
        newCost.size() != static_cast<std::size_t>(newWidth) * static_cast<std::size_t>(newHeight)) {
        clear();
        return;
    }
    cost = std::move(newCost);
    width = newWidth;
    height = newHeight;
}

void LiveWire::clear() {
    cost.clear();
    width = 0;
    height = 0;
}

std::vector<RoiPoint> LiveWire::shortestPath(const RoiPoint& from, const RoiPoint& to, int margin) const {
    if (!isReady()) return {from, to};

    const auto clampX = [this](float v) { return std::clamp(static_cast<int>(v), 0, width - 1); };
    const auto clampY = [this](float v) { return std::clamp(static_cast<int>(v), 0, height - 1); };
    const int startX = clampX(from.x), startY = clampY(from.y);
    const int goalX = clampX(to.x), goalY = clampY(to.y);
    if (startX == goalX && startY == goalY) return {from, to};

    // Yerel arama penceresi
    const int left = std::max(0, std::min(startX, goalX) - margin);
    const int top = std::max(0, std::min(startY, goalY) - margin);
    const int right = std::min(width - 1, std::max(startX, goalX) + margin);
    const int bottom = std::min(height - 1, std::max(startY, goalY) + margin);
    const int windowWidth = right - left + 1;
    const int windowHeight = bottom - top + 1;
    if (windowWidth > MAX_WINDOW_SIDE || windowHeight > MAX_WINDOW_SIDE) return {from, to};

    const int count = windowWidth * windowHeight;
    std::vector<float> distance(static_cast<std::size_t>(count), std::numeric_limits<float>::infinity());
    std::vector<int> previous(static_cast<std::size_t>(count), -1);

    const auto local = [&](int x, int y) { return (y - top) * windowWidth + (x - left); };
    const int start = local(startX, startY);
    const int goal = local(goalX, goalY);

    using Entry = std::pair<float, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    distance[start] = 0.0f;
    queue.push({0.0f, start});

    static constexpr int OFFSETS[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

    while (!queue.empty()) {
        const auto [d, node] = queue.top();
        queue.pop();
        if (d > distance[node]) continue;
        if (node == goal) break;

        const int x = left + node % windowWidth;
        const int y = top + node / windowWidth;
        const float here = cost[static_cast<std::size_t>(y) * width + x];

        for (int k = 0; k < 8; ++k) {
            const int nx = x + OFFSETS[k][0];
            const int ny = y + OFFSETS[k][1];
            if (nx < left || nx > right || ny < top || ny > bottom) continue;

            const float there = cost[static_cast<std::size_t>(ny) * width + nx];
            const float step = (k < 4 ? 1.0f : DIAGONAL) * ((here + there) * 0.5f + LENGTH_BIAS);
            const int neighbor = local(nx, ny);
            if (d + step < distance[neighbor]) {
                distance[neighbor] = d + step;
                previous[neighbor] = node;
                queue.push({d + step, neighbor});
            }
        }
    }

    if (previous[goal] < 0) return {from, to};

    std::vector<RoiPoint> path;
    for (int node = goal; node >= 0; node = previous[node]) {
        path.push_back({left + node % windowWidth + 0.5f, top + node / windowWidth + 0.5f});
        if (node == start) break;
    }
    std::reverse(path.begin(), path.end());
    path.front() = from;
    path.back() = to;
    return path;
}

std::vector<RoiPoint> LiveWire::simplify(const std::vector<RoiPoint>& points, float tolerance) {
    if (points.size() < 3) return points;
    std::vector<bool> keep(points.size(), false);
    keep.front() = true;
    keep.back() = true;
    simplifyRange(points, 0, points.size() - 1, tolerance, keep);

    std::vector<RoiPoint> result;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (keep[i]) result.push_back(points[i]);
    }
    return result;
}

} // namespace Kutil
