#include "Depth/ContourExtractor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace Kdepth {

namespace {

struct Segment {
    std::int64_t edgeA;
    std::int64_t edgeB;
    Kutil::RoiPoint pointA;
    Kutil::RoiPoint pointB;
};

float pointLineDistance(const Kutil::RoiPoint& p, const Kutil::RoiPoint& a, const Kutil::RoiPoint& b) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float lengthSquared = dx * dx + dy * dy;
    if (lengthSquared < 1e-12f) {
        return std::hypot(p.x - a.x, p.y - a.y);
    }
    float t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / lengthSquared;
    t = std::clamp(t, 0.0f, 1.0f);
    return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

void douglasPeucker(const std::vector<Kutil::RoiPoint>& points, std::size_t first, std::size_t last,
                    float tolerance, std::vector<bool>& keep) {
    if (last <= first + 1) return;

    float maxDistance = 0.0f;
    std::size_t index = first;
    for (std::size_t i = first + 1; i < last; ++i) {
        const float distance = pointLineDistance(points[i], points[first], points[last]);
        if (distance > maxDistance) {
            maxDistance = distance;
            index = i;
        }
    }

    if (maxDistance > tolerance) {
        keep[index] = true;
        douglasPeucker(points, first, index, tolerance, keep);
        douglasPeucker(points, index, last, tolerance, keep);
    }
}

std::vector<Kutil::RoiPoint> simplify(const std::vector<Kutil::RoiPoint>& points, float tolerance) {
    if (points.size() < 3) return points;

    std::vector<bool> keep(points.size(), false);
    keep.front() = true;
    keep.back() = true;
    douglasPeucker(points, 0, points.size() - 1, tolerance, keep);

    std::vector<Kutil::RoiPoint> result;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (keep[i]) result.push_back(points[i]);
    }
    return result;
}

float polylineLength(const std::vector<Kutil::RoiPoint>& points, bool closed) {
    float length = 0.0f;
    for (std::size_t i = 1; i < points.size(); ++i) {
        length += std::hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
    }
    if (closed && points.size() > 2) {
        length += std::hypot(points.front().x - points.back().x, points.front().y - points.back().y);
    }
    return length;
}

// Marching squares segment tablosu. Köşeler: v0 (i,j), v1 (i+1,j), v2 (i+1,j+1), v3 (i,j+1).
// Kenarlar: 0 = v0-v1, 1 = v1-v2, 2 = v2-v3, 3 = v3-v0. -1 segment yok demektir.
// 5 ve 10 belirsiz durumlardır; hücre merkezine göre ayrıca çözülür.
constexpr std::array<std::array<int, 4>, 16> SEGMENT_TABLE = {{
    {{-1, -1, -1, -1}},
    {{ 3,  0, -1, -1}},
    {{ 0,  1, -1, -1}},
    {{ 3,  1, -1, -1}},
    {{ 1,  2, -1, -1}},
    {{ 3,  0,  1,  2}},   // belirsiz (merkez dışarıda varsayımı)
    {{ 0,  2, -1, -1}},
    {{ 3,  2, -1, -1}},
    {{ 2,  3, -1, -1}},
    {{ 0,  2, -1, -1}},
    {{ 0,  1,  2,  3}},   // belirsiz (merkez dışarıda varsayımı)
    {{ 1,  2, -1, -1}},
    {{ 1,  3, -1, -1}},
    {{ 0,  1, -1, -1}},
    {{ 3,  0, -1, -1}},
    {{-1, -1, -1, -1}}
}};

} // namespace

std::vector<IsoContour> ContourExtractor::extract(const std::vector<float>& depth, int width, int height,
                                                  const ContourExtractionSettings& settings) {
    std::vector<IsoContour> contours;
    if (settings.levelCount < 2) return contours;

    for (int levelIndex = 1; levelIndex < settings.levelCount; ++levelIndex) {
        const float level = static_cast<float>(levelIndex) / static_cast<float>(settings.levelCount);
        std::vector<IsoContour> levelContours = extractLevel(depth, width, height, level, settings);
        for (IsoContour& contour : levelContours) contours.push_back(std::move(contour));
    }
    return contours;
}

std::vector<IsoContour> ContourExtractor::extractLevel(const std::vector<float>& depth, int width, int height,
                                                       float level, const ContourExtractionSettings& settings) {
    std::vector<IsoContour> contours;
    if (width < 2 || height < 2 || depth.size() < static_cast<std::size_t>(width) * height) {
        return contours;
    }

    const int step = std::max(1, settings.gridStep);
    const int gridWidth = (width - 1) / step + 1;
    const int gridHeight = (height - 1) / step + 1;

    auto sample = [&](int gx, int gy) {
        return depth[static_cast<std::size_t>(gy * step) * width + static_cast<std::size_t>(gx * step)];
    };

    // Kenar kimliği: yatay kenar (i,j) -> 2*(j*gw+i), dikey kenar (i,j) -> 2*(j*gw+i)+1
    auto horizontalEdge = [&](int i, int j) { return static_cast<std::int64_t>(j * gridWidth + i) * 2; };
    auto verticalEdge = [&](int i, int j) { return static_cast<std::int64_t>(j * gridWidth + i) * 2 + 1; };

    {
        auto interpolate = [&](float a, float b) {
            const float denominator = b - a;
            return std::fabs(denominator) < 1e-12f ? 0.5f : std::clamp((level - a) / denominator, 0.0f, 1.0f);
        };

        std::vector<Segment> segments;

        for (int j = 0; j < gridHeight - 1; ++j) {
            for (int i = 0; i < gridWidth - 1; ++i) {
                const float v0 = sample(i, j);
                const float v1 = sample(i + 1, j);
                const float v2 = sample(i + 1, j + 1);
                const float v3 = sample(i, j + 1);

                int caseIndex = (v0 >= level ? 1 : 0) | (v1 >= level ? 2 : 0) |
                                (v2 >= level ? 4 : 0) | (v3 >= level ? 8 : 0);
                if (caseIndex == 0 || caseIndex == 15) continue;

                std::array<int, 4> edges = SEGMENT_TABLE[caseIndex];
                const float center = 0.25f * (v0 + v1 + v2 + v3);
                if (caseIndex == 5 && center >= level) edges = {{0, 1, 2, 3}};
                if (caseIndex == 10 && center >= level) edges = {{3, 0, 1, 2}};

                auto edgePoint = [&](int edge, std::int64_t& outKey) -> Kutil::RoiPoint {
                    const float x0 = static_cast<float>(i * step);
                    const float y0 = static_cast<float>(j * step);
                    const float s = static_cast<float>(step);
                    switch (edge) {
                        case 0: outKey = horizontalEdge(i, j);     return {x0 + interpolate(v0, v1) * s, y0};
                        case 1: outKey = verticalEdge(i + 1, j);   return {x0 + s, y0 + interpolate(v1, v2) * s};
                        case 2: outKey = horizontalEdge(i, j + 1); return {x0 + interpolate(v3, v2) * s, y0 + s};
                        default: outKey = verticalEdge(i, j);      return {x0, y0 + interpolate(v0, v3) * s};
                    }
                };

                for (int k = 0; k < 4; k += 2) {
                    if (edges[k] < 0) break;
                    Segment segment{};
                    segment.pointA = edgePoint(edges[k], segment.edgeA);
                    segment.pointB = edgePoint(edges[k + 1], segment.edgeB);
                    segments.push_back(segment);
                }
            }
        }

        // Her kenar en fazla iki segmente aittir; kenar üzerinden zincirlenir.
        std::unordered_map<std::int64_t, std::array<int, 2>> edgeToSegments;
        edgeToSegments.reserve(segments.size() * 2);
        for (int s = 0; s < static_cast<int>(segments.size()); ++s) {
            for (std::int64_t key : {segments[s].edgeA, segments[s].edgeB}) {
                auto [it, inserted] = edgeToSegments.try_emplace(key, std::array<int, 2>{{-1, -1}});
                if (it->second[0] < 0) it->second[0] = s; else it->second[1] = s;
            }
        }

        std::vector<bool> used(segments.size(), false);

        auto nextSegment = [&](std::int64_t edgeKey, int fromSegment) {
            const auto it = edgeToSegments.find(edgeKey);
            if (it == edgeToSegments.end()) return -1;
            const int candidate = it->second[0] == fromSegment ? it->second[1] : it->second[0];
            return (candidate >= 0 && !used[candidate]) ? candidate : -1;
        };

        for (int start = 0; start < static_cast<int>(segments.size()); ++start) {
            if (used[start]) continue;
            used[start] = true;

            std::vector<Kutil::RoiPoint> forward{segments[start].pointA, segments[start].pointB};
            std::vector<Kutil::RoiPoint> backward;

            // B ucundan ileri
            std::int64_t edge = segments[start].edgeB;
            int current = start;
            bool closed = false;
            while (true) {
                const int next = nextSegment(edge, current);
                if (next < 0) {
                    const auto it = edgeToSegments.find(edge);
                    if (it != edgeToSegments.end()) {
                        const int other = it->second[0] == current ? it->second[1] : it->second[0];
                        if (other == start) closed = true;
                    }
                    break;
                }
                used[next] = true;
                const bool entersAtA = segments[next].edgeA == edge;
                forward.push_back(entersAtA ? segments[next].pointB : segments[next].pointA);
                edge = entersAtA ? segments[next].edgeB : segments[next].edgeA;
                current = next;
            }

            // Kapanmadıysa A ucundan geri
            if (!closed) {
                edge = segments[start].edgeA;
                current = start;
                while (true) {
                    const int next = nextSegment(edge, current);
                    if (next < 0) break;
                    used[next] = true;
                    const bool entersAtA = segments[next].edgeA == edge;
                    backward.push_back(entersAtA ? segments[next].pointB : segments[next].pointA);
                    edge = entersAtA ? segments[next].edgeB : segments[next].edgeA;
                    current = next;
                }
            }

            std::vector<Kutil::RoiPoint> polyline(backward.rbegin(), backward.rend());
            polyline.insert(polyline.end(), forward.begin(), forward.end());
            if (closed && polyline.size() > 1) polyline.pop_back();   // son nokta ilkiyle aynı

            if (polylineLength(polyline, closed) < settings.minimumLength) continue;

            IsoContour contour;
            contour.level = level;
            contour.closed = closed;
            contour.points = simplify(polyline, settings.simplifyTolerance);
            if (contour.points.size() >= 2) {
                contours.push_back(std::move(contour));
            }
        }
    }

    return contours;
}

} // namespace Kdepth
