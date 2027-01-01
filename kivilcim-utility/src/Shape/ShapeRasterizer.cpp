#include "Shape/ShapeRasterizer.h"

#include "Shape/GradientRasterizer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>

namespace Kutil {

namespace {

constexpr float PI = 3.14159265f;
constexpr float FLATTEN_TOLERANCE = 0.02f;       // piksel: eğri ile parçaları arasındaki en büyük fark
constexpr int ROW_CHUNK = 16;
constexpr double PARALLEL_FROM = 256.0 * 256.0;  // bundan küçük alan tek iş parçacığında çizilir

using Points = std::vector<RoiPoint>;

// ------------------------------------------------------------------ parçalama
int arcSteps(float radius, float angle) {
    if (radius <= 0.5f) return 2;
    const float step = 2.0f * std::acos(std::max(0.0f, 1.0f - FLATTEN_TOLERANCE / radius));
    return std::clamp(static_cast<int>(std::ceil(angle / std::max(step, 1e-3f))), 2, 2048);
}

Points ellipse(float centerX, float centerY, float radiusX, float radiusY) {
    const int steps = std::max(16, arcSteps(std::max(radiusX, radiusY), 2.0f * PI));
    Points points(steps);
    for (int i = 0; i < steps; ++i) {
        const float angle = 2.0f * PI * i / steps;
        points[i] = {centerX + radiusX * std::cos(angle), centerY + radiusY * std::sin(angle)};
    }
    return points;
}

// Saat yönünde (y aşağı) köşeleri yuvarlatılmış dikdörtgen.
Points roundedBox(float left, float top, float right, float bottom, float radius) {
    radius = std::clamp(radius, 0.0f, std::min(right - left, bottom - top) * 0.5f);
    if (radius < 0.05f) return {{left, top}, {right, top}, {right, bottom}, {left, bottom}};
    const int steps = arcSteps(radius, PI * 0.5f);
    const RoiPoint centers[4] = {{left + radius, top + radius}, {right - radius, top + radius},
                                 {right - radius, bottom - radius}, {left + radius, bottom - radius}};
    Points points;
    points.reserve(4 * (steps + 1));
    for (int corner = 0; corner < 4; ++corner) {
        for (int i = 0; i <= steps; ++i) {
            const float angle = PI * (1.0f + 0.5f * corner) + PI * 0.5f * i / steps;
            points.push_back({centers[corner].x + radius * std::cos(angle), centers[corner].y + radius * std::sin(angle)});
        }
    }
    return points;
}

// Noktalardan geçen eğri (merkezcil Catmull-Rom: dönüşlerde ilmek atmaz).
Points smoothed(const Points& points, bool closed) {
    const int count = static_cast<int>(points.size());
    if (count < 3) return points;
    const auto at = [&](int i) -> RoiPoint {
        if (closed) return points[(i % count + count) % count];
        if (i < 0) return {2.0f * points[0].x - points[1].x, 2.0f * points[0].y - points[1].y};
        if (i >= count) return {2.0f * points[count - 1].x - points[count - 2].x, 2.0f * points[count - 1].y - points[count - 2].y};
        return points[i];
    };
    const auto mix = [](const RoiPoint& a, const RoiPoint& b, float ta, float tb, float t) -> RoiPoint {
        const float f = (t - ta) / (tb - ta);
        return {a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f};
    };
    Points curve;
    const int spans = closed ? count : count - 1;
    for (int i = 0; i < spans; ++i) {
        const RoiPoint p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
        const auto knot = [](const RoiPoint& a, const RoiPoint& b) {
            return std::max(std::sqrt(std::hypot(b.x - a.x, b.y - a.y)), 1e-3f);
        };
        const float t0 = 0.0f, t1 = t0 + knot(p0, p1), t2 = t1 + knot(p1, p2), t3 = t2 + knot(p2, p3);
        const int steps = std::clamp(static_cast<int>(std::hypot(p2.x - p1.x, p2.y - p1.y) / 4.0f), 6, 256);
        for (int s = 0; s < steps; ++s) {
            const float t = t1 + (t2 - t1) * s / steps;
            const RoiPoint a1 = mix(p0, p1, t0, t1, t), a2 = mix(p1, p2, t1, t2, t), a3 = mix(p2, p3, t2, t3, t);
            const RoiPoint b1 = mix(a1, a2, t0, t2, t), b2 = mix(a2, a3, t1, t3, t);
            curve.push_back(mix(b1, b2, t1, t2, t));
        }
    }
    if (!closed) curve.push_back(points.back());
    return curve;
}

// ------------------------------------------------------------------ kapsama
struct Edge {
    float x0, y0, x1, y1;   // y0 < y1
    float direction;
};

void addPolygon(std::vector<Edge>& edges, const Points& points, bool reversed = false) {
    for (std::size_t i = 0; i < points.size(); ++i) {
        const RoiPoint& a = points[i];
        const RoiPoint& b = points[(i + 1) % points.size()];
        if (a.y == b.y) continue;
        const float sign = reversed ? -1.0f : 1.0f;
        if (a.y < b.y) edges.push_back({a.x, a.y, b.x, b.y, sign});
        else edges.push_back({b.x, b.y, a.x, a.y, -sign});
    }
}

// Bir satırda kenarların sağında kalan işaretli alan: önek toplamı alınınca pikselin kaplanan oranı çıkar.
void accumulate(const std::vector<Edge>& edges, int row, int width, std::vector<float>& sums) {
    const float rowTop = static_cast<float>(row), rowBottom = rowTop + 1.0f;
    const float limit = static_cast<float>(width);
    for (const Edge& edge : edges) {
        if (edge.y1 <= rowTop || edge.y0 >= rowBottom) continue;
        const float slope = (edge.x1 - edge.x0) / (edge.y1 - edge.y0);
        const float top = std::max(edge.y0, rowTop), bottom = std::min(edge.y1, rowBottom);
        const float amount = (bottom - top) * edge.direction;
        float from = std::clamp(edge.x0 + (top - edge.y0) * slope, 0.0f, limit);
        float to = std::clamp(edge.x0 + (bottom - edge.y0) * slope, 0.0f, limit);
        if (from > to) std::swap(from, to);
        const int first = static_cast<int>(from);
        const int last = static_cast<int>(std::ceil(to));
        if (last <= first + 1) {   // tek sütun
            const float covered = first + 1.0f - (from + to) * 0.5f;
            sums[first] += amount * covered;
            sums[first + 1] += amount * (1.0f - covered);
            continue;
        }
        // Kenar bu satırda birden çok sütunu geçiyor: her sütunun sonuna kadarki alan parça parça eklenir.
        const float perColumn = amount / (to - from);
        float previous = 0.0f;
        for (int x = first; x <= last; ++x) {
            const float right = x + 1.0f;
            const float reached = std::clamp(right - from, 0.0f, to - from);
            const float area = perColumn * (reached * reached * 0.5f + std::max(0.0f, right - to) * (to - from));
            const float enteredHere = area - previous;   // [0, x+1) arasındaki toplam alandaki artış
            previous = area;
            // sums önek toplamı sütun x'in alanını vermeli: artışların farkı yazılır.
            sums[x] += enteredHere;
            sums[x + 1] -= enteredHere;
        }
        sums[last + 1] += amount;
    }
}

struct Stroke {
    Points points;
    bool closed = false;
    float half = 0.5f;
    float strength = 1.0f;   // bir pikselden ince çizgi soluklaşır
};

// Satırdaki piksellerin çizgiye uzaklığından kapsama (parçalar birleşir: en büyüğü).
void strokeRow(const Stroke& stroke, int row, int width, std::vector<float>& coverage) {
    const float y = row + 0.5f;
    const float reach = stroke.half + 0.5f;
    const std::size_t count = stroke.points.size();
    const std::size_t segments = count == 1 ? 1 : (stroke.closed ? count : count - 1);
    for (std::size_t i = 0; i < segments; ++i) {
        const RoiPoint& a = stroke.points[i];
        const RoiPoint& b = stroke.points[(i + 1) % count];
        if (std::min(a.y, b.y) - reach > y || std::max(a.y, b.y) + reach < y) continue;
        const float dx = b.x - a.x, dy = b.y - a.y;
        // Parçanın bu satıra yetişebilen kısmı
        float t0 = 0.0f, t1 = 1.0f;
        if (std::fabs(dy) > 1e-6f) {
            const float u = (y - reach - a.y) / dy, v = (y + reach - a.y) / dy;
            t0 = std::clamp(std::min(u, v), 0.0f, 1.0f);
            t1 = std::clamp(std::max(u, v), 0.0f, 1.0f);
        }
        const float xa = a.x + dx * t0, xb = a.x + dx * t1;
        const int from = std::max(0, static_cast<int>(std::floor(std::min(xa, xb) - reach)));
        const int to = std::min(width - 1, static_cast<int>(std::ceil(std::max(xa, xb) + reach)));
        const float lengthSquared = dx * dx + dy * dy;
        for (int x = from; x <= to; ++x) {
            if (coverage[x] >= 1.0f) continue;
            const float px = x + 0.5f - a.x, py = y - a.y;
            const float t = lengthSquared > 0.0f ? std::clamp((px * dx + py * dy) / lengthSquared, 0.0f, 1.0f) : 0.0f;
            const float ox = px - dx * t, oy = py - dy * t;
            const float distanceSquared = ox * ox + oy * oy;
            if (distanceSquared >= reach * reach) continue;
            coverage[x] = std::max(coverage[x], std::min(1.0f, reach - std::sqrt(distanceSquared)));
        }
    }
}

template <typename RowWork>
void forEachRow(int begin, int end, double pixels, const RowWork& work) {
    const int available = static_cast<int>(std::thread::hardware_concurrency());
    const int workers = pixels < PARALLEL_FROM ? 1 : std::clamp(available, 1, 8);
    std::atomic<int> next{begin};
    const auto run = [&] {
        for (int from = next.fetch_add(ROW_CHUNK); from < end; from = next.fetch_add(ROW_CHUNK)) {
            work(from, std::min(from + ROW_CHUNK, end));
        }
    };
    std::vector<std::thread> threads;
    for (int i = 1; i < workers; ++i) threads.emplace_back(run);
    run();
    for (std::thread& thread : threads) thread.join();
}

struct Box {
    float left, top, right, bottom;
};

Box boxOf(const ShapeContent& content, float width, float height) {
    const RoiPoint& a = content.points[0];
    const RoiPoint& b = content.points[1];
    return {std::min(a.x, b.x) * width, std::min(a.y, b.y) * height, std::max(a.x, b.x) * width, std::max(a.y, b.y) * height};
}

bool isFilled(const ShapeContent& content) {
    if (content.style.drawMode != ShapeDrawMode::FILL || content.type == ShapeType::LINE) return false;
    return content.type != ShapeType::VECTOR || content.points.size() >= 3;
}

bool isUsable(const ShapeContent& content) {
    return content.type == ShapeType::VECTOR ? !content.points.empty() : content.points.size() >= 2;
}

float distanceToSegment(const RoiPoint& p, const RoiPoint& a, const RoiPoint& b) {
    const float dx = b.x - a.x, dy = b.y - a.y;
    const float lengthSquared = dx * dx + dy * dy;
    const float t = lengthSquared > 0.0f ? std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / lengthSquared, 0.0f, 1.0f) : 0.0f;
    return std::hypot(p.x - a.x - dx * t, p.y - a.y - dy * t);
}

} // namespace

Points ShapeRasterizer::outline(const ShapeContent& content, float width, float height, float projectToBuffer, bool& closed) {
    closed = false;
    if (!isUsable(content) || content.type == ShapeType::GRADIENT) return {};
    if (content.type == ShapeType::LINE || content.type == ShapeType::VECTOR) {
        Points points;
        const std::size_t count = content.type == ShapeType::LINE ? 2 : content.points.size();
        for (std::size_t i = 0; i < count; ++i) points.push_back({content.points[i].x * width, content.points[i].y * height});
        closed = content.type == ShapeType::VECTOR && (content.closed || isFilled(content)) && count >= 3;
        return content.type == ShapeType::VECTOR && content.style.smooth ? smoothed(points, closed) : points;
    }
    closed = true;
    const Box box = boxOf(content, width, height);
    if (content.type == ShapeType::CIRCLE) {
        return ellipse((box.left + box.right) * 0.5f, (box.top + box.bottom) * 0.5f, (box.right - box.left) * 0.5f,
                       (box.bottom - box.top) * 0.5f);
    }
    return roundedBox(box.left, box.top, box.right, box.bottom, content.style.cornerRadius * projectToBuffer);
}

bool ShapeRasterizer::render(const ShapeContent& content, int width, int height, float projectToBuffer,
                             std::vector<unsigned char>& rgba) {
    if (content.type == ShapeType::GRADIENT && width > 0 && height > 0 && isUsable(content)) {
        GradientRasterizer::render(content.gradient, content.points[0], content.points[1], width, height, rgba);
        return true;
    }
    rgba.assign(static_cast<std::size_t>(std::max(width, 0)) * std::max(height, 0) * 4, 0);
    if (width <= 0 || height <= 0 || !isUsable(content) || content.style.color[3] <= 0.0f) return false;

    const float thickness = std::max(content.style.thickness * projectToBuffer, 0.05f);
    std::vector<Edge> edges;
    Stroke stroke;
    bool closed = false;
    const Points line = outline(content, static_cast<float>(width), static_cast<float>(height), projectToBuffer, closed);
    float grow = 1.0f;
    if (isFilled(content)) {
        addPolygon(edges, line);
    } else if (content.type == ShapeType::SQUARE) {
        // Dış dikdörtgen eksi iç dikdörtgen: köşeler sivri kalır.
        const Box box = boxOf(content, static_cast<float>(width), static_cast<float>(height));
        const float half = thickness * 0.5f;
        const float radius = std::min(content.style.cornerRadius * projectToBuffer,
                                      std::min(box.right - box.left, box.bottom - box.top) * 0.5f);
        addPolygon(edges, roundedBox(box.left - half, box.top - half, box.right + half, box.bottom + half,
                                     radius > 0.05f ? radius + half : 0.0f));
        if (box.right - box.left > thickness && box.bottom - box.top > thickness) {
            addPolygon(edges, roundedBox(box.left + half, box.top + half, box.right - half, box.bottom - half,
                                         std::max(radius - half, 0.0f)), true);
        }
        grow += half;
    } else {
        stroke = {line, closed, std::max(thickness, 1.0f) * 0.5f, std::min(thickness, 1.0f)};
        grow += stroke.half;
    }

    float left = 1e30f, top = 1e30f, right = -1e30f, bottom = -1e30f;
    for (const RoiPoint& point : line) {
        left = std::min(left, point.x);
        top = std::min(top, point.y);
        right = std::max(right, point.x);
        bottom = std::max(bottom, point.y);
    }
    if (!(right + grow > 0.0f && bottom + grow > 0.0f && left - grow < width && top - grow < height)) return false;
    const int rowBegin = std::max(0, static_cast<int>(std::floor(top - grow)));
    const int rowEnd = static_cast<int>(std::min<float>(static_cast<float>(height), std::ceil(bottom + grow)));

    unsigned char color[3];
    for (int i = 0; i < 3; ++i) color[i] = static_cast<unsigned char>(std::clamp(content.style.color[i], 0.0f, 1.0f) * 255.0f + 0.5f);
    const float alpha = std::clamp(content.style.color[3], 0.0f, 1.0f) * 255.0f;
    const double area = static_cast<double>(std::min<float>(right - left + 2.0f * grow, static_cast<float>(width))) * (rowEnd - rowBegin);

    forEachRow(rowBegin, rowEnd, area, [&](int from, int to) {
        std::vector<float> coverage(static_cast<std::size_t>(width) + 3);
        for (int row = from; row < to; ++row) {
            std::fill(coverage.begin(), coverage.end(), 0.0f);
            unsigned char* pixel = rgba.data() + static_cast<std::size_t>(height - 1 - row) * width * 4;
            if (!edges.empty()) accumulate(edges, row, width, coverage);
            else strokeRow(stroke, row, width, coverage);
            float sum = 0.0f;
            for (int x = 0; x < width; ++x, pixel += 4) {
                float covered = coverage[x];
                if (!edges.empty()) {
                    sum += covered;
                    covered = std::min(std::fabs(sum), 1.0f);
                } else {
                    covered *= stroke.strength;
                }
                const unsigned char value = static_cast<unsigned char>(covered * alpha + 0.5f);
                if (value == 0) continue;
                pixel[0] = color[0];
                pixel[1] = color[1];
                pixel[2] = color[2];
                pixel[3] = value;
            }
        }
    });
    return true;
}

bool ShapeRasterizer::bounds(const ShapeContent& content, float projectWidth, float projectHeight,
                             float& left, float& top, float& right, float& bottom) {
    if (projectWidth <= 0.0f || projectHeight <= 0.0f) return false;
    bool closed = false;
    const Points points = outline(content, projectWidth, projectHeight, 1.0f, closed);
    if (points.empty()) return false;
    left = top = 1e30f;
    right = bottom = -1e30f;
    for (const RoiPoint& point : points) {
        left = std::min(left, point.x);
        top = std::min(top, point.y);
        right = std::max(right, point.x);
        bottom = std::max(bottom, point.y);
    }
    const float half = isFilled(content) ? 0.0f : content.style.thickness * 0.5f;
    left = (left - half) / projectWidth;
    right = (right + half) / projectWidth;
    top = (top - half) / projectHeight;
    bottom = (bottom + half) / projectHeight;
    return true;
}

bool ShapeRasterizer::hit(const ShapeContent& content, float projectWidth, float projectHeight, const RoiPoint& point, float tolerance) {
    bool closed = false;
    const Points points = outline(content, projectWidth, projectHeight, 1.0f, closed);
    if (points.empty()) return false;
    const RoiPoint at{point.x * projectWidth, point.y * projectHeight};
    const float reach = isFilled(content) ? tolerance : std::max(content.style.thickness * 0.5f, tolerance);
    const std::size_t count = points.size();
    const std::size_t segments = count == 1 ? 1 : (closed ? count : count - 1);
    for (std::size_t i = 0; i < segments; ++i) {
        if (distanceToSegment(at, points[i], points[(i + 1) % count]) <= reach) return true;
    }
    return isFilled(content) && RoiPolygon(points).contains(at.x, at.y);
}

bool ShapeDetail::render(const ShapeContent& content, int layerWidth, int layerHeight, float projectToBuffer, int factor,
                         float left, float top, float right, float bottom) {
    if (!place(layerWidth, layerHeight, factor, left, top, right, bottom)) return false;
    ShapeContent local = content;
    for (RoiPoint& point : local.points) point = {localX(point.x), localY(point.y)};
    return ShapeRasterizer::render(local, width, height, projectToBuffer * factor, rgba);
}

} // namespace Kutil
