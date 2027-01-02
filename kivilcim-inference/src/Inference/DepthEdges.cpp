#include "Inference/DepthEdges.h"

#include <algorithm>
#include <cmath>

namespace Kinfer {

namespace {

constexpr float BAND = 0.012f;              // şeridin yarı genişliği (görüntü genişliğine oranı)
constexpr float SAME_SURFACE = 0.05f;       // iki yanın farkı bundan azsa sınır derinlikte yoktur
constexpr float SEPARATE = 0.12f;           // bundan çoksa tam uygulanır
constexpr int NEIGHBOURS[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

// Kayan ortalama (yatay, sonra dikey); kenarda pencere daralır.
std::vector<float> average(const std::vector<float>& values, int width, int height, int radius) {
    std::vector<float> rows(values.size()), result(values.size());
    std::vector<double> sums(static_cast<std::size_t>(std::max(width, height)) + 1, 0.0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) sums[x + 1] = sums[x] + values[static_cast<std::size_t>(y) * width + x];
        for (int x = 0; x < width; ++x) {
            const int from = std::max(0, x - radius), to = std::min(width, x + radius + 1);
            rows[static_cast<std::size_t>(y) * width + x] = static_cast<float>((sums[to] - sums[from]) / (to - from));
        }
    }
    for (int x = 0; x < width; ++x) {
        for (int y = 0; y < height; ++y) sums[y + 1] = sums[y] + rows[static_cast<std::size_t>(y) * width + x];
        for (int y = 0; y < height; ++y) {
            const int from = std::max(0, y - radius), to = std::min(height, y + radius + 1);
            result[static_cast<std::size_t>(y) * width + x] = static_cast<float>((sums[to] - sums[from]) / (to - from));
        }
    }
    return result;
}

// Küçük delikleri ve adacıkları çevresine katar.
void removeSpecks(std::vector<char>& side, int width, int height, std::size_t smallest) {
    std::vector<char> seen(side.size(), 0);
    std::vector<std::size_t> part;
    for (std::size_t start = 0; start < side.size(); ++start) {
        if (seen[start] != 0) continue;
        const char value = side[start];
        part.assign(1, start);
        seen[start] = 1;
        for (std::size_t k = 0; k < part.size(); ++k) {
            const int x = static_cast<int>(part[k] % width), y = static_cast<int>(part[k] / width);
            for (const auto& step : NEIGHBOURS) {
                const int nx = x + step[0], ny = y + step[1];
                if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
                const std::size_t j = static_cast<std::size_t>(ny) * width + nx;
                if (seen[j] != 0 || side[j] != value) continue;
                seen[j] = 1;
                part.push_back(j);
            }
        }
        if (part.size() >= smallest || part.size() == side.size()) continue;
        for (const std::size_t i : part) side[i] = value == 0;
    }
}

// Yarıçaplı karede en küçük ya da en büyük değer (yatay, sonra dikey).
std::vector<float> extreme(const std::vector<float>& values, int width, int height, int radius, bool largest) {
    std::vector<float> rows(values.size()), result(values.size());
    const auto pick = [largest](float a, float b) { return largest ? std::max(a, b) : std::min(a, b); };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float best = values[static_cast<std::size_t>(y) * width + x];
            for (int i = std::max(0, x - radius); i <= std::min(width - 1, x + radius); ++i) best = pick(best, values[static_cast<std::size_t>(y) * width + i]);
            rows[static_cast<std::size_t>(y) * width + x] = best;
        }
    }
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float best = rows[static_cast<std::size_t>(y) * width + x];
            for (int i = std::max(0, y - radius); i <= std::min(height - 1, y + radius); ++i) best = pick(best, rows[static_cast<std::size_t>(i) * width + x]);
            result[static_cast<std::size_t>(y) * width + x] = best;
        }
    }
    return result;
}

} // namespace

void DepthEdges::align(std::vector<float>& depth, int width, int height, const std::vector<unsigned char>& alpha) {
    const std::size_t count = static_cast<std::size_t>(width) * height;
    if (width < 2 || height < 2 || depth.size() != count || alpha.size() != count) return;
    const int band = std::max(3, static_cast<int>(std::lround(BAND * width)));
    // Saçın ana hattı izlenir, teller değil: ayrı duran her tel derinlikte basamak olup komşusuna gölge düşürürdü.
    std::vector<float> outline(count);
    for (std::size_t i = 0; i < count; ++i) outline[i] = alpha[i] / 255.0f;
    outline = average(average(outline, width, height, std::max(1, band / 3)), width, height, std::max(1, band / 3));
    std::vector<char> side(count);
    for (std::size_t i = 0; i < count; ++i) side[i] = outline[i] >= 0.5f;
    removeSpecks(side, width, height, static_cast<std::size_t>(band) * band * 4);
    const auto inside = [&](std::size_t i) { return side[i] != 0; };

    // Sınıra uzaklık (adım sayısı); band'den uzaktakiler -1.
    std::vector<int> distance(count, -1);
    std::vector<std::size_t> front, next;
    const auto each = [&](std::size_t i, const auto& visit) {
        const int x = static_cast<int>(i % width), y = static_cast<int>(i / width);
        for (const auto& step : NEIGHBOURS) {
            const int nx = x + step[0], ny = y + step[1];
            if (nx >= 0 && ny >= 0 && nx < width && ny < height) visit(static_cast<std::size_t>(ny) * width + nx);
        }
    };
    for (std::size_t i = 0; i < count; ++i) {
        bool border = false;
        each(i, [&](std::size_t j) { border = border || inside(i) != inside(j); });
        if (!border) continue;
        distance[i] = 0;
        front.push_back(i);
    }
    if (front.empty()) return;
    for (int step = 1; step <= band; ++step) {
        next.clear();
        for (const std::size_t i : front) {
            each(i, [&](std::size_t j) {
                if (distance[j] >= 0) return;
                distance[j] = step;
                next.push_back(j);
            });
        }
        front.swap(next);
    }

    // Şeridin iç kıyısındaki derinlik aynı tarafta sınıra doğru yayılır; aynı adımda gelenlerin ortalaması alınır.
    const std::vector<float> low = extreme(depth, width, height, band, false), high = extreme(depth, width, height, band, true);
    std::vector<float> filled = depth;
    std::vector<char> known(count, 0);
    front.clear();
    for (std::size_t i = 0; i < count; ++i) {
        if (distance[i] < 0 || distance[i] == band) {
            known[i] = 1;
            if (distance[i] == band) front.push_back(i);
        }
    }
    while (!front.empty()) {
        next.clear();
        for (const std::size_t i : front) {
            each(i, [&](std::size_t j) {
                if (known[j] != 0 || inside(j) != inside(i)) return;
                known[j] = 2;           // bu adımda doluyor
                next.push_back(j);
            });
        }
        for (const std::size_t i : next) {
            float sum = 0.0f;
            int found = 0;
            each(i, [&](std::size_t j) {
                if (known[j] != 1 || inside(j) != inside(i)) return;
                sum += filled[j];
                ++found;
            });
            filled[i] = sum / static_cast<float>(std::max(1, found));
        }
        for (const std::size_t i : next) known[i] = 1;
        front.swap(next);
    }

    for (std::size_t i = 0; i < count; ++i) {
        if (distance[i] < 0) continue;
        const float gap = std::clamp((high[i] - low[i] - SAME_SURFACE) / (SEPARATE - SAME_SURFACE), 0.0f, 1.0f);
        // Kalınlığı şeritten az parçaya (parmak, saç tutamı) içeriden ulaşılamaz: çevresinin yakını ya da uzağı alınır.
        const float value = known[i] != 0 ? filled[i] : (inside(i) ? high[i] : low[i]);
        depth[i] += (value - depth[i]) * gap * gap * (3.0f - 2.0f * gap);
    }
}

} // namespace Kinfer
