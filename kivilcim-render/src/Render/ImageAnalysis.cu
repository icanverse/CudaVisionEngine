#include "Render/ImageAnalysis.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace Krender {

namespace {

constexpr int TILE = 16;
constexpr float RAD_TO_DEG = 57.29577951f;

struct TileStats {
    float count;              // sayılan piksel
    float luminance;          // toplam
    float minimum, maximum;   // parlaklık
    float step;               // komşu iki piksel arasındaki en büyük fark
    float laplacian;          // |Immerkaer çekirdeği| toplamı
    float darkChannel;        // en koyu kanalın en küçüğü
    float saturation, colored;            // doygunluk toplamı ve sayısı
    float neutral, red, green, blue;      // griye yakın pikseller
    float jxx, jyy, jxy;                  // yapı tensörü
};

// Karo başına bir iş parçacığı; kenar farkları görüntü sınırında tutulur, karo sınırında tutulmaz.
__global__ void tileKernel(const float* image, int width, int height, int channels, TileStats* output, int columns, int rows) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (column >= columns || row >= rows) return;

    const auto pixel = [&](int x, int y) {
        x = min(max(x, 0), width - 1);
        y = min(max(y, 0), height - 1);
        return image + (static_cast<size_t>(y) * width + x) * channels;
    };
    const auto luminance = [&](int x, int y) {
        const float* c = pixel(x, y);
        return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
    };

    TileStats s = {};
    s.minimum = 1e9f;
    s.maximum = -1e9f;
    s.darkChannel = 1.0f;
    const int x1 = min((column + 1) * TILE, width);
    const int y1 = min((row + 1) * TILE, height);
    for (int y = row * TILE; y < y1; ++y) {
        for (int x = column * TILE; x < x1; ++x) {
            const float* c = pixel(x, y);
            if (channels == 4 && c[3] < 0.5f) continue;
            float l[3][3];
            for (int j = 0; j < 3; ++j) {
                for (int i = 0; i < 3; ++i) l[j][i] = luminance(x + i - 1, y + j - 1);
            }
            const float value = l[1][1];
            s.count += 1.0f;
            s.luminance += value;
            s.minimum = fminf(s.minimum, value);
            s.maximum = fmaxf(s.maximum, value);
            s.step = fmaxf(s.step, fmaxf(fabsf(l[1][2] - value), fabsf(l[2][1] - value)));
            s.laplacian += fabsf(l[0][0] + l[0][2] + l[2][0] + l[2][2] - 2.0f * (l[0][1] + l[1][0] + l[1][2] + l[2][1]) + 4.0f * value);

            const float gx = (l[0][2] + 2.0f * l[1][2] + l[2][2] - l[0][0] - 2.0f * l[1][0] - l[2][0]) * 0.125f;
            const float gy = (l[2][0] + 2.0f * l[2][1] + l[2][2] - l[0][0] - 2.0f * l[0][1] - l[0][2]) * 0.125f;
            s.jxx += gx * gx;
            s.jyy += gy * gy;
            s.jxy += gx * gy;

            const float high = fmaxf(c[0], fmaxf(c[1], c[2]));
            const float low = fminf(c[0], fminf(c[1], c[2]));
            s.darkChannel = fminf(s.darkChannel, low);
            if (high < 0.06f) continue;
            const float saturation = (high - fmaxf(low, 0.0f)) / high;
            s.saturation += saturation;
            s.colored += 1.0f;
            if (saturation < 0.3f && value > 0.15f && high < 0.98f) {
                s.neutral += 1.0f;
                s.red += c[0];
                s.green += c[1];
                s.blue += c[2];
            }
        }
    }
    output[static_cast<size_t>(row) * columns + column] = s;
}

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

struct DeviceTiles {
    TileStats* data = nullptr;
    explicit DeviceTiles(std::size_t count) { check(cudaMalloc(&data, count * sizeof(TileStats)), "analiz belleği"); }
    ~DeviceTiles() { if (data != nullptr) cudaFree(data); }
    DeviceTiles(const DeviceTiles&) = delete;
    DeviceTiles& operator=(const DeviceTiles&) = delete;
};

float percentile(std::vector<float>& values, float ratio) {
    if (values.empty()) return 0.0f;
    const auto at = values.begin() + static_cast<std::ptrdiff_t>(ratio * static_cast<float>(values.size() - 1));
    std::nth_element(values.begin(), at, values.end());
    return *at;
}

float percentile(const ImageHistogram& histogram, float ratio) {
    const auto& bins = histogram.bins[ImageHistogram::LUMINANCE];
    const double limit = static_cast<double>(histogram.total) * ratio;
    double sum = 0.0;
    for (int i = 0; i < ImageHistogram::BINS; ++i) {
        sum += bins[i];
        if (sum >= limit) return static_cast<float>(i) / (ImageHistogram::BINS - 1);
    }
    return 1.0f;
}

// Karoların baskın kenar yönlerinden, yataya ya da dikeye en çok MAX_TILT uzaktakilerin tepe açısı.
void measureTilt(const std::vector<TileStats>& tiles, ImageAnalysis& result) {
    constexpr float MAX_TILT = 15.0f;
    constexpr int PER_DEGREE = 4;
    constexpr int COUNT = static_cast<int>(2 * MAX_TILT) * PER_DEGREE + 1;
    std::array<float, COUNT> votes{};
    float total = 0.0f;
    for (const TileStats& tile : tiles) {
        const float energy = tile.jxx + tile.jyy;
        if (tile.maximum - tile.minimum < 0.08f || energy <= 0.0f) continue;
        const float difference = tile.jxx - tile.jyy;
        const float coherence = std::sqrt(difference * difference + 4.0f * tile.jxy * tile.jxy) / energy;
        if (coherence < 0.9f) continue;   // tek yönlü kenar değil
        float angle = 0.5f * std::atan2(2.0f * tile.jxy, difference) * RAD_TO_DEG;   // gradyan yönü, -90..90
        if (angle > 45.0f) angle -= 90.0f;
        else if (angle < -45.0f) angle += 90.0f;
        const float weight = coherence * coherence;
        total += weight;
        if (std::fabs(angle) > MAX_TILT) continue;
        const float position = (angle + MAX_TILT) * PER_DEGREE;
        for (int i = std::max(0, static_cast<int>(position) - 3); i <= std::min(COUNT - 1, static_cast<int>(position) + 4); ++i) {
            const float distance = (static_cast<float>(i) - position) / 1.5f;
            votes[i] += weight * std::exp(-0.5f * distance * distance);
        }
    }
    if (total <= 0.0f) return;
    const int peak = static_cast<int>(std::max_element(votes.begin(), votes.end()) - votes.begin());
    float sum = 0.0f, moment = 0.0f;
    for (int i = std::max(0, peak - 2); i <= std::min(COUNT - 1, peak + 2); ++i) {
        sum += votes[i];
        moment += votes[i] * static_cast<float>(i);
    }
    if (sum <= 0.0f) return;
    result.tilt = moment / sum / PER_DEGREE - MAX_TILT;
    const float enough = std::min(1.0f, total / 40.0f);     // az sayıda kenar karosu güven vermez
    result.tiltConfidence = std::min(1.0f, votes[peak] / total * 2.0f) * enough;
}

} // namespace

ImageAnalysis ImageAnalysis::compute(const float* d_image, int width, int height, int channels) {
    ImageAnalysis result;
    result.width = width;
    result.height = height;
    if (d_image == nullptr || width <= 0 || height <= 0 || channels < 3) return result;

    const ImageHistogram histogram = ImageHistogram::compute(d_image, width, height, channels);
    if (histogram.total == 0) return result;
    result.darkest = percentile(histogram, 0.01f);
    result.shadows = percentile(histogram, 0.10f);
    result.median = percentile(histogram, 0.50f);
    result.highlights = percentile(histogram, 0.90f);
    result.brightest = percentile(histogram, 0.99f);
    const auto& bins = histogram.bins[ImageHistogram::LUMINANCE];
    const auto total = static_cast<float>(histogram.total);
    result.clippedDark = static_cast<float>(bins[0] + bins[1]) / total;
    result.clippedBright = static_cast<float>(bins[254] + bins[255]) / total;

    const int columns = (width + TILE - 1) / TILE;
    const int rows = (height + TILE - 1) / TILE;
    const std::size_t count = static_cast<std::size_t>(columns) * rows;
    const DeviceTiles tilesOnDevice(count);
    tileKernel<<<dim3((columns + 7) / 8, (rows + 7) / 8), dim3(8, 8)>>>(d_image, width, height, channels, tilesOnDevice.data, columns, rows);
    check(cudaGetLastError(), "analiz");
    std::vector<TileStats> tiles(count);
    check(cudaMemcpy(tiles.data(), tilesOnDevice.data, count * sizeof(TileStats), cudaMemcpyDeviceToHost), "analiz");
    std::erase_if(tiles, [](const TileStats& tile) { return tile.count < TILE * TILE / 2; });
    if (tiles.empty()) return result;

    double pixels = 0, saturation = 0, colored = 0, neutral = 0, red = 0, green = 0, blue = 0, dark = 0;
    std::vector<float> noise, edges;
    for (const TileStats& tile : tiles) {
        pixels += tile.count;
        saturation += tile.saturation;
        colored += tile.colored;
        neutral += tile.neutral;
        red += tile.red;
        green += tile.green;
        blue += tile.blue;
        dark += tile.darkChannel;
        const float mean = tile.luminance / tile.count;
        // Uçlara yapışmış karoda gürültü kesilmiştir, ölçülmez.
        if (mean > 0.03f && mean < 0.95f) noise.push_back(tile.laplacian / tile.count);
        const float range = tile.maximum - tile.minimum;
        if (range > 0.2f) edges.push_back(tile.step / range);
    }
    if (colored > 0) result.saturation = static_cast<float>(saturation / colored);
    result.neutralShare = static_cast<float>(neutral / pixels);
    if (neutral > 0) {
        result.warmth = static_cast<float>((red - blue) / neutral);
        result.green = static_cast<float>((green - (red + blue) * 0.5) / neutral);
    }
    result.haze = static_cast<float>(dark / static_cast<double>(tiles.size()));
    // Immerkaer: sigma = sqrt(pi / 2) / 6 · ortalama |N * I|; dokusuz karolar için düşük yüzdelik.
    result.noise = percentile(noise, 0.15f) * 1.2533141f / 6.0f;
    result.sharpness = percentile(edges, 0.90f);
    measureTilt(tiles, result);
    result.valid = true;
    return result;
}

} // namespace Krender
