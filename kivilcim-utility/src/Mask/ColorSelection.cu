#include "Mask/ColorSelection.h"
#include "Cuda/CudaBuffer.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace Kutil {

namespace {

constexpr int MAX_SEEDS = 32;
constexpr float LIGHTNESS_WEIGHT = 0.5f;
constexpr float MIN_SOFT_RANGE = 0.012f;    // tolerans 0 iken de kenar pikselleri kısmi seçilebilsin

struct SeedColors {
    float4 value[MAX_SEEDS];    // ölçünün uzayında; w alfa
    int count;
};

__host__ __device__ float linearize(float c) {
    return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
}

// sRGB → ölçünün karşılaştırma uzayı.
__host__ __device__ float4 toMetric(float r, float g, float b, float a, bool perceptual) {
    if (!perceptual) return {r, g, b, a};
    r = linearize(r); g = linearize(g); b = linearize(b);
    const float l = cbrtf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b);
    const float m = cbrtf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b);
    const float s = cbrtf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b);
    return {(0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s) * LIGHTNESS_WEIGHT,
            1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s,
            0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s, a};
}

// 255: tolerans içinde; 1-254: hemen dışında.
__global__ void matchKernel(const unsigned char* rgba, unsigned char* out, int width, int height, SeedColors seeds,
                            bool perceptual, float tolerance, float softRange) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t index = x + static_cast<size_t>(height - 1 - y) * width;    // çıktı üst satırdan başlar
    const unsigned char* p = rgba + 4 * index;
    const float4 c = toMetric(p[0] / 255.0f, p[1] / 255.0f, p[2] / 255.0f, p[3] / 255.0f, perceptual);

    float best = 1.0e9f;
    for (int i = 0; i < seeds.count; ++i) {
        const float4 s = seeds.value[i];
        const float dx = c.x - s.x, dy = c.y - s.y, dz = c.z - s.z;
        float distance = perceptual ? sqrtf(dx * dx + dy * dy + dz * dz) : fmaxf(fabsf(dx), fmaxf(fabsf(dy), fabsf(dz)));
        // Saydam yerin rengi anlamsızdır: iki saydam piksel eştir.
        distance = distance * fminf(c.w, s.w) + fabsf(c.w - s.w);
        best = fminf(best, distance);
    }
    float amount = 1.0f;
    if (best > tolerance + 1.0e-4f) amount = fmaxf(0.0f, 1.0f - (best - tolerance) / softRange) * 0.996f;
    out[x + static_cast<size_t>(y) * width] = static_cast<unsigned char>(amount * 255.0f + 0.5f);
}

// Tohumlardan 255 değerli piksellere 4 komşulukla yayılır; sınırdaki kısmi pikseller değerleriyle eklenir.
std::vector<unsigned char> flood(const std::vector<unsigned char>& match, int width, int height, const std::vector<ColorSeed>& seeds) {
    std::vector<unsigned char> result(match.size(), 0);
    struct Span { int x; int y; };
    std::vector<Span> stack;
    const auto inside = [&](int x, int y) {
        const std::size_t index = x + static_cast<std::size_t>(y) * width;
        return match[index] == 255 && result[index] != 255;
    };
    for (const ColorSeed& seed : seeds) {
        if (seed.x < 0 || seed.y < 0 || seed.x >= width || seed.y >= height) continue;
        // Ortalama renk tıklanan pikselinkinden farklı olabilir: tıklanan piksel her zaman başlangıçtır.
        stack.push_back({seed.x, seed.y});
        while (!stack.empty()) {
            const Span at = stack.back();
            stack.pop_back();
            const std::size_t row = static_cast<std::size_t>(at.y) * width;
            if (result[row + at.x] == 255) continue;
            int left = at.x, right = at.x;
            while (left > 0 && inside(left - 1, at.y)) --left;
            while (right < width - 1 && inside(right + 1, at.y)) ++right;
            std::fill(result.begin() + row + left, result.begin() + row + right + 1, static_cast<unsigned char>(255));
            if (left > 0) result[row + left - 1] = std::max(result[row + left - 1], match[row + left - 1]);
            if (right < width - 1) result[row + right + 1] = std::max(result[row + right + 1], match[row + right + 1]);
            for (const int y : {at.y - 1, at.y + 1}) {
                if (y < 0 || y >= height) continue;
                const std::size_t next = static_cast<std::size_t>(y) * width;
                bool open = false;
                for (int x = left; x <= right; ++x) {
                    if (inside(x, y)) {
                        if (!open) stack.push_back({x, y});
                        open = true;
                    } else {
                        open = false;
                        if (match[next + x] != 255) result[next + x] = std::max(result[next + x], match[next + x]);
                    }
                }
            }
        }
    }
    return result;
}

} // namespace

ColorSeed ColorSelection::sample(const unsigned char* rgba, int width, int height, int x, int y, int radius) {
    ColorSeed seed;
    seed.x = std::clamp(x, 0, width - 1);
    seed.y = std::clamp(y, 0, height - 1);
    const int left = std::max(seed.x - radius, 0), right = std::min(seed.x + radius, width - 1);
    const int top = std::max(seed.y - radius, 0), bottom = std::min(seed.y + radius, height - 1);
    const std::size_t rowBytes = static_cast<std::size_t>(right - left + 1) * 4;
    std::vector<unsigned char> row(rowBytes);
    double sum[3] = {}, alpha = 0.0;
    int count = 0;
    for (int py = top; py <= bottom; ++py) {
        const std::size_t offset = (left + static_cast<std::size_t>(height - 1 - py) * width) * 4;
        Kivilcim::Core::Cuda::throwIfFailed(cudaMemcpy(row.data(), rgba + offset, rowBytes, cudaMemcpyDeviceToHost), "ColorSelection::sample");
        for (std::size_t i = 0; i < rowBytes; i += 4) {
            const double a = row[i + 3] / 255.0;
            for (int c = 0; c < 3; ++c) sum[c] += row[i + c] / 255.0 * a;
            alpha += a;
            ++count;
        }
    }
    for (int c = 0; c < 3; ++c) seed.color[c] = alpha > 0.0 ? static_cast<float>(sum[c] / alpha) : 0.0f;
    seed.color[3] = count > 0 ? static_cast<float>(alpha / count) : 0.0f;
    return seed;
}

std::shared_ptr<const SelectionRaster> ColorSelection::select(const unsigned char* rgba, int width, int height,
                                                              const std::vector<ColorSeed>& seeds, const ColorSelectionSettings& settings) {
    if (rgba == nullptr || width <= 0 || height <= 0 || seeds.empty()) return nullptr;
    const bool perceptual = settings.metric == ColorMetric::PERCEPTUAL;
    SeedColors colors{};
    colors.count = static_cast<int>(std::min<std::size_t>(seeds.size(), MAX_SEEDS));
    for (int i = 0; i < colors.count; ++i) {
        const float* c = seeds[seeds.size() - colors.count + i].color;    // çoksa en yeniler
        colors.value[i] = toMetric(c[0], c[1], c[2], c[3], perceptual);
    }
    const float tolerance = std::clamp(settings.tolerance, 0.0f, 1.0f);
    const float softRange = std::max(tolerance * std::max(settings.softness, 0.0f), MIN_SOFT_RANGE);

    const std::size_t count = static_cast<std::size_t>(width) * height;
    Kivilcim::Core::Cuda::CudaBuffer<unsigned char> matchBuffer(count);
    const dim3 block(16, 16);
    matchKernel<<<dim3((width + 15) / 16, (height + 15) / 16), block>>>(rgba, matchBuffer.data(), width, height, colors, perceptual,
                                                                        tolerance, softRange);
    std::vector<unsigned char> match(count);
    matchBuffer.copyToHost(match.data(), count);
    return SelectionRaster::fromImage(settings.contiguous ? flood(match, width, height, seeds) : match, width, height);
}

} // namespace Kutil
