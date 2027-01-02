#include "Merge/PyramidBlender.h"

#include "Merge/FrameMap.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace Kutil {

namespace {

constexpr int BLOCK = 16;
constexpr int SMALLEST_LEVEL = 24;

__global__ void warpKernel(const float* source, float* target, FrameMap map, float gain) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= map.width || y >= map.height) return;
    const float3 color = sampleCubic(source, map.width, map.height, sourceOf(map, static_cast<float>(x), static_cast<float>(y)));
    float* out = target + (static_cast<size_t>(y) * map.width + x) * 3;
    out[0] = fmaxf(color.x * gain, 0.0f);
    out[1] = fmaxf(color.y * gain, 0.0f);
    out[2] = fmaxf(color.z * gain, 0.0f);
}

__global__ void downKernel(const float* source, int width, int height, int channels, float* target, int targetWidth, int targetHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= targetWidth || y >= targetHeight) return;
    const float w[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    for (int c = 0; c < channels; ++c) {
        float sum = 0.0f;
        for (int j = 0; j < 5; ++j) {
            const int sy = min(max(y * 2 + j - 2, 0), height - 1);
            for (int i = 0; i < 5; ++i) {
                const int sx = min(max(x * 2 + i - 2, 0), width - 1);
                sum += source[(static_cast<size_t>(sy) * width + sx) * channels + c] * w[i] * w[j];
            }
        }
        target[(static_cast<size_t>(y) * targetWidth + x) * channels + c] = sum;
    }
}

__global__ void upKernel(const float* source, int width, int height, float* target, int targetWidth, int targetHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= targetWidth || y >= targetHeight) return;
    const int ix = x >> 1, iy = y >> 1;
    const float ex[3] = {0.125f, 0.75f, 0.125f}, ox[3] = {0.0f, 0.5f, 0.5f};
    const float* wx = (x & 1) ? ox : ex;
    const float* wy = (y & 1) ? ox : ex;
    for (int c = 0; c < 3; ++c) {
        float sum = 0.0f;
        for (int j = 0; j < 3; ++j) {
            const int sy = min(max(iy + j - 1, 0), height - 1);
            for (int i = 0; i < 3; ++i) {
                const int sx = min(max(ix + i - 1, 0), width - 1);
                sum += source[(static_cast<size_t>(sy) * width + sx) * 3 + c] * wx[i] * wy[j];
            }
        }
        target[(static_cast<size_t>(y) * targetWidth + x) * 3 + c] = sum;
    }
}

// sum += (image - below) * mask; below yoksa (en küçük kat) görüntünün kendisi.
__global__ void accumulateKernel(const float* image, const float* below, const float* mask, float* sum, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t i = static_cast<size_t>(y) * width + x;
    for (int c = 0; c < 3; ++c) sum[i * 3 + c] += (image[i * 3 + c] - (below != nullptr ? below[i * 3 + c] : 0.0f)) * mask[i];
}

__global__ void addKernel(float* target, const float* other, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t i = (static_cast<size_t>(y) * width + x) * 3;
    for (int c = 0; c < 3; ++c) target[i + c] += other[i + c];
}

__global__ void weightKernel(const float* mask, float* weight, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t i = static_cast<size_t>(y) * width + x;
    weight[i] += mask[i];
}

__global__ void normalizeKernel(float* sum, const float* weight, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t i = static_cast<size_t>(y) * width + x;
    const float scale = weight[i] > 1e-12f ? 1.0f / weight[i] : 0.0f;
    for (int c = 0; c < 3; ++c) sum[i * 3 + c] *= scale;
}

dim3 gridOf(int width, int height) {
    return dim3((width + BLOCK - 1) / BLOCK, (height + BLOCK - 1) / BLOCK);
}

void check() {
    const cudaError_t launched = cudaGetLastError();
    const cudaError_t status = launched != cudaSuccess ? launched : cudaDeviceSynchronize();
    if (status != cudaSuccess) throw std::runtime_error(std::string("kare birleştirme: ") + cudaGetErrorString(status));
}

const dim3 TILE(BLOCK, BLOCK);

} // namespace

std::size_t PyramidBlender::memoryNeeded(int width, int height, bool normalize) {
    // görüntü 1, toplam 4, maske 4/3, ara 3; normalize ağırlığı 4/3
    return static_cast<std::size_t>(static_cast<double>(width) * height * sizeof(float) * (1.0 + 4.0 + 1.34 + 3.0 + (normalize ? 1.34 : 0.0)));
}

void PyramidBlender::warp(const Buffer& source, Buffer& target, int width, int height, const Similarity& transform, float gain) {
    const FrameMap map{transform.a, transform.b, transform.x, transform.y, width, height};
    warpKernel<<<gridOf(width, height), TILE>>>(source.data(), target.data(), map, gain);
    check();
}

void PyramidBlender::begin(int width, int height, bool normalize) {
    release();
    normalizing = normalize;
    for (int w = width, h = height;; w = (w + 1) / 2, h = (h + 1) / 2) {
        Layer layer;
        layer.width = w;
        layer.height = h;
        const std::size_t count = static_cast<std::size_t>(w) * h;
        if (!levels.empty()) layer.image.resizeDiscard(count * 3);
        layer.mask.resizeDiscard(count);
        layer.sum.resizeDiscard(count * 3);
        layer.sum.zero();
        if (normalize) {
            layer.weight.resizeDiscard(count);
            layer.weight.zero();
        }
        levels.push_back(std::move(layer));
        if (std::min(w, h) <= SMALLEST_LEVEL) break;
    }
    upsampled.resizeDiscard(static_cast<std::size_t>(width) * height * 3);
}

void PyramidBlender::add(const Buffer& rgb) {
    if (levels.empty()) throw std::runtime_error("birleştirme başlamadı");
    for (std::size_t l = 0; l < levels.size(); ++l) {
        Layer& layer = levels[l];
        const float* image = l == 0 ? rgb.data() : layer.image.data();
        const dim3 grid = gridOf(layer.width, layer.height);
        const float* below = nullptr;
        if (l + 1 < levels.size()) {
            Layer& next = levels[l + 1];
            const dim3 nextGrid = gridOf(next.width, next.height);
            downKernel<<<nextGrid, TILE>>>(image, layer.width, layer.height, 3, next.image.data(), next.width, next.height);
            downKernel<<<nextGrid, TILE>>>(layer.mask.data(), layer.width, layer.height, 1, next.mask.data(), next.width, next.height);
            upKernel<<<grid, TILE>>>(next.image.data(), next.width, next.height, upsampled.data(), layer.width, layer.height);
            below = upsampled.data();
        }
        accumulateKernel<<<grid, TILE>>>(image, below, layer.mask.data(), layer.sum.data(), layer.width, layer.height);
        if (normalizing) weightKernel<<<grid, TILE>>>(layer.mask.data(), layer.weight.data(), layer.width, layer.height);
    }
    check();
}

const PyramidBlender::Buffer& PyramidBlender::finish() {
    if (levels.empty()) throw std::runtime_error("birleştirme başlamadı");
    if (normalizing) {
        for (Layer& layer : levels) normalizeKernel<<<gridOf(layer.width, layer.height), TILE>>>(layer.sum.data(), layer.weight.data(), layer.width, layer.height);
    }
    for (std::size_t l = levels.size() - 1; l > 0; --l) {
        Layer& target = levels[l - 1];
        const dim3 grid = gridOf(target.width, target.height);
        upKernel<<<grid, TILE>>>(levels[l].sum.data(), levels[l].width, levels[l].height, upsampled.data(), target.width, target.height);
        addKernel<<<grid, TILE>>>(target.sum.data(), upsampled.data(), target.width, target.height);
    }
    check();
    return levels.front().sum;
}

void PyramidBlender::release() {
    levels.clear();
    upsampled.reset();
}

} // namespace Kutil
