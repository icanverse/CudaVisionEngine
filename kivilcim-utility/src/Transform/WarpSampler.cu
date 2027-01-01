#include "Transform/WarpSampler.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace Kutil {

namespace {

constexpr int BLOCK = 16;
constexpr int MAX_SUPERSAMPLE = 4;

struct Field {
    const float* offsets;
    int width, height;
    float pixels;       // uzun kenar (piksel): kayma bununla çarpılır
};

__device__ inline void splineWeights(float t, float (&w)[4]) {
    const float t2 = t * t, t3 = t2 * t;
    w[0] = (1.0f - 3.0f * t + 3.0f * t2 - t3) / 6.0f;
    w[1] = (4.0f - 6.0f * t2 + 3.0f * t3) / 6.0f;
    w[2] = (1.0f + 3.0f * t + 3.0f * t2 - 3.0f * t3) / 6.0f;
    w[3] = t3 / 6.0f;
}

__device__ inline void sharpWeights(float t, float (&w)[4]) {
    const float t2 = t * t, t3 = t2 * t;
    w[0] = 0.5f * (-t + 2.0f * t2 - t3);
    w[1] = 0.5f * (2.0f - 5.0f * t2 + 3.0f * t3);
    w[2] = 0.5f * (t + 4.0f * t2 - 3.0f * t3);
    w[3] = 0.5f * (t3 - t2);
}

// Görüntünün normalize noktasındaki kayma (piksel, y aşağı). B-spline: hücre sınırlarında kırık görünmez.
__device__ inline float2 offsetAt(const Field& field, float u, float v) {
    const float x = u * field.width - 0.5f, y = v * field.height - 0.5f;
    const int ix = static_cast<int>(floorf(x)), iy = static_cast<int>(floorf(y));
    float wx[4], wy[4];
    splineWeights(x - ix, wx);
    splineWeights(y - iy, wy);
    float2 sum = make_float2(0.0f, 0.0f);
    for (int j = 0; j < 4; ++j) {
        const int row = min(max(iy + j - 1, 0), field.height - 1);
        for (int i = 0; i < 4; ++i) {
            const int column = min(max(ix + i - 1, 0), field.width - 1);
            const float* cell = field.offsets + (static_cast<size_t>(row) * field.width + column) * 2;
            const float weight = wx[i] * wy[j];
            sum.x += cell[0] * weight;
            sum.y += cell[1] * weight;
        }
    }
    return make_float2(sum.x * field.pixels, sum.y * field.pixels);
}

__device__ inline float4 fetch(const unsigned char* source, int width, int height, int x, int y) {
    if (x < 0 || y < 0 || x >= width || y >= height) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const unsigned char* p = source + (static_cast<size_t>(y) * width + x) * 4;
    const float a = p[3] / 255.0f;
    return make_float4(p[0] * a, p[1] * a, p[2] * a, a);
}

__device__ inline float4 fetch(const float* source, int width, int height, int x, int y) {
    x = min(max(x, 0), width - 1);
    y = min(max(y, 0), height - 1);
    const float* p = source + (static_cast<size_t>(y) * width + x) * 3;
    return make_float4(p[0], p[1], p[2], 1.0f);
}

template <typename Pixel>
__device__ inline float4 cubic(const Pixel* source, int width, int height, float x, float y) {
    const int ix = static_cast<int>(floorf(x)), iy = static_cast<int>(floorf(y));
    float wx[4], wy[4];
    sharpWeights(x - ix, wx);
    sharpWeights(y - iy, wy);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            const float4 value = fetch(source, width, height, ix + i - 1, iy + j - 1);
            const float weight = wx[i] * wy[j];
            sum.x += value.x * weight; sum.y += value.y * weight; sum.z += value.z * weight; sum.w += value.w * weight;
        }
    }
    return sum;
}

__device__ inline void store(unsigned char* target, const float4& value) {
    const float a = fminf(fmaxf(value.w, 0.0f), 1.0f);
    const float scale = a > 1e-4f ? 1.0f / a : 0.0f;
    target[0] = static_cast<unsigned char>(fminf(fmaxf(value.x * scale, 0.0f), 255.0f) + 0.5f);
    target[1] = static_cast<unsigned char>(fminf(fmaxf(value.y * scale, 0.0f), 255.0f) + 0.5f);
    target[2] = static_cast<unsigned char>(fminf(fmaxf(value.z * scale, 0.0f), 255.0f) + 0.5f);
    target[3] = static_cast<unsigned char>(a * 255.0f + 0.5f);
}

__device__ inline void store(float* target, const float4& value) {
    target[0] = fmaxf(value.x, 0.0f);
    target[1] = fmaxf(value.y, 0.0f);
    target[2] = fmaxf(value.z, 0.0f);
}

template <typename Pixel, int CHANNELS>
__global__ void warpKernel(const Pixel* source, Pixel* target, int width, int height, Field field) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t index = (static_cast<size_t>(y) * width + x) * CHANNELS;
    const auto sourceOf = [&](float px, float py) {   // tampon pikseli → okunacak tampon pikseli
        const float2 offset = offsetAt(field, px / width, 1.0f - py / height);
        return make_float2(px + offset.x, py - offset.y);
    };
    const float2 center = sourceOf(x + 0.5f, y + 0.5f);
    const float2 right = sourceOf(x + 1.5f, y + 0.5f), up = sourceOf(x + 0.5f, y + 1.5f);
    const float shiftX = center.x - (x + 0.5f), shiftY = center.y - (y + 0.5f);
    if (fabsf(shiftX) < 1e-3f && fabsf(shiftY) < 1e-3f) {
        for (int c = 0; c < CHANNELS; ++c) target[index + c] = source[index + c];
        return;
    }
    const float stretch = fmaxf(hypotf(right.x - center.x, right.y - center.y), hypotf(up.x - center.x, up.y - center.y));
    const int samples = min(max(static_cast<int>(ceilf(stretch - 0.25f)), 1), MAX_SUPERSAMPLE);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < samples; ++j) {
        for (int i = 0; i < samples; ++i) {
            const float fx = (i + 0.5f) / samples - 0.5f, fy = (j + 0.5f) / samples - 0.5f;
            const float sx = center.x + (right.x - center.x) * fx + (up.x - center.x) * fy;
            const float sy = center.y + (right.y - center.y) * fx + (up.y - center.y) * fy;
            const float4 value = cubic(source, width, height, sx - 0.5f, sy - 0.5f);
            sum.x += value.x; sum.y += value.y; sum.z += value.z; sum.w += value.w;
        }
    }
    const float scale = 1.0f / (samples * samples);
    store(target + index, make_float4(sum.x * scale, sum.y * scale, sum.z * scale, sum.w * scale));
}

template <typename Pixel, int CHANNELS>
void run(const Pixel* source, Pixel* target, int width, int height, const Field& field) {
    const dim3 grid((width + BLOCK - 1) / BLOCK, (height + BLOCK - 1) / BLOCK);
    warpKernel<Pixel, CHANNELS><<<grid, dim3(BLOCK, BLOCK)>>>(source, target, width, height, field);
    const cudaError_t launched = cudaGetLastError();
    const cudaError_t status = launched != cudaSuccess ? launched : cudaDeviceSynchronize();
    if (status != cudaSuccess) throw std::runtime_error(std::string("sıvılaştırma: ") + cudaGetErrorString(status));
}

} // namespace

void WarpSampler::upload(const WarpField& field) {
    if (uploaded == field.getRevision() && !offsets.empty()) return;
    const std::vector<float>& values = field.getOffsets();
    if (offsets.size() != values.size()) offsets.resizeDiscard(values.size());
    offsets.copyFromHost(values.data(), values.size());
    uploaded = field.getRevision();
}

void WarpSampler::rgba8(const unsigned char* source, unsigned char* target, int width, int height, const WarpField& field) {
    upload(field);
    run<unsigned char, 4>(source, target, width, height, {offsets.data(), field.getWidth(), field.getHeight(), static_cast<float>(max(width, height))});
}

void WarpSampler::rgbFloat(const float* source, float* target, int width, int height, const WarpField& field) {
    upload(field);
    run<float, 3>(source, target, width, height, {offsets.data(), field.getWidth(), field.getHeight(), static_cast<float>(max(width, height))});
}

} // namespace Kutil
