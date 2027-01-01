#include "Depth/DepthEffects.h"

#include "Cuda/CudaBuffer.cuh"
#include "Depth/DepthLayerDocument.h"
#include "Depth/HeuristicDepthEstimator.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace Kdepth {

namespace {

constexpr int BLOCK = 16;
constexpr float GAMMA = 2.2f;
constexpr float FULL_BLUR_DISTANCE = 0.5f;   // odaktan bu kadar uzakta bulanıklık en büyüktür
constexpr int MIN_SAMPLES = 32;
constexpr int MAX_SAMPLES = 700;

using FloatBuffer = Kivilcim::Core::Cuda::CudaBuffer<float>;
using Float4Buffer = Kivilcim::Core::Cuda::CudaBuffer<float4>;

__device__ inline float smoothRamp(float low, float high, float x) {
    const float t = fminf(fmaxf((x - low) / (high - low), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Başka boyuttaki derinlik haritası, görüntünün pikselinde.
__device__ inline float depthAt(const float* depth, int depthWidth, int depthHeight, int x, int y, int width, int height) {
    const float u = fminf(fmaxf((x + 0.5f) * depthWidth / width - 0.5f, 0.0f), depthWidth - 1.0f);
    const float v = fminf(fmaxf((y + 0.5f) * depthHeight / height - 0.5f, 0.0f), depthHeight - 1.0f);
    const int x0 = static_cast<int>(u), y0 = static_cast<int>(v);
    const int x1 = min(x0 + 1, depthWidth - 1), y1 = min(y0 + 1, depthHeight - 1);
    const float fx = u - x0, fy = v - y0;
    const float low = depth[y0 * depthWidth + x0] * (1.0f - fx) + depth[y0 * depthWidth + x1] * fx;
    const float high = depth[y1 * depthWidth + x0] * (1.0f - fx) + depth[y1 * depthWidth + x1] * fx;
    return low * (1.0f - fy) + high * fy;
}

// xyz: doğrusal ışık, w: işaretli bulanıklık yarıçapı (artı: odaktan uzak, eksi: odaktan yakın).
__global__ void prepareKernel(const float* rgb, int width, int height, int channels, const float* depth, int depthWidth,
                              int depthHeight, float focus, float range, float radius, float glow, float4* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float distance = focus - depthAt(depth, depthWidth, depthHeight, x, y, width, height);
    const float amount = smoothRamp(0.0f, FULL_BLUR_DISTANCE, fabsf(distance) - range);
    const float* source = rgb + (static_cast<size_t>(y) * width + x) * channels;
    const float luma = 0.2126f * source[0] + 0.7152f * source[1] + 0.0722f * source[2];
    const float gain = 1.0f + 6.0f * glow * amount * smoothRamp(0.72f, 1.0f, luma);
    float4 value;
    value.x = powf(fmaxf(source[0], 0.0f), GAMMA) * gain;
    value.y = powf(fmaxf(source[1], 0.0f), GAMMA) * gain;
    value.z = powf(fmaxf(source[2], 0.0f), GAMMA) * gain;
    value.w = distance < 0.0f ? -amount * radius : amount * radius;
    out[static_cast<size_t>(y) * width + x] = value;
}

// Örnekler seyrekken benek olmasın diye örneklenen görüntü önce factor kat küçültülür.
__global__ void shrinkKernel(const float4* in, int width, int height, int factor, float4* out, int outWidth, int outHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= outWidth || y >= outHeight) return;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int count = 0;
    for (int dy = 0; dy < factor; ++dy) {
        for (int dx = 0; dx < factor; ++dx) {
            const int sx = x * factor + dx, sy = y * factor + dy;
            if (sx >= width || sy >= height) continue;
            const float4 value = in[static_cast<size_t>(sy) * width + sx];
            sum.x += value.x; sum.y += value.y; sum.z += value.z; sum.w += value.w;
            ++count;
        }
    }
    const float scale = 1.0f / max(count, 1);
    out[static_cast<size_t>(y) * outWidth + x] = make_float4(sum.x * scale, sum.y * scale, sum.z * scale, sum.w * scale);
}

// İçten dışa sarmal örnekleme. Bir örnek yalnızca kendi bulanıklık diski bu piksele ulaşıyorsa katılır; arkadaki
// bulanıklık öndeki net nesnenin üstüne, net nesnenin rengi de arka plana taşmaz.
__global__ void gatherKernel(const float4* full, const float4* coarse, int width, int height, int coarseWidth, int coarseHeight,
                             int factor, float radius, int samples, int channels, float* rgb) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float4 center = full[static_cast<size_t>(y) * width + x];
    const float own = fabsf(center.w);
    const float soft = fmaxf(0.5f, factor * 0.75f);
    float3 sum = make_float3(center.x, center.y, center.z);
    float total = 1.0f, joined = 0.0f;
    for (int i = 1; i <= samples; ++i) {
        const float distance = radius * sqrtf(static_cast<float>(i) / samples);
        const float angle = i * 2.39996323f;
        const float px = x + 0.5f + distance * cosf(angle), py = y + 0.5f + distance * sinf(angle);
        if (px < 0.0f || py < 0.0f || px >= width || py >= height) continue;
        const int sx = min(static_cast<int>(px) / factor, coarseWidth - 1), sy = min(static_cast<int>(py) / factor, coarseHeight - 1);
        const float4 value = coarse[static_cast<size_t>(sy) * coarseWidth + sx];
        float reach = fabsf(value.w);
        if (value.w > center.w) reach = fminf(reach, own * 2.0f);
        const float weight = smoothRamp(distance - soft, distance + soft, reach) * smoothRamp(0.0f, 1.0f, reach);   // net örnek yayılmaz
        const float3 mean = make_float3(sum.x / total, sum.y / total, sum.z / total);
        sum.x += mean.x + (value.x - mean.x) * weight;
        sum.y += mean.y + (value.y - mean.y) * weight;
        sum.z += mean.z + (value.z - mean.z) * weight;
        total += 1.0f;
        joined += weight;
    }
    if (joined < 1e-3f) return;   // net yer bit bit aynı kalır
    float* target = rgb + (static_cast<size_t>(y) * width + x) * channels;
    target[0] = powf(sum.x / total, 1.0f / GAMMA);
    target[1] = powf(sum.y / total, 1.0f / GAMMA);
    target[2] = powf(sum.z / total, 1.0f / GAMMA);
}

__global__ void fogKernel(float* rgb, int width, int height, int channels, const float* depth, int depthWidth, int depthHeight,
                          float density, float start, float3 color) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float far = 1.0f - depthAt(depth, depthWidth, depthHeight, x, y, width, height);
    const float travelled = fminf(fmaxf((far - start) / fmaxf(1.0f - start, 1e-3f), 0.0f), 1.0f);
    const float amount = 1.0f - expf(-4.0f * density * travelled);
    float* target = rgb + (static_cast<size_t>(y) * width + x) * channels;
    target[0] += (color.x - target[0]) * amount;
    target[1] += (color.y - target[1]) * amount;
    target[2] += (color.z - target[2]) * amount;
}

// Alan ortalamasıyla küçültme (RGB).
__global__ void areaKernel(const float* in, int width, int height, int channels, float* out, int outWidth, int outHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= outWidth || y >= outHeight) return;
    const int x0 = static_cast<int>(static_cast<long long>(x) * width / outWidth);
    const int y0 = static_cast<int>(static_cast<long long>(y) * height / outHeight);
    const int x1 = max(x0 + 1, static_cast<int>(static_cast<long long>(x + 1) * width / outWidth));
    const int y1 = max(y0 + 1, static_cast<int>(static_cast<long long>(y + 1) * height / outHeight));
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (int sy = y0; sy < y1; ++sy) {
        for (int sx = x0; sx < x1; ++sx) {
            const float* value = in + (static_cast<size_t>(sy) * width + sx) * channels;
            for (int c = 0; c < 3; ++c) sum[c] += value[c];
        }
    }
    for (int c = 0; c < 3; ++c) out[(static_cast<size_t>(y) * outWidth + x) * 3 + c] = sum[c] / ((x1 - x0) * (y1 - y0));
}

dim3 gridFor(int width, int height) {
    return dim3((width + BLOCK - 1) / BLOCK, (height + BLOCK - 1) / BLOCK);
}

void finish(const char* what) {
    const cudaError_t launched = cudaGetLastError();
    const cudaError_t status = launched != cudaSuccess ? launched : cudaDeviceSynchronize();
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

} // namespace

void DepthEffects::focusBlur(float* d_rgb, int width, int height, int channels, const DepthMap& depth, const FocusBlurSettings& settings) {
    if (d_rgb == nullptr || depth.empty() || channels < 3 || settings.radius < 0.25f) return;
    const float radius = settings.radius;
    const int samples = std::clamp(static_cast<int>(radius * radius * 0.6f), MIN_SAMPLES, MAX_SAMPLES);
    const float spacing = radius * std::sqrt(3.14159265f / static_cast<float>(samples));
    const int factor = std::max(1, static_cast<int>(std::lround(spacing / 1.3f)));

    const std::size_t count = static_cast<std::size_t>(width) * height;
    Float4Buffer full(count);
    const dim3 block(BLOCK, BLOCK);
    prepareKernel<<<gridFor(width, height), block>>>(d_rgb, width, height, channels, depth.data(), depth.getWidth(), depth.getHeight(),
                                                     settings.focus, std::max(settings.range, 0.0f), radius,
                                                     std::clamp(settings.glow, 0.0f, 1.0f), full.data());
    Float4Buffer coarse;
    int coarseWidth = width, coarseHeight = height;
    if (factor > 1) {
        coarseWidth = (width + factor - 1) / factor;
        coarseHeight = (height + factor - 1) / factor;
        coarse.resizeDiscard(static_cast<std::size_t>(coarseWidth) * coarseHeight);
        shrinkKernel<<<gridFor(coarseWidth, coarseHeight), block>>>(full.data(), width, height, factor, coarse.data(), coarseWidth, coarseHeight);
    }
    gatherKernel<<<gridFor(width, height), block>>>(full.data(), factor > 1 ? coarse.data() : full.data(), width, height, coarseWidth,
                                                    coarseHeight, factor, radius, samples, channels, d_rgb);
    finish("derinlikle bulanıklık");
}

void DepthEffects::fog(float* d_rgb, int width, int height, int channels, const DepthMap& depth, const FogSettings& settings) {
    if (d_rgb == nullptr || depth.empty() || channels < 3 || settings.density <= 0.0f) return;
    fogKernel<<<gridFor(width, height), dim3(BLOCK, BLOCK)>>>(d_rgb, width, height, channels, depth.data(), depth.getWidth(),
                                                              depth.getHeight(), settings.density, std::clamp(settings.start, 0.0f, 0.99f),
                                                              make_float3(settings.color[0], settings.color[1], settings.color[2]));
    finish("sis");
}

bool DepthEffects::estimate(const float* d_rgb, int width, int height, int channels, DepthMap& outDepth) {
    if (d_rgb == nullptr || width <= 0 || height <= 0 || channels < 3) return false;
    const double scale = std::min(1.0, static_cast<double>(DepthLayerDocument::WORKING_SIDE) / std::max(width, height));
    const int smallWidth = std::max(1, static_cast<int>(width * scale + 0.5));
    const int smallHeight = std::max(1, static_cast<int>(height * scale + 0.5));
    FloatBuffer small(static_cast<std::size_t>(smallWidth) * smallHeight * 3);
    areaKernel<<<gridFor(smallWidth, smallHeight), dim3(BLOCK, BLOCK)>>>(d_rgb, width, height, channels, small.data(), smallWidth, smallHeight);
    finish("derinlik için küçültme");
    HeuristicDepthEstimator estimator;
    return estimator.estimate(small.data(), smallWidth, smallHeight, 3, true, outDepth);
}

} // namespace Kdepth
