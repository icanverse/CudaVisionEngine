#include "Lighting/LightingRenderer.h"
#include "LightingMath.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <vector>

namespace Klight {

namespace {

constexpr float DEGREES_TO_RADIANS = 3.14159265358979f / 180.0f;
constexpr float HARD_SHADOW = 64.0f;     // shadowSoftness 0
constexpr float SOFT_SHADOW = 5.0f;      // shadowSoftness 1
constexpr float MAX_SMOOTH_SIGMA = 0.012f;  // surfaceSmoothing 1 → genişliğin %1.2'si (piksel sigma)
constexpr float PORTRAIT_SIGMA = 0.030f;     // portre: yüz ayrıntısından geniş, baştan dar
constexpr int MAX_SMOOTH_RADIUS = 160;
constexpr float EDGE_SLOPE = 20.0f;          // / genişlik: komşu piksel farkı bundan çoksa yüzey değil nesne sınırıdır

// Ayrılabilir Gauss: horizontal = 1 yatay, 0 dikey geçiş. Kenarlar kenetlenir.
__global__ void gaussianPassKernel(const float* input, float* output, int width, int height,
                                   const float* weights, int radius, int horizontal) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        int sx = x, sy = y;
        if (horizontal) sx = min(max(x + k, 0), width - 1);
        else sy = min(max(y + k, 0), height - 1);
        sum += input[sy * width + sx] * weights[k + radius];
    }
    output[y * width + x] = sum;
}

// Derinliğin piksel başına eğimi; sınırdaki sıçramalar ayıklanmış. output: önce x, sonra y düzlemi.
__global__ void slopeKernel(const float* depth, float* output, int width, int height, float limit) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int here = y * width + x;
    const int left = x > 0 ? here - 1 : here, right = x + 1 < width ? here + 1 : here;
    const int below = y > 0 ? here - width : here, above = y + 1 < height ? here + width : here;
    const float value = depth[here];
    output[here] = 0.5f * (LightingMath::surfaceStep(value - depth[left], limit) + LightingMath::surfaceStep(depth[right] - value, limit));
    output[height * width + here] = 0.5f * (LightingMath::surfaceStep(value - depth[below], limit) + LightingMath::surfaceStep(depth[above] - value, limit));
}

__global__ void lightingKernel(const float* depth, const float* slope, int width, int height,
                               const LightingMath::GpuLight* lights, int lightCount, LightingMath::GpuParams params,
                               float* shade, float* specular) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float pixelShade[3];
    float pixelSpecular[3];
    LightingMath::shadePixel(depth, slope, width, height, x, y, lights, lightCount, params, pixelShade, pixelSpecular);

    const int index = 3 * (x + y * width);
    for (int c = 0; c < 3; ++c) {
        shade[index + c] = pixelShade[c];
        specular[index + c] = pixelSpecular[c];
    }
}

// Ayarları tampon uzayına (y yukarı, birim = genişlik) çevirir.
LightingMath::GpuLight prepare(const LightSource& source, int width, int height) {
    LightingMath::GpuLight light{};
    light.type = static_cast<int>(source.type);
    for (int c = 0; c < 3; ++c) light.color[c] = source.color[c] * source.intensity;

    const float aspect = static_cast<float>(height) / static_cast<float>(width);
    light.position[0] = source.x;
    light.position[1] = (1.0f - source.y) * aspect;
    light.position[2] = source.height;
    light.radius = std::max(source.radius, 1e-3f);

    if (source.type == LightType::DIRECTIONAL) {
        const float azimuth = source.azimuth * DEGREES_TO_RADIANS;
        const float elevation = std::clamp(source.elevation, 1.0f, 90.0f) * DEGREES_TO_RADIANS;
        light.direction[0] = std::cos(elevation) * std::cos(azimuth);
        light.direction[1] = std::cos(elevation) * std::sin(azimuth);
        light.direction[2] = std::sin(elevation);
    } else if (source.type == LightType::SPOT) {
        float dx = source.targetX - light.position[0];
        float dy = (1.0f - source.targetY) * aspect - light.position[1];
        float dz = -light.position[2];
        const float length = std::sqrt(dx * dx + dy * dy + dz * dz);
        light.direction[0] = dx / length;
        light.direction[1] = dy / length;
        light.direction[2] = dz / length;

        const float outer = std::clamp(source.coneAngle, 1.0f, 89.0f) * DEGREES_TO_RADIANS;
        const float inner = outer * (1.0f - std::clamp(source.coneSoftness, 0.0f, 1.0f));
        light.cosOuter = std::cos(outer);
        light.cosInner = std::max(std::cos(inner), light.cosOuter + 1e-4f);
    }
    return light;
}

} // namespace

int LightingRenderer::loadWeights(float sigma) {
    const int radius = std::min(MAX_SMOOTH_RADIUS, static_cast<int>(std::ceil(sigma * 3.0f)));
    std::vector<float> weights(2 * radius + 1);
    float total = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        const float w = std::exp(-0.5f * (k * k) / (sigma * sigma));
        weights[k + radius] = w;
        total += w;
    }
    for (float& w : weights) w /= total;

    kernelBuffer.resizeDiscard(weights.size());
    kernelBuffer.copyFromHost(weights.data(), weights.size());
    return radius;
}

void LightingRenderer::smooth(const float* input, float* output, int radius) {
    scratchBuffer.resizeDiscard(static_cast<std::size_t>(width) * height);
    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    gaussianPassKernel<<<grid, block>>>(input, scratchBuffer.data(), width, height, kernelBuffer.data(), radius, 1);
    gaussianPassKernel<<<grid, block>>>(scratchBuffer.data(), output, width, height, kernelBuffer.data(), radius, 0);
}

LightingRenderer::Surface LightingRenderer::prepareSurface(const float* d_depth, float sigmaRatio, bool keepEdges) {
    const std::size_t count = static_cast<std::size_t>(width) * height;
    const float sigma = sigmaRatio * static_cast<float>(width);
    const int radius = sigma < 0.5f ? 0 : loadWeights(sigma);
    Surface surface{d_depth, nullptr};
    if (radius > 0) {
        surfaceBuffer.resizeDiscard(count);
        smooth(d_depth, surfaceBuffer.data(), radius);
        surface.depth = surfaceBuffer.data();
    }
    if (keepEdges) {
        // Yumuşatılmış derinliğin eğimi, eğimin yumuşatılmışına eşittir; ikincisinde sınırdaki sıçrama yayılmadan ayıklanabilir.
        slopeBuffer.resizeDiscard(count * 2);
        const dim3 block(16, 16);
        const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
        slopeKernel<<<grid, block>>>(d_depth, slopeBuffer.data(), width, height, EDGE_SLOPE / static_cast<float>(width));
        if (radius > 0) {
            smooth(slopeBuffer.data(), slopeBuffer.data(), radius);
            smooth(slopeBuffer.data() + count, slopeBuffer.data() + count, radius);
        }
        surface.slope = slopeBuffer.data();
    }
    return surface;
}

void LightingRenderer::release() {
    shadeBuffer.reset();
    specularBuffer.reset();
    lightBuffer.reset();
    surfaceBuffer.reset();
    slopeBuffer.reset();
    scratchBuffer.reset();
    kernelBuffer.reset();
    width = 0;
    height = 0;
}

bool LightingRenderer::render(const float* d_depth, int newWidth, int newHeight, const LightingSettings& settings) {
    if (d_depth == nullptr || newWidth <= 0 || newHeight <= 0) return false;

    try {
        width = newWidth;
        height = newHeight;
        const std::size_t count = static_cast<std::size_t>(width) * height * 3;
        shadeBuffer.resizeDiscard(count);
        specularBuffer.resizeDiscard(count);

        std::vector<LightingMath::GpuLight> lights;
        for (const LightSource& source : settings.lights) {
            if (!source.enabled || source.intensity <= 0.0f) continue;
            lights.push_back(prepare(source, width, height));
            if (static_cast<int>(lights.size()) >= MAX_LIGHTS) break;
        }

        const std::size_t lightBytes = std::max<std::size_t>(1, lights.size()) * sizeof(LightingMath::GpuLight);
        lightBuffer.resizeDiscard(lightBytes);
        if (!lights.empty()) {
            lightBuffer.copyFromHost(reinterpret_cast<const unsigned char*>(lights.data()),
                                     lights.size() * sizeof(LightingMath::GpuLight));
        }

        LightingMath::GpuParams params{};
        for (int c = 0; c < 3; ++c) params.ambient[c] = settings.ambientColor[c] * settings.ambientIntensity;
        params.relief = std::max(settings.reliefHeight, 0.0f);
        params.specularStrength = std::max(settings.specularStrength, 0.0f);
        params.shininess = std::max(settings.shininess, 1.0f);
        params.shadows = settings.shadows ? 1 : 0;
        params.shadowStrength = std::clamp(settings.shadowStrength, 0.0f, 1.0f);
        params.portrait = settings.portrait ? 1 : 0;
        const float softness = settings.portrait ? 1.0f : std::clamp(settings.shadowSoftness, 0.0f, 1.0f);
        params.shadowHardness = HARD_SHADOW + (SOFT_SHADOW - HARD_SHADOW) * softness;

        const float smoothing = std::clamp(settings.surfaceSmoothing, 0.0f, 1.0f) * MAX_SMOOTH_SIGMA;
        const Surface surface = prepareSurface(d_depth, settings.portrait ? PORTRAIT_SIGMA + smoothing : smoothing, settings.keepEdges);

        const dim3 block(16, 16);
        const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
        lightingKernel<<<grid, block>>>(surface.depth, surface.slope, width, height,
                                        reinterpret_cast<const LightingMath::GpuLight*>(lightBuffer.data()),
                                        static_cast<int>(lights.size()), params,
                                        shadeBuffer.data(), specularBuffer.data());
        cudaDeviceSynchronize();
        return cudaGetLastError() == cudaSuccess;
    } catch (const std::exception& error) {
        std::cerr << "[Klight] Isiklandirma basarisiz: " << error.what() << "\n";
        return false;
    }
}

} // namespace Klight
