#include "Paint/BrushStroke.h"
#include "PaintMath.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace Kutil {

namespace {

// Kapsül kapsamasını tampona işler (en büyüğü kalır). Bölge görüntü pikselinde (y aşağı).
__global__ void stampSegmentKernel(unsigned char* coverage, int width, int height,
                                   int regionLeft, int regionTop, int regionWidth, int regionHeight,
                                   float ax, float ay, float bx, float by, float radius, float hardness) {
    const int localX = blockIdx.x * blockDim.x + threadIdx.x;
    const int localY = blockIdx.y * blockDim.y + threadIdx.y;
    if (localX >= regionWidth || localY >= regionHeight) return;

    const int x = regionLeft + localX;
    const int y = regionTop + localY;
    const float distance = PaintMath::segmentDistance(x + 0.5f, y + 0.5f, ax, ay, bx, by);
    const float amount = PaintMath::brushFalloff(distance, radius, hardness);
    if (amount <= 0.0f) return;

    const int index = x + (height - 1 - y) * width;
    const unsigned char value = static_cast<unsigned char>(amount * 255.0f + 0.5f);
    if (value > coverage[index]) coverage[index] = value;
}

// Değişen bölgeyi vuruş öncesi içerikten yeniden birleştirir.
__global__ void compositeStrokeKernel(const unsigned char* base, unsigned char* target,
                                      const unsigned char* coverage, const unsigned char* mask,
                                      int width, int height,
                                      int regionLeft, int regionTop, int regionWidth, int regionHeight,
                                      float red, float green, float blue, float opacity, bool erase) {
    const int localX = blockIdx.x * blockDim.x + threadIdx.x;
    const int localY = blockIdx.y * blockDim.y + threadIdx.y;
    if (localX >= regionWidth || localY >= regionHeight) return;

    const int x = regionLeft + localX;
    const int y = regionTop + localY;
    const int index = x + (height - 1 - y) * width;

    float amount = coverage[index] * (1.0f / 255.0f) * opacity;
    if (mask != nullptr) amount *= mask[index] * (1.0f / 255.0f);
    if (amount <= 0.0f) return;

    const unsigned char* source = base + 4 * static_cast<size_t>(index);
    unsigned char* destination = target + 4 * static_cast<size_t>(index);
    if (erase) {
        PaintMath::eraseOver(source, destination, amount);
    } else {
        const float color[3] = {red, green, blue};
        PaintMath::paintOver(source, destination, color, amount);
    }
}

// Maske vuruşu: tek kanal, hedef değere kapsama · opaklık kadar yaklaşır.
__global__ void compositeMaskStrokeKernel(const unsigned char* base, unsigned char* target,
                                          const unsigned char* coverage, const unsigned char* mask,
                                          int width, int height,
                                          int regionLeft, int regionTop, int regionWidth, int regionHeight,
                                          float value, float opacity) {
    const int localX = blockIdx.x * blockDim.x + threadIdx.x;
    const int localY = blockIdx.y * blockDim.y + threadIdx.y;
    if (localX >= regionWidth || localY >= regionHeight) return;

    const size_t index = (regionLeft + localX) + static_cast<size_t>(height - 1 - (regionTop + localY)) * width;
    float amount = coverage[index] * (1.0f / 255.0f) * opacity;
    if (mask != nullptr) amount *= mask[index] * (1.0f / 255.0f);
    if (amount <= 0.0f) return;
    target[index] = static_cast<unsigned char>(base[index] + (value * 255.0f - base[index]) * amount + 0.5f);
}

dim3 grid2D(int width, int height, const dim3& block) {
    return dim3((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
}

RoiRect unite(const RoiRect& a, const RoiRect& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    const int left = std::min(a.x, b.x);
    const int top = std::min(a.y, b.y);
    return {left, top, std::max(a.right(), b.right()) - left, std::max(a.bottom(), b.bottom()) - top};
}

} // namespace

void BrushStroke::begin(int newWidth, int newHeight, const unsigned char* baseRgba, unsigned char* targetRgba,
                        const unsigned char* selectionMask, const BrushSettings& brushSettings) {
    width = newWidth;
    height = newHeight;
    base = baseRgba;
    target = targetRgba;
    mask = selectionMask;
    settings = brushSettings;
    settings.radius = std::max(settings.radius, 0.5f);
    settings.hardness = std::clamp(settings.hardness, 0.0f, 1.0f);
    settings.opacity = std::clamp(settings.opacity, 0.0f, 1.0f);

    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (coverage.size() != count) coverage.resizeDiscard(count);
    coverage.zero();

    dirty = {};
    hasLastPoint = false;
    singleChannel = false;
    active = width > 0 && height > 0 && base != nullptr && target != nullptr;
}

void BrushStroke::beginMask(int newWidth, int newHeight, const unsigned char* baseMask, unsigned char* targetMask,
                            const unsigned char* selectionMask, const BrushSettings& brushSettings) {
    begin(newWidth, newHeight, baseMask, targetMask, selectionMask, brushSettings);
    settings.maskValue = std::clamp(settings.maskValue, 0.0f, 1.0f);
    singleChannel = true;
}

void BrushStroke::addPoint(const RoiPoint& point) {
    if (!active) return;
    stampSegment(hasLastPoint ? lastPoint : point, point);
    lastPoint = point;
    hasLastPoint = true;
}

void BrushStroke::end() {
    active = false;
    hasLastPoint = false;
    base = nullptr;
    target = nullptr;
    mask = nullptr;
}

void BrushStroke::release() {
    end();
    coverage.reset();
}

void BrushStroke::stampSegment(const RoiPoint& from, const RoiPoint& to) {
    const float reach = settings.radius + 1.0f;
    const RoiRect region = RoiRect{
        static_cast<int>(std::floor(std::min(from.x, to.x) - reach)),
        static_cast<int>(std::floor(std::min(from.y, to.y) - reach)),
        static_cast<int>(std::ceil(std::fabs(to.x - from.x) + 2.0f * reach)) + 1,
        static_cast<int>(std::ceil(std::fabs(to.y - from.y) + 2.0f * reach)) + 1
    }.clampTo(width, height);
    if (region.empty()) return;

    const dim3 block(16, 16);
    const dim3 grid = grid2D(region.width, region.height, block);

    stampSegmentKernel<<<grid, block>>>(coverage.data(), width, height,
                                        region.x, region.y, region.width, region.height,
                                        from.x, from.y, to.x, to.y, settings.radius, settings.hardness);
    if (singleChannel) {
        compositeMaskStrokeKernel<<<grid, block>>>(base, target, coverage.data(), mask, width, height,
                                                   region.x, region.y, region.width, region.height,
                                                   settings.maskValue, settings.opacity);
    } else {
        compositeStrokeKernel<<<grid, block>>>(base, target, coverage.data(), mask, width, height,
                                               region.x, region.y, region.width, region.height,
                                               settings.color[0], settings.color[1], settings.color[2],
                                               settings.opacity, settings.erase);
    }
    cudaGetLastError();

    dirty = unite(dirty, region);
}

} // namespace Kutil
