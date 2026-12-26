#include "Paint/BrushStroke.h"
#include "PaintMath.cuh"
#include "../Transform/TransformMath.cuh"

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
                                      float red, float green, float blue, float opacity, bool erase,
                                      const unsigned char* clone, int cloneX, int cloneY) {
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
    if (clone != nullptr) {
        const int sx = x + cloneX, sy = y + cloneY;
        if (sx < 0 || sy < 0 || sx >= width || sy >= height) return;
        const unsigned char* sample = clone + 4 * (sx + static_cast<size_t>(height - 1 - sy) * width);
        const float color[3] = {sample[0] / 255.0f, sample[1] / 255.0f, sample[2] / 255.0f};
        PaintMath::paintOver(source, destination, color, amount * sample[3] / 255.0f);
    } else if (erase) {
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

// Dönüştürülmüş katman: katman pikselinin tuvaldeki yerinden kapsama ve seçim okunur (iki doğrusal).
__device__ float canvasSample(const unsigned char* values, int width, int height, float x, float y) {
    const float fx = x * width - 0.5f, fy = y * height - 0.5f;
    const int left = static_cast<int>(floorf(fx)), top = static_cast<int>(floorf(fy));
    const float tx = fx - left, ty = fy - top;
    float sum = 0.0f;
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            const int px = min(max(left + column, 0), width - 1), py = min(max(top + row, 0), height - 1);
            sum += values[px + static_cast<size_t>(height - 1 - py) * width] * (column ? tx : 1.0f - tx) * (row ? ty : 1.0f - ty);
        }
    }
    return sum * (1.0f / 255.0f);
}

__global__ void compositeMappedKernel(const unsigned char* base, unsigned char* target, const unsigned char* coverage,
                                      const unsigned char* mask, int width, int height, int regionLeft, int regionTop,
                                      int regionWidth, int regionHeight, const TransformMath::Step* steps, int stepCount,
                                      float red, float green, float blue, float opacity, bool erase, bool singleChannel, float value) {
    const int localX = blockIdx.x * blockDim.x + threadIdx.x;
    const int localY = blockIdx.y * blockDim.y + threadIdx.y;
    if (localX >= regionWidth || localY >= regionHeight) return;
    const int x = regionLeft + localX, y = regionTop + localY;
    float cx = (x + 0.5f) / width, cy = (y + 0.5f) / height;
    TransformMath::applySteps(steps, stepCount, cx, cy);
    if (cx < 0.0f || cy < 0.0f || cx > 1.0f || cy > 1.0f) return;

    float amount = canvasSample(coverage, width, height, cx, cy) * opacity;
    if (amount <= 0.0f) return;
    if (mask != nullptr) amount *= canvasSample(mask, width, height, cx, cy);
    if (amount <= 0.0f) return;

    const size_t index = x + static_cast<size_t>(height - 1 - y) * width;
    if (singleChannel) {
        target[index] = static_cast<unsigned char>(base[index] + (value * 255.0f - base[index]) * amount + 0.5f);
    } else if (erase) {
        PaintMath::eraseOver(base + 4 * index, target + 4 * index, amount);
    } else {
        const float color[3] = {red, green, blue};
        PaintMath::paintOver(base + 4 * index, target + 4 * index, color, amount);
    }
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
    pending = {};
    transform = {};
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

void BrushStroke::setTransform(const TransformChain& chain) {
    transform = chain;
    const std::vector<float> values = chain.packed();
    if (values.empty()) return;
    if (transformSteps.size() != values.size()) transformSteps.resizeDiscard(values.size());
    transformSteps.copyFromHost(values.data(), values.size());
}

void BrushStroke::flush() {
    if (!active || transform.isIdentity() || pending.empty()) return;
    RoiRect region{0, 0, width, height};
    if (transform.isAffine()) {   // değişen tuval bölgesinin katmandaki sınırı; bükmede bütün katman taranır
        float left = 1.0e30f, top = 1.0e30f, right = -1.0e30f, bottom = -1.0e30f;
        for (int corner = 0; corner < 4; ++corner) {
            const RoiPoint p = transform.unmap({static_cast<float>(corner & 1 ? pending.right() : pending.x) / width,
                                                static_cast<float>(corner & 2 ? pending.bottom() : pending.y) / height});
            left = std::min(left, p.x * width);
            right = std::max(right, p.x * width);
            top = std::min(top, p.y * height);
            bottom = std::max(bottom, p.y * height);
        }
        const auto bounded = [](float value, int limit) { return static_cast<int>(std::clamp(value, -4.0f, limit + 4.0f)); };
        const int x0 = bounded(left - 2.0f, width), y0 = bounded(top - 2.0f, height);
        region = RoiRect{x0, y0, bounded(right + 3.0f, width) - x0, bounded(bottom + 3.0f, height) - y0}.clampTo(width, height);
    }
    pending = {};
    if (region.empty()) return;
    const dim3 block(16, 16);
    compositeMappedKernel<<<grid2D(region.width, region.height, block), block>>>(
        base, target, coverage.data(), mask, width, height, region.x, region.y, region.width, region.height,
        reinterpret_cast<const TransformMath::Step*>(transformSteps.data()), transform.stepCount(), settings.color[0],
        settings.color[1], settings.color[2], settings.opacity, settings.erase, singleChannel, settings.maskValue);
    cudaGetLastError();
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
    transformSteps.reset();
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
    if (!transform.isIdentity()) {
        pending = unite(pending, region);
        dirty = unite(dirty, region);
        cudaGetLastError();
        return;
    }
    if (singleChannel) {
        compositeMaskStrokeKernel<<<grid, block>>>(base, target, coverage.data(), mask, width, height,
                                                   region.x, region.y, region.width, region.height,
                                                   settings.maskValue, settings.opacity);
    } else {
        compositeStrokeKernel<<<grid, block>>>(base, target, coverage.data(), mask, width, height,
                                               region.x, region.y, region.width, region.height,
                                               settings.color[0], settings.color[1], settings.color[2],
                                               settings.opacity, settings.erase, settings.cloneSource,
                                               settings.cloneX, settings.cloneY);
    }
    cudaGetLastError();

    dirty = unite(dirty, region);
}

} // namespace Kutil
