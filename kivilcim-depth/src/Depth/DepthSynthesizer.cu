#include "Depth/DepthSynthesizer.h"
#include "Depth/DepthPalette.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace Kdepth {

namespace {

constexpr int COARSEST_SIDE = 48;
constexpr int COARSE_ITERATIONS = 400;
constexpr int FINE_ITERATIONS = 90;
constexpr int INTERACTIVE_COARSE_ITERATIONS = 160;
constexpr int INTERACTIVE_FINEST_ITERATIONS = 16;   // ince seviye kaba çözümden başlar; kısıt çevresi toparlanır

// Kaba seviye = kısıtlı ince piksellerin ortalaması (2×2). Kısıtsız hücre 0 / maskesiz.
__global__ void restrictLevel(const float* fineDelta, const unsigned char* fineMask, int fineWidth, int fineHeight,
                              float* coarseDelta, unsigned char* coarseMask, int coarseWidth, int coarseHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= coarseWidth || y >= coarseHeight) return;

    float sum = 0.0f;
    int count = 0;
    for (int oy = 0; oy < 2; ++oy) {
        for (int ox = 0; ox < 2; ++ox) {
            const int fx = x * 2 + ox;
            const int fy = y * 2 + oy;
            if (fx >= fineWidth || fy >= fineHeight) continue;
            const int fineIndex = fx + fy * fineWidth;
            if (fineMask[fineIndex]) {
                sum += fineDelta[fineIndex];
                ++count;
            }
        }
    }
    const int index = x + y * coarseWidth;
    coarseDelta[index] = count > 0 ? sum / static_cast<float>(count) : 0.0f;
    coarseMask[index] = count > 0 ? 1 : 0;
}

// ------------------------------------------------------------- kerneller

// Kısıtsız piksel = 4 komşunun ortalaması (kenarlarda Neumann: komşu kendisi).
__global__ void jacobiStep(const float* current, float* next, const unsigned char* mask, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int index = x + y * width;
    if (mask[index]) {
        next[index] = current[index];
        return;
    }

    const float left = current[max(x - 1, 0) + y * width];
    const float right = current[min(x + 1, width - 1) + y * width];
    const float down = current[x + max(y - 1, 0) * width];
    const float up = current[x + min(y + 1, height - 1) * width];
    next[index] = 0.25f * (left + right + down + up);
}

// Kaba seviyenin çözümünü ince seviyeye başlangıç olarak taşır (çift doğrusal).
// Kısıtlı pikseller kendi değerini korur.
__global__ void upsampleInitialGuess(const float* coarse, int coarseWidth, int coarseHeight,
                                     float* fine, const unsigned char* fineMask, int fineWidth, int fineHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= fineWidth || y >= fineHeight) return;

    const int index = x + y * fineWidth;
    if (fineMask[index]) return;

    const float u = (x + 0.5f) * coarseWidth / fineWidth - 0.5f;
    const float v = (y + 0.5f) * coarseHeight / fineHeight - 0.5f;
    const int x0 = min(max(static_cast<int>(floorf(u)), 0), coarseWidth - 1);
    const int y0 = min(max(static_cast<int>(floorf(v)), 0), coarseHeight - 1);
    const int x1 = min(x0 + 1, coarseWidth - 1);
    const int y1 = min(y0 + 1, coarseHeight - 1);
    const float fx = fminf(fmaxf(u - x0, 0.0f), 1.0f);
    const float fy = fminf(fmaxf(v - y0, 0.0f), 1.0f);

    const float top = coarse[x0 + y0 * coarseWidth] * (1.0f - fx) + coarse[x1 + y0 * coarseWidth] * fx;
    const float bottom = coarse[x0 + y1 * coarseWidth] * (1.0f - fx) + coarse[x1 + y1 * coarseWidth] * fx;
    fine[index] = top * (1.0f - fy) + bottom * fy;
}

__global__ void applyDelta(const float* base, const float* delta, float* out, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    out[index] = fminf(1.0f, fmaxf(0.0f, base[index] + delta[index]));
}

__global__ void colorizeDepth(const float* depth, float* rgb, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const DepthColor color = depthToColor(depth[index]);
    rgb[index * 3] = color.red;
    rgb[index * 3 + 1] = color.green;
    rgb[index * 3 + 2] = color.blue;
}

dim3 grid2D(int width, int height, const dim3& block) {
    return dim3((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
}

// ------------------------------------------------------------- CPU rasterleştirme

void setConstraint(std::vector<float>& delta, std::vector<unsigned char>& mask,
                   const std::vector<float>& base, int width, int height, int x, int y, float target) {
    if (x < 0 || y < 0 || x >= width || y >= height) return;
    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    delta[index] = target - base[index];
    mask[index] = 1;
}

void rasterizeSegment(std::vector<float>& delta, std::vector<unsigned char>& mask, const std::vector<float>& base,
                      int width, int height, const Kutil::RoiPoint& a, const Kutil::RoiPoint& b, float target) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const int steps = std::max(1, static_cast<int>(std::ceil(std::max(std::fabs(dx), std::fabs(dy)))));
    for (int s = 0; s <= steps; ++s) {
        const float t = static_cast<float>(s) / static_cast<float>(steps);
        setConstraint(delta, mask, base, width, height,
                      static_cast<int>(std::lround(a.x + dx * t)),
                      static_cast<int>(std::lround(a.y + dy * t)), target);
    }
}

// Alan, tarama satırıyla doldurulur: her satırda kenar kesişimleri bulunur ve aralar
// boyanır (O(satır × kenar + alan)). Eskiden her piksel için çokgen testi yapılıyordu.
void rasterizeRegion(std::vector<float>& delta, std::vector<unsigned char>& mask, const std::vector<float>& base,
                     int width, int height, const DepthRegion& region) {
    if (!region.polygon.isValid()) return;

    const std::vector<Kutil::RoiPoint>& points = region.polygon.getPoints();
    const Kutil::RoiRect bounds = region.polygon.getBounds().clampTo(width, height);
    const float gx = region.gradientEnd.x - region.gradientStart.x;
    const float gy = region.gradientEnd.y - region.gradientStart.y;
    const float gradientLengthSquared = gx * gx + gy * gy;
    const bool gradient = region.fillMode == RegionFillMode::GRADIENT && gradientLengthSquared > 1e-6f;

    std::vector<float> crossings;
    for (int y = bounds.y; y < bounds.bottom(); ++y) {
        const float py = y + 0.5f;
        crossings.clear();
        for (std::size_t i = 0, j = points.size() - 1; i < points.size(); j = i++) {
            const Kutil::RoiPoint& p = points[i];
            const Kutil::RoiPoint& q = points[j];
            if ((p.y > py) != (q.y > py)) crossings.push_back((q.x - p.x) * (py - p.y) / (q.y - p.y) + p.x);
        }
        std::sort(crossings.begin(), crossings.end());

        for (std::size_t k = 0; k + 1 < crossings.size(); k += 2) {
            // Piksel merkezi (x + 0.5) [giriş, çıkış) aralığındaysa içeridedir (RoiPolygon::contains ile aynı).
            const int first = std::max(bounds.x, static_cast<int>(std::ceil(crossings[k] - 0.5f)));
            const int last = std::min(bounds.right() - 1, static_cast<int>(std::ceil(crossings[k + 1] - 0.5f)) - 1);
            for (int x = first; x <= last; ++x) {
                float target = region.depthA;
                if (gradient) {
                    float t = ((x + 0.5f - region.gradientStart.x) * gx + (py - region.gradientStart.y) * gy) / gradientLengthSquared;
                    t = std::clamp(t, 0.0f, 1.0f);
                    target = region.depthA + (region.depthB - region.depthA) * t;
                }
                setConstraint(delta, mask, base, width, height, x, y, target);
            }
        }
    }
}

} // namespace

void DepthSynthesizer::synthesize(const DepthMap& base, const std::vector<float>& baseHost,
                                  const std::vector<IsoContour>& contours,
                                  const std::vector<DepthRegion>& regions,
                                  const SynthesisSettings& settings,
                                  DepthMap& outDepth) {
    const int width = base.getWidth();
    const int height = base.getHeight();
    if (base.empty() || baseHost.size() < base.pixelCount()) return;

    // --- 1. Kısıtlar (CPU, yalnızca en ince seviye; kapasite korunur) ---
    const std::size_t pixelCount = base.pixelCount();
    hostDelta.assign(pixelCount, 0.0f);
    hostMask.assign(pixelCount, 0);

    if (settings.anchorBorders) {
        for (int x = 0; x < width; ++x) {
            setConstraint(hostDelta, hostMask, baseHost, width, height, x, 0, settings.borderDepth);
            setConstraint(hostDelta, hostMask, baseHost, width, height, x, height - 1, settings.borderDepth);
        }
        for (int y = 0; y < height; ++y) {
            setConstraint(hostDelta, hostMask, baseHost, width, height, 0, y, settings.borderDepth);
            setConstraint(hostDelta, hostMask, baseHost, width, height, width - 1, y, settings.borderDepth);
        }
    }

    bool hasConstraint = settings.anchorBorders;
    for (const IsoContour& contour : contours) {
        const std::size_t count = contour.points.size();
        if (count == 0) continue;
        hasConstraint = true;
        if (count == 1) {
            rasterizeSegment(hostDelta, hostMask, baseHost, width, height, contour.points[0], contour.points[0], contour.level);
        }
        for (std::size_t i = 1; i < count; ++i) {
            rasterizeSegment(hostDelta, hostMask, baseHost, width, height, contour.points[i - 1], contour.points[i], contour.level);
        }
        if (contour.closed && count > 2) {
            rasterizeSegment(hostDelta, hostMask, baseHost, width, height, contour.points.back(), contour.points.front(), contour.level);
        }
    }

    // Alanlar hatların üstüne yazılır (alan içi tamamen sabitlenir).
    for (const DepthRegion& region : regions) {
        if (region.polygon.isValid()) hasConstraint = true;
        rasterizeRegion(hostDelta, hostMask, baseHost, width, height, region);
    }

    outDepth.resize(width, height);
    if (!hasConstraint) {
        outDepth.copyFrom(base);
        return;
    }

    // --- 2. Piramit boyutları; seviyeler ve GPU tamponları korunur ---
    std::size_t levelCount = 1;
    for (int w = width, h = height; std::max(w, h) > COARSEST_SIDE; ++levelCount) {
        w = std::max(1, (w + 1) / 2);
        h = std::max(1, (h + 1) / 2);
    }
    levels.resize(levelCount);
    for (std::size_t l = 0; l < levelCount; ++l) {
        Level& level = levels[l];
        level.width = l == 0 ? width : std::max(1, (levels[l - 1].width + 1) / 2);
        level.height = l == 0 ? height : std::max(1, (levels[l - 1].height + 1) / 2);
        const std::size_t count = static_cast<std::size_t>(level.width) * level.height;
        level.delta.resizeDiscard(count);     // boyut aynıysa yeniden ayrılmaz
        level.scratch.resizeDiscard(count);
        level.mask.resizeDiscard(count);
    }

    // --- 3. En ince seviye yüklenir, kaba seviyeler GPU'da indirgenir ---
    levels[0].delta.copyFromHost(hostDelta.data(), pixelCount);
    levels[0].mask.copyFromHost(hostMask.data(), pixelCount);

    const dim3 block(16, 16);
    for (std::size_t l = 1; l < levelCount; ++l) {
        const Level& fine = levels[l - 1];
        Level& coarse = levels[l];
        restrictLevel<<<grid2D(coarse.width, coarse.height, block), block>>>(
            fine.delta.data(), fine.mask.data(), fine.width, fine.height,
            coarse.delta.data(), coarse.mask.data(), coarse.width, coarse.height);
    }

    // --- 4. Kabadan inceye Jacobi ---
    const int coarseIterations = settings.interactive ? INTERACTIVE_COARSE_ITERATIONS : COARSE_ITERATIONS;
    for (int l = static_cast<int>(levelCount) - 1; l >= 0; --l) {
        Level& level = levels[l];
        const dim3 grid = grid2D(level.width, level.height, block);

        if (l < static_cast<int>(levelCount) - 1) {
            const Level& coarse = levels[l + 1];
            upsampleInitialGuess<<<grid, block>>>(coarse.delta.data(), coarse.width, coarse.height,
                                                  level.delta.data(), level.mask.data(), level.width, level.height);
        }

        int iterations = FINE_ITERATIONS;
        if (l == static_cast<int>(levelCount) - 1) iterations = coarseIterations;
        else if (l == 0 && settings.interactive) iterations = INTERACTIVE_FINEST_ITERATIONS;

        float* current = level.delta.data();
        float* next = level.scratch.data();
        for (int i = 0; i < iterations; ++i) {
            jacobiStep<<<grid, block>>>(current, next, level.mask.data(), level.width, level.height);
            std::swap(current, next);
        }
        if (current != level.delta.data()) {
            cudaMemcpy(level.delta.data(), current,
                       static_cast<std::size_t>(level.width) * level.height * sizeof(float), cudaMemcpyDeviceToDevice);
        }
    }

    // --- 5. Sonuç = taban + Δ ---
    const int count = static_cast<int>(pixelCount);
    applyDelta<<<(count + 255) / 256, 256>>>(base.data(), levels.front().delta.data(), outDepth.data(), count);
    cudaDeviceSynchronize();
}

void DepthSynthesizer::colorize(const DepthMap& depth, float* d_rgbOut) {
    if (depth.empty() || d_rgbOut == nullptr) return;
    const int count = static_cast<int>(depth.pixelCount());
    colorizeDepth<<<(count + 255) / 256, 256>>>(depth.data(), d_rgbOut, count);
    cudaDeviceSynchronize();
}

} // namespace Kdepth
