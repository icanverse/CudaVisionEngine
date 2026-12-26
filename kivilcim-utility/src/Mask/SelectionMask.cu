#include "Mask/SelectionMask.h"
#include "MaskMath.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace Kutil {

namespace {

constexpr int BLUR_PASSES = 3;      // üç kutu ≈ Gauss
constexpr int EDGE_THRESHOLD = 128;
constexpr int ANTS_DASH = 4;        // yürüyen karınca çizgisi uzunluğu (kaplama pikseli)

// ------------------------------------------------------------- kerneller

// Şeklin kapsamasını mevcut maskeyle birleştirir. Şekil sınırının dışında kapsama 0'dır;
// "yeni" ve "kesişim" bu yüzden tüm görüntüde çalışır.
__global__ void rasterizeShapeKernel(unsigned char* mask, int width, int height,
                                     const float* xy, int pointCount,
                                     int boundsLeft, int boundsTop, int boundsRight, int boundsBottom,
                                     int operation, bool flipRows) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int imageRow = flipRows ? height - 1 - y : y;
    const bool inBounds = x >= boundsLeft && x < boundsRight && imageRow >= boundsTop && imageRow < boundsBottom;
    const int coverage = inBounds ? MaskMath::pixelCoverage(xy, pointCount, x, imageRow) : 0;

    if (coverage == 0 &&
        (operation == MaskMath::OPERATION_ADD || operation == MaskMath::OPERATION_SUBTRACT)) {
        return;   // değişiklik yok
    }

    const int index = x + y * width;
    mask[index] = MaskMath::combine(mask[index], coverage, operation);
}

// Piksel şekli: maske pikseli şeklin kendi eksenlerine (u, v) taşınır ve iki doğrusal okunur.
__global__ void rasterizePixelsKernel(unsigned char* mask, int width, int height, const unsigned char* coverage,
                                      int sourceWidth, int sourceHeight, float2 origin, float2 rowU, float2 rowV,
                                      int operation, bool flipRows) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float px = x + 0.5f - origin.x, py = (flipRows ? height - 1 - y : y) + 0.5f - origin.y;
    const float u = rowU.x * px + rowU.y * py, v = rowV.x * px + rowV.y * py;
    int value = 0;
    if (u >= 0.0f && v >= 0.0f && u <= 1.0f && v <= 1.0f) {
        const float fx = u * sourceWidth - 0.5f, fy = v * sourceHeight - 0.5f;
        const int left = static_cast<int>(floorf(fx)), top = static_cast<int>(floorf(fy));
        const float tx = fx - left, ty = fy - top;
        float sum = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int sx = min(max(left + (i & 1), 0), sourceWidth - 1), sy = min(max(top + (i >> 1), 0), sourceHeight - 1);
            sum += coverage[sx + static_cast<size_t>(sy) * sourceWidth] * ((i & 1) ? tx : 1.0f - tx) * ((i >> 1) ? ty : 1.0f - ty);
        }
        value = static_cast<int>(sum + 0.5f);
    }
    if (value == 0 && (operation == MaskMath::OPERATION_ADD || operation == MaskMath::OPERATION_SUBTRACT)) return;
    const size_t index = x + static_cast<size_t>(y) * width;
    mask[index] = MaskMath::combine(mask[index], value, operation);
}

__global__ void blurRowsKernel(const unsigned char* source, unsigned char* target, int width, int height, int radius) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) return;
    MaskMath::boxBlurLine(source + static_cast<size_t>(row) * width, target + static_cast<size_t>(row) * width,
                          width, 1, radius);
}

__global__ void blurColumnsKernel(const unsigned char* source, unsigned char* target, int width, int height, int radius) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= width) return;
    MaskMath::boxBlurLine(source + column, target + column, height, width, radius);
}

// Seçim kaplaması: dışarısı koyulaşır (yumuşatılmış maskeye göre), sert maskenin
// kenarında siyah-beyaz kesikli çizgi (yürüyen karıncalar) çizilir.
__global__ void overlayKernel(float* rgba, int overlayWidth, int overlayHeight,
                              const unsigned char* soft, const unsigned char* hard, int width, int height,
                              int antsPhase, float dimOpacity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= overlayWidth || y >= overlayHeight) return;

    const int maskX = min(width - 1, static_cast<int>((x + 0.5f) * width / overlayWidth));
    const int maskY = min(height - 1, static_cast<int>((y + 0.5f) * height / overlayHeight));
    const int stepX = max(1, width / overlayWidth);
    const int stepY = max(1, height / overlayHeight);

    const bool inside = hard[maskX + maskY * width] >= EDGE_THRESHOLD;
    const bool rightInside = hard[min(maskX + stepX, width - 1) + maskY * width] >= EDGE_THRESHOLD;
    const bool upInside = hard[maskX + min(maskY + stepY, height - 1) * width] >= EDGE_THRESHOLD;
    const bool leftInside = hard[max(maskX - stepX, 0) + maskY * width] >= EDGE_THRESHOLD;
    const bool downInside = hard[maskX + max(maskY - stepY, 0) * width] >= EDGE_THRESHOLD;
    const bool edge = inside && (!rightInside || !upInside || !leftInside || !downInside);

    float* pixel = rgba + 4 * (static_cast<size_t>(x) + static_cast<size_t>(y) * overlayWidth);
    if (edge) {
        const bool light = (((x + y + antsPhase) / ANTS_DASH) & 1) != 0;
        const float value = light ? 255.0f : 24.0f;
        pixel[0] = value;
        pixel[1] = value;
        pixel[2] = value;
        pixel[3] = 255.0f;
        return;
    }

    const float selected = soft[maskX + maskY * width] / 255.0f;
    pixel[0] = 0.0f;
    pixel[1] = 0.0f;
    pixel[2] = 0.0f;
    pixel[3] = (1.0f - selected) * dimOpacity * 255.0f;
}

dim3 grid2D(int width, int height, const dim3& block) {
    return dim3((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
}

int toOperationCode(SelectionOperation operation) {
    switch (operation) {
        case SelectionOperation::ADD:       return MaskMath::OPERATION_ADD;
        case SelectionOperation::SUBTRACT:  return MaskMath::OPERATION_SUBTRACT;
        case SelectionOperation::INTERSECT: return MaskMath::OPERATION_INTERSECT;
        default:                            return MaskMath::OPERATION_REPLACE;
    }
}

} // namespace

void SelectionMask::resize(int newWidth, int newHeight) {
    if (newWidth == width && newHeight == height && !hardMask.empty()) return;

    width = std::max(newWidth, 0);
    height = std::max(newHeight, 0);
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);

    hardMask.resizeDiscard(count);
    softMask.resizeDiscard(count);
    scratch.resizeDiscard(count);
    if (count > 0) {
        hardMask.zero();
        softMask.zero();
    }

    hasShapes = false;
    appliedFeather = -1.0f;
    shapesSignature = 0;
    boundsRect = {};
}

void SelectionMask::release() {
    hardMask.reset();
    softMask.reset();
    scratch.reset();
    points.reset();
    width = 0;
    height = 0;
    hasShapes = false;
    appliedFeather = -1.0f;
    shapesSignature = 0;
    boundsRect = {};
}

const unsigned char* SelectionMask::data() const noexcept {
    return hasShapes ? softMask.data() : nullptr;
}

const unsigned char* SelectionMask::hardData() const noexcept {
    return hasShapes ? hardMask.data() : nullptr;
}

bool SelectionMask::update(const std::vector<SelectionShape>& shapes, float featherRadius, bool flipRows) {
    if (width <= 0 || height <= 0) return false;

    const bool anyValid = std::any_of(shapes.begin(), shapes.end(),
                                      [](const SelectionShape& shape) { return shape.isValid(); });
    if (!anyValid) {
        if (!hasShapes) return false;
        hasShapes = false;
        shapesSignature = 0;
        appliedFeather = -1.0f;
        boundsRect = {};
        return true;
    }

    featherRadius = std::max(featherRadius, 0.0f);
    const std::uint64_t signature = selectionSignature(shapes) ^ (flipRows ? 0x9E3779B97F4A7C15ULL : 0ULL);

    bool changed = false;
    if (!hasShapes || signature != shapesSignature) {
        rasterize(shapes, flipRows);
        shapesSignature = signature;
        hasShapes = true;
        appliedFeather = -1.0f;
        changed = true;
    }

    if (featherRadius != appliedFeather) {
        feather(featherRadius);
        appliedFeather = featherRadius;
        changed = true;
    }

    if (changed) {
        float left = 0.0f;
        float top = 0.0f;
        float right = 0.0f;
        float bottom = 0.0f;
        if (selectionBounds(shapes, left, top, right, bottom)) {
            const int margin = static_cast<int>(std::ceil(featherRadius));
            const int pixelLeft = static_cast<int>(std::floor(left * width));
            const int pixelTop = static_cast<int>(std::floor(top * height));
            const int pixelRight = static_cast<int>(std::ceil(right * width));
            const int pixelBottom = static_cast<int>(std::ceil(bottom * height));
            boundsRect = RoiRect{pixelLeft, pixelTop, pixelRight - pixelLeft, pixelBottom - pixelTop}
                             .expanded(margin)
                             .clampTo(width, height);
        } else {
            boundsRect = {};
        }
    }
    return changed;
}

void SelectionMask::rasterize(const std::vector<SelectionShape>& shapes, bool flipRows) {
    hardMask.zero();

    const dim3 block(16, 16);
    const dim3 grid = grid2D(width, height, block);
    std::vector<float> pixelPoints;

    for (const SelectionShape& shape : shapes) {
        if (!shape.isValid()) continue;

        if (shape.raster != nullptr && shape.points.size() == 4) {
            const SelectionRaster& raster = *shape.raster;
            const float2 origin = {shape.points[0].x * width, shape.points[0].y * height};
            const float2 u = {shape.points[1].x * width - origin.x, shape.points[1].y * height - origin.y};
            const float2 v = {shape.points[3].x * width - origin.x, shape.points[3].y * height - origin.y};
            const float determinant = u.x * v.y - u.y * v.x;
            if (std::fabs(determinant) < 1e-6f) continue;
            Kivilcim::Core::Cuda::CudaBuffer<unsigned char> pixels(raster.coverage.size());
            pixels.copyFromHost(raster.coverage.data(), raster.coverage.size());
            rasterizePixelsKernel<<<grid, block>>>(hardMask.data(), width, height, pixels.data(), raster.width, raster.height, origin,
                                                   float2{v.y / determinant, -v.x / determinant}, float2{-u.y / determinant, u.x / determinant},
                                                   toOperationCode(shape.operation), flipRows);
            cudaDeviceSynchronize();    // geçici tampon bırakılmadan
            continue;
        }

        // Normalize → maske pikseli; şeklin piksel sınırı çekirdeği kısaltır.
        pixelPoints.resize(shape.points.size() * 2);
        float minX = 1e30f;
        float minY = 1e30f;
        float maxX = -1e30f;
        float maxY = -1e30f;
        for (std::size_t i = 0; i < shape.points.size(); ++i) {
            const float px = shape.points[i].x * static_cast<float>(width);
            const float py = shape.points[i].y * static_cast<float>(height);
            pixelPoints[2 * i] = px;
            pixelPoints[2 * i + 1] = py;
            minX = std::min(minX, px);
            minY = std::min(minY, py);
            maxX = std::max(maxX, px);
            maxY = std::max(maxY, py);
        }

        if (points.size() < pixelPoints.size()) points.resizeDiscard(pixelPoints.size());
        points.copyFromHost(pixelPoints.data(), pixelPoints.size());

        const int boundsLeft = std::max(0, static_cast<int>(std::floor(minX)));
        const int boundsTop = std::max(0, static_cast<int>(std::floor(minY)));
        const int boundsRight = std::min(width, static_cast<int>(std::ceil(maxX)) + 1);
        const int boundsBottom = std::min(height, static_cast<int>(std::ceil(maxY)) + 1);

        rasterizeShapeKernel<<<grid, block>>>(
            hardMask.data(), width, height, points.data(), static_cast<int>(shape.points.size()),
            boundsLeft, boundsTop, boundsRight, boundsBottom, toOperationCode(shape.operation), flipRows
        );
    }
    cudaGetLastError();
}

void SelectionMask::feather(float radius) {
    const std::size_t bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    cudaMemcpy(softMask.data(), hardMask.data(), bytes, cudaMemcpyDeviceToDevice);

    const int boxRadius = MaskMath::boxRadiusForFeather(radius);
    if (boxRadius <= 0) return;

    const int threads = 128;
    for (int pass = 0; pass < BLUR_PASSES; ++pass) {
        blurRowsKernel<<<(height + threads - 1) / threads, threads>>>(softMask.data(), scratch.data(), width, height, boxRadius);
        blurColumnsKernel<<<(width + threads - 1) / threads, threads>>>(scratch.data(), softMask.data(), width, height, boxRadius);
    }
    cudaGetLastError();
}

void SelectionMask::renderOverlay(float* d_rgba, int overlayWidth, int overlayHeight,
                                  int antsPhase, float dimOpacity) const {
    if (!hasShapes || d_rgba == nullptr || overlayWidth <= 0 || overlayHeight <= 0) return;

    const dim3 block(16, 16);
    overlayKernel<<<grid2D(overlayWidth, overlayHeight, block), block>>>(
        d_rgba, overlayWidth, overlayHeight, softMask.data(), hardMask.data(), width, height, antsPhase, dimOpacity
    );
    cudaGetLastError();
}

} // namespace Kutil
