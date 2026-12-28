#include "Depth/DepthPaint.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <istream>
#include <ostream>

namespace Kdepth {

namespace {

constexpr float MAX_STEP = 0.35f;           // tam güçte tek vuruşun yaklaştırma / uzaklaştırma miktarı
constexpr float LOOSE_TOLERANCE = 0.45f;    // kenara uyma en düşükken izin verilen renk farkı
constexpr float TIGHT_TOLERANCE = 0.05f;
constexpr int MAX_BLUR_RADIUS = 48;
constexpr std::uint16_t ZERO_OFFSET = 32768;

dim3 grid2D(int width, int height, const dim3& block) {
    return dim3((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
}

__device__ float clamp01(float value) { return fminf(1.0f, fmaxf(0.0f, value)); }

// (2r+1)² ortalama renk: tek pikseldeki gürültü kenar sanılmasın.
__device__ float3 meanColor(const float* rgb, int width, int height, int x, int y, int radius) {
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (int j = -radius; j <= radius; ++j) {
        for (int i = -radius; i <= radius; ++i) {
            const float* pixel = rgb + 3 * (static_cast<size_t>(min(max(y + j, 0), height - 1)) * width + min(max(x + i, 0), width - 1));
            sum.x += pixel[0];
            sum.y += pixel[1];
            sum.z += pixel[2];
        }
    }
    const float scale = 1.0f / ((2 * radius + 1) * (2 * radius + 1));
    return make_float3(sum.x * scale, sum.y * scale, sum.z * scale);
}

// Yuvarlak uçlu parça; kenara uymada yalnızca imlecin altındaki renge benzeyen pikseller kapsanır.
__global__ void stampKernel(float* coverage, const float* rgb, int width, int height,
                            float ax, float ay, float bx, float by, float radius, float hardness, float tolerance) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float px = x + 0.5f, py = y + 0.5f;
    const float dx = bx - ax, dy = by - ay;
    const float lengthSquared = dx * dx + dy * dy;
    const float t = lengthSquared > 1e-6f ? clamp01(((px - ax) * dx + (py - ay) * dy) / lengthSquared) : 0.0f;
    const float cx = ax + dx * t, cy = ay + dy * t;
    const float distance = sqrtf((px - cx) * (px - cx) + (py - cy) * (py - cy));
    if (distance >= radius) return;

    const float inner = radius * hardness;
    const float s = clamp01((radius - distance) / fmaxf(radius - inner, 1.0f));
    float value = s * s * (3.0f - 2.0f * s);
    if (tolerance > 0.0f) {
        const float3 here = meanColor(rgb, width, height, x, y, 1);
        const float3 center = meanColor(rgb, width, height, static_cast<int>(cx), static_cast<int>(cy), 2);
        const float difference = sqrtf(((here.x - center.x) * (here.x - center.x) + (here.y - center.y) * (here.y - center.y) +
                                        (here.z - center.z) * (here.z - center.z)) / 3.0f);
        const float match = clamp01((tolerance - difference) / (tolerance * 0.4f));
        value *= match * match * (3.0f - 2.0f * match);
    }
    float& target = coverage[static_cast<size_t>(y) * width + x];
    target = fmaxf(target, value);
}

__global__ void blurKernel(const float* source, float* target, int width, int height, int radius, bool horizontal) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float sigma = radius * 0.5f;
    float sum = 0.0f, total = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        const float w = expf(-0.5f * i * i / (sigma * sigma));
        const int sx = horizontal ? min(max(x + i, 0), width - 1) : x;
        const int sy = horizontal ? y : min(max(y + i, 0), height - 1);
        sum += w * source[static_cast<size_t>(sy) * width + sx];
        total += w;
    }
    target[static_cast<size_t>(y) * width + x] = sum / total;
}

__global__ void applyKernel(const float* under, const float* weight0, const float* offset0, const float* coverage, const float* blurred,
                            float* weight, float* offset, float* out, int count, int mode, float depth, float strength) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float w0 = weight0[i], p0 = offset0[i];
    const float c = coverage[i] * strength;
    float w = w0, p = p0;
    if (c > 0.0f) {
        switch (static_cast<DepthBrushMode>(mode)) {
            case DepthBrushMode::RAISE:
            case DepthBrushMode::LOWER: {
                const float step = (mode == static_cast<int>(DepthBrushMode::RAISE) ? MAX_STEP : -MAX_STEP) * c;
                const float below = (1.0f - w0) * under[i];
                p = clamp01(clamp01(below + p0) + step) - below;
                break;
            }
            case DepthBrushMode::SET:
            case DepthBrushMode::SMOOTH: {
                const float target = mode == static_cast<int>(DepthBrushMode::SET) ? depth : blurred[i];
                w = w0 + (1.0f - w0) * c;
                p = p0 * (1.0f - c) + target * c;
                break;
            }
            case DepthBrushMode::ERASE:
                w = w0 * (1.0f - c);
                p = p0 * (1.0f - c);
                break;
        }
    }
    weight[i] = w;
    offset[i] = p;
    out[i] = clamp01((1.0f - w) * under[i] + p);
}

__global__ void composeKernel(const float* under, const float* weight, const float* offset, float* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = clamp01((1.0f - weight[i]) * under[i] + offset[i]);
}

} // namespace

// =====================================================================
// SAKLAMA
// =====================================================================

std::shared_ptr<const DepthPaint> DepthPaint::pack(const std::vector<float>& weight, const std::vector<float>& offset,
                                                   int width, int height, const DepthPaint* previous) {
    const int columns = (width + TILE - 1) / TILE;
    const int rows = (height + TILE - 1) / TILE;
    auto paint = std::make_shared<DepthPaint>();
    paint->width = width;
    paint->height = height;
    paint->tiles.resize(static_cast<std::size_t>(columns) * rows);

    bool any = false;
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            auto tile = std::make_shared<Tile>();
            tile->offset.fill(ZERO_OFFSET);
            bool used = false;
            for (int y = row * TILE; y < std::min((row + 1) * TILE, height); ++y) {
                for (int x = column * TILE; x < std::min((column + 1) * TILE, width); ++x) {
                    const std::size_t from = static_cast<std::size_t>(y) * width + x;
                    const std::size_t to = static_cast<std::size_t>(y - row * TILE) * TILE + (x - column * TILE);
                    tile->weight[to] = static_cast<std::uint16_t>(std::lround(std::clamp(weight[from], 0.0f, 1.0f) * 65535.0f));
                    tile->offset[to] = static_cast<std::uint16_t>(ZERO_OFFSET + std::lround(std::clamp(offset[from], -1.0f, 1.0f) * 32767.0f));
                    used = used || tile->weight[to] != 0 || tile->offset[to] != ZERO_OFFSET;
                }
            }
            if (!used) continue;
            any = true;
            const std::size_t index = static_cast<std::size_t>(row) * columns + column;
            const bool same = previous != nullptr && index < previous->tiles.size() && previous->tiles[index] && *previous->tiles[index] == *tile;
            paint->tiles[index] = same ? previous->tiles[index] : std::move(tile);
        }
    }
    if (!any) return nullptr;
    return paint;
}

void DepthPaint::unpack(std::vector<float>& weight, std::vector<float>& offset) const {
    const std::size_t count = static_cast<std::size_t>(width) * height;
    weight.assign(count, 0.0f);
    offset.assign(count, 0.0f);
    const int columns = (width + TILE - 1) / TILE;
    for (std::size_t index = 0; index < tiles.size(); ++index) {
        if (!tiles[index]) continue;
        const int left = static_cast<int>(index % columns) * TILE;
        const int bottom = static_cast<int>(index / columns) * TILE;
        for (int y = bottom; y < std::min(bottom + TILE, height); ++y) {
            for (int x = left; x < std::min(left + TILE, width); ++x) {
                const std::size_t from = static_cast<std::size_t>(y - bottom) * TILE + (x - left);
                const std::size_t to = static_cast<std::size_t>(y) * width + x;
                weight[to] = tiles[index]->weight[from] / 65535.0f;
                offset[to] = (static_cast<int>(tiles[index]->offset[from]) - ZERO_OFFSET) / 32767.0f;
            }
        }
    }
}

bool DepthPaint::save(std::ostream& stream) const {
    for (const auto& tile : tiles) {
        const char used = tile ? 1 : 0;
        stream.write(&used, 1);
        if (!tile) continue;
        stream.write(reinterpret_cast<const char*>(tile->weight.data()), sizeof(tile->weight));
        stream.write(reinterpret_cast<const char*>(tile->offset.data()), sizeof(tile->offset));
    }
    return static_cast<bool>(stream);
}

std::shared_ptr<const DepthPaint> DepthPaint::load(std::istream& stream, int width, int height, bool& valid) {
    auto paint = std::make_shared<DepthPaint>();
    paint->width = width;
    paint->height = height;
    paint->tiles.resize(static_cast<std::size_t>((width + TILE - 1) / TILE) * ((height + TILE - 1) / TILE));
    for (auto& slot : paint->tiles) {
        char used = 0;
        stream.read(&used, 1);
        if (!stream) break;
        if (used == 0) continue;
        auto tile = std::make_shared<Tile>();
        stream.read(reinterpret_cast<char*>(tile->weight.data()), sizeof(tile->weight));
        stream.read(reinterpret_cast<char*>(tile->offset.data()), sizeof(tile->offset));
        slot = std::move(tile);
    }
    valid = static_cast<bool>(stream);
    return valid ? paint : nullptr;
}

// =====================================================================
// VURUŞ
// =====================================================================

void DepthPainter::resize(int newWidth, int newHeight) {
    width = newWidth;
    height = newHeight;
    painted = false;
    active = false;
}

void DepthPainter::setPaint(const DepthPaint* paint) {
    active = false;
    painted = paint != nullptr;
    if (!painted) return;
    std::vector<float> hostWeight, hostOffset;
    paint->unpack(hostWeight, hostOffset);
    weight.resizeDiscard(count());
    offset.resizeDiscard(count());
    weight.copyFromHost(hostWeight.data(), count());
    offset.copyFromHost(hostOffset.data(), count());
}

void DepthPainter::compose(const DepthMap& under, DepthMap& out) const {
    if (!painted) {
        out.copyFrom(under);
        return;
    }
    out.resize(width, height);
    const int total = static_cast<int>(count());
    composeKernel<<<(total + 255) / 256, 256>>>(under.data(), weight.data(), offset.data(), out.data(), total);
    cudaDeviceSynchronize();
}

void DepthPainter::begin(const DepthBrush& newBrush, const DepthMap& under, const DepthMap& current, const float* newRgb) {
    (void)under;
    brush = newBrush;
    rgb = newRgb;
    const std::size_t bytes = count() * sizeof(float);
    if (!painted) {
        weight.resizeDiscard(count());
        offset.resizeDiscard(count());
        cudaMemset(weight.data(), 0, bytes);
        cudaMemset(offset.data(), 0, bytes);
    }
    startWeight.resizeDiscard(count());
    startOffset.resizeDiscard(count());
    startWeight.copyFromDevice(weight.data(), count());
    startOffset.copyFromDevice(offset.data(), count());
    coverage.resizeDiscard(count());
    cudaMemset(coverage.data(), 0, bytes);

    blurred.resizeDiscard(count());
    if (brush.mode == DepthBrushMode::SMOOTH) {
        scratch.resizeDiscard(count());
        const int radius = std::clamp(static_cast<int>(brush.radius * 0.4f), 2, MAX_BLUR_RADIUS);
        const dim3 block(16, 16), grid = grid2D(width, height, block);
        blurKernel<<<grid, block>>>(current.data(), scratch.data(), width, height, radius, true);
        blurKernel<<<grid, block>>>(scratch.data(), blurred.data(), width, height, radius, false);
    }
    active = true;
}

void DepthPainter::stamp(const Kutil::RoiPoint& from, const Kutil::RoiPoint& to) {
    if (!active) return;
    const float snap = std::clamp(brush.edgeSnap, 0.0f, 1.0f);
    const float tolerance = rgb != nullptr && snap > 0.0f ? LOOSE_TOLERANCE * std::pow(TIGHT_TOLERANCE / LOOSE_TOLERANCE, snap) : 0.0f;
    const dim3 block(16, 16);
    stampKernel<<<grid2D(width, height, block), block>>>(coverage.data(), rgb, width, height, from.x, from.y, to.x, to.y,
                                                         std::max(brush.radius, 1.0f), std::clamp(brush.hardness, 0.0f, 1.0f), tolerance);
}

void DepthPainter::apply(const DepthMap& under, DepthMap& out) {
    if (!active) return;
    out.resize(width, height);
    const int total = static_cast<int>(count());
    applyKernel<<<(total + 255) / 256, 256>>>(under.data(), startWeight.data(), startOffset.data(), coverage.data(), blurred.data(),
                                              weight.data(), offset.data(), out.data(), total, static_cast<int>(brush.mode),
                                              std::clamp(brush.depth, 0.0f, 1.0f), std::clamp(brush.strength, 0.0f, 1.0f));
    cudaDeviceSynchronize();
}

std::shared_ptr<const DepthPaint> DepthPainter::end(const DepthPaint* previous) {
    if (!active) return nullptr;
    active = false;
    std::vector<float> hostWeight(count()), hostOffset(count());
    weight.copyToHost(hostWeight.data(), count());
    offset.copyToHost(hostOffset.data(), count());
    std::shared_ptr<const DepthPaint> paint = DepthPaint::pack(hostWeight, hostOffset, width, height, previous);
    setPaint(paint.get());   // saklananla aynı değerler kullanılsın: geri al / yinele ve kayıt birebir
    return paint;
}

} // namespace Kdepth
