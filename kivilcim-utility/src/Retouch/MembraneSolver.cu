#include "Retouch/MembraneSolver.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace Kutil {

namespace {

constexpr int COARSEST_SIDE = 4;
constexpr int FINE_SWEEPS = 20;         // en ince düzeydeki tarama; her kaba düzeyde iki katı
constexpr int MAX_SWEEPS = 160;

dim3 gridOf(int width, int height) { return dim3((width + 15) / 16, (height + 15) / 16); }

__global__ void restrictKernel(const float4* fine, int fineWidth, int fineHeight, float4* coarse, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    float count = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int fx = 2 * x + (i & 1), fy = 2 * y + (i >> 1);
        if (fx >= fineWidth || fy >= fineHeight) continue;
        const float4 value = fine[fx + static_cast<size_t>(fy) * fineWidth];
        if (value.w < 0.5f) continue;
        sum.x += value.x; sum.y += value.y; sum.z += value.z;
        count += 1.0f;
    }
    const float scale = count > 0.0f ? 1.0f / count : 0.0f;
    coarse[x + static_cast<size_t>(y) * width] = make_float4(sum.x * scale, sum.y * scale, sum.z * scale, count > 0.0f ? 1.0f : 0.0f);
}

// Bilinmeyenlerin ilk tahmini kaba düzeyin çözümüdür (iki doğrusal).
__global__ void prolongKernel(const float4* coarse, int coarseWidth, int coarseHeight, float4* fine, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float4& target = fine[x + static_cast<size_t>(y) * width];
    if (target.w >= 0.5f) return;
    const float fx = (x + 0.5f) * 0.5f - 0.5f, fy = (y + 0.5f) * 0.5f - 0.5f;
    const int left = static_cast<int>(floorf(fx)), top = static_cast<int>(floorf(fy));
    const float tx = fx - left, ty = fy - top;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (int i = 0; i < 4; ++i) {
        const int cx = min(max(left + (i & 1), 0), coarseWidth - 1), cy = min(max(top + (i >> 1), 0), coarseHeight - 1);
        const float4 value = coarse[cx + static_cast<size_t>(cy) * coarseWidth];
        const float weight = ((i & 1) ? tx : 1.0f - tx) * ((i >> 1) ? ty : 1.0f - ty);
        sum.x += value.x * weight; sum.y += value.y * weight; sum.z += value.z * weight;
    }
    target = make_float4(sum.x, sum.y, sum.z, 0.0f);
}

// Dama sırasıyla yerinde ortalama (kırmızı / siyah). Görüntü kenarında komşu yoktur.
__global__ void sweepKernel(float4* field, int width, int height, int parity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height || ((x + y) & 1) != parity) return;
    const size_t index = x + static_cast<size_t>(y) * width;
    if (field[index].w >= 0.5f) return;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    float count = 0.0f;
    const auto add = [&](size_t at) {
        const float4 value = field[at];
        sum.x += value.x; sum.y += value.y; sum.z += value.z;
        count += 1.0f;
    };
    if (x > 0) add(index - 1);
    if (x < width - 1) add(index + 1);
    if (y > 0) add(index - width);
    if (y < height - 1) add(index + width);
    if (count > 0.0f) field[index] = make_float4(sum.x / count, sum.y / count, sum.z / count, 0.0f);
}

} // namespace

void MembraneSolver::solve(float* field, int width, int height) {
    if (field == nullptr || width <= 0 || height <= 0) return;
    const dim3 block(16, 16);

    std::size_t depth = 0;
    const float4* fine = reinterpret_cast<const float4*>(field);
    for (int w = width, h = height; std::max(w, h) > COARSEST_SIDE; ++depth) {
        const int nextWidth = (w + 1) / 2, nextHeight = (h + 1) / 2;
        if (levels.size() <= depth) levels.emplace_back();
        Level& level = levels[depth];
        level.width = nextWidth;
        level.height = nextHeight;
        level.values.resizeDiscard(static_cast<std::size_t>(nextWidth) * nextHeight * 4);
        float4* coarse = reinterpret_cast<float4*>(level.values.data());
        restrictKernel<<<gridOf(nextWidth, nextHeight), block>>>(fine, w, h, coarse, nextWidth, nextHeight);
        fine = coarse;
        w = nextWidth;
        h = nextHeight;
    }

    for (int i = static_cast<int>(depth) - 1; i >= -1; --i) {
        float4* target = i >= 0 ? reinterpret_cast<float4*>(levels[i].values.data()) : reinterpret_cast<float4*>(field);
        const int w = i >= 0 ? levels[i].width : width, h = i >= 0 ? levels[i].height : height;
        if (i + 1 < static_cast<int>(depth)) {
            const Level& coarse = levels[i + 1];
            prolongKernel<<<gridOf(w, h), block>>>(reinterpret_cast<const float4*>(coarse.values.data()), coarse.width, coarse.height, target, w, h);
        }
        const int sweeps = std::min(MAX_SWEEPS, FINE_SWEEPS << std::min(i + 1, 6));
        for (int sweep = 0; sweep < sweeps; ++sweep) {
            sweepKernel<<<gridOf(w, h), block>>>(target, w, h, 0);
            sweepKernel<<<gridOf(w, h), block>>>(target, w, h, 1);
        }
    }
    Kivilcim::Core::Cuda::throwIfFailed(cudaDeviceSynchronize(), "MembraneSolver");
}

} // namespace Kutil
