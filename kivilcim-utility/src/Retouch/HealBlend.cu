#include "Retouch/HealBlend.h"

#include "../Paint/PaintMath.cuh"

#include <cuda_runtime.h>

namespace Kutil {

namespace {

constexpr int BORDER = 3;      // boyanan alanın çevresinde farkın ölçüldüğü pay

struct HealView {
    const unsigned char* source;
    const unsigned char* destination;
    const unsigned char* coverage;
    const unsigned char* selection;
    int width, height;
    int left, top, regionWidth, regionHeight;
    int offsetX, offsetY;
};

__device__ size_t indexOf(const HealView& view, int x, int y) {
    x = min(max(x, 0), view.width - 1);
    y = min(max(y, 0), view.height - 1);
    return x + static_cast<size_t>(view.height - 1 - y) * view.width;
}

__global__ void differenceKernel(HealView view, float4* field) {
    const int localX = blockIdx.x * blockDim.x + threadIdx.x;
    const int localY = blockIdx.y * blockDim.y + threadIdx.y;
    if (localX >= view.regionWidth || localY >= view.regionHeight) return;
    const int x = view.left + localX, y = view.top + localY;
    const size_t index = indexOf(view, x, y);
    float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool painted = view.coverage[index] > 0 && (view.selection == nullptr || view.selection[index] > 0);
    if (!painted) {
        const unsigned char* d = view.destination + 4 * index;
        const unsigned char* s = view.source + 4 * indexOf(view, x + view.offsetX, y + view.offsetY);
        if (d[3] > 127 && s[3] > 127) value = make_float4(d[0] - s[0], d[1] - s[1], d[2] - s[2], 1.0f);
    }
    field[localX + static_cast<size_t>(localY) * view.regionWidth] = value;
}

__global__ void healKernel(HealView view, const float4* field, const unsigned char* base, unsigned char* target, float opacity) {
    const int localX = blockIdx.x * blockDim.x + threadIdx.x;
    const int localY = blockIdx.y * blockDim.y + threadIdx.y;
    if (localX >= view.regionWidth || localY >= view.regionHeight) return;
    const int x = view.left + localX, y = view.top + localY;
    const size_t index = indexOf(view, x, y);
    float amount = view.coverage[index] / 255.0f * opacity;
    if (view.selection != nullptr) amount *= view.selection[index] / 255.0f;
    const unsigned char* s = view.source + 4 * indexOf(view, x + view.offsetX, y + view.offsetY);
    amount *= s[3] / 255.0f;
    if (amount <= 0.0f) return;
    const float4 difference = field[localX + static_cast<size_t>(localY) * view.regionWidth];
    const float color[3] = {fminf(fmaxf(s[0] + difference.x, 0.0f), 255.0f) / 255.0f,
                            fminf(fmaxf(s[1] + difference.y, 0.0f), 255.0f) / 255.0f,
                            fminf(fmaxf(s[2] + difference.z, 0.0f), 255.0f) / 255.0f};
    PaintMath::paintOver(base + 4 * index, target + 4 * index, color, amount);
}

} // namespace

void HealBlend::apply(const Request& request) {
    const RoiRect region = RoiRect{request.region.x - BORDER, request.region.y - BORDER, request.region.width + 2 * BORDER,
                                   request.region.height + 2 * BORDER}.clampTo(request.width, request.height);
    if (region.empty()) return;
    field.resizeDiscard(static_cast<std::size_t>(region.width) * region.height * 4);
    float4* values = reinterpret_cast<float4*>(field.data());
    const HealView view{request.source, request.destination, request.coverage, request.selection, request.width, request.height,
                        region.x, region.y, region.width, region.height, request.offsetX, request.offsetY};
    const dim3 grid((region.width + 15) / 16, (region.height + 15) / 16), block(16, 16);
    differenceKernel<<<grid, block>>>(view, values);
    solver.solve(field.data(), region.width, region.height);
    healKernel<<<grid, block>>>(view, values, request.base, request.target, request.opacity);
    Kivilcim::Core::Cuda::throwIfFailed(cudaDeviceSynchronize(), "HealBlend");
}

} // namespace Kutil
