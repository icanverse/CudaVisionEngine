#include "../../include/Kernels/EdgeAnalysis.cuh"

namespace {

constexpr float EDGE_GAIN = 14.0f;

// Kaynakta (görüntü düzeninde x, y) parlaklık; kenarlar uzatılır.
__device__ float luminanceAt(const float* rgb, int width, int height, int channels, float x, float y) {
    const int sx = min(max(static_cast<int>(x), 0), width - 1);
    const int sy = min(max(static_cast<int>(y), 0), height - 1);
    const int row = height - 1 - sy;   // kaynak satır 0 alt kenar
    const float* pixel = rgb + (static_cast<size_t>(row) * width + sx) * channels;
    return (0.299f * pixel[0] + 0.587f * pixel[1] + 0.114f * pixel[2]) * (1.0f / 255.0f);
}

} // namespace

__global__ void edgeCostMap(const float* d_rgb, int sourceWidth, int sourceHeight, int channels,
                            float* d_cost, int costWidth, int costHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= costWidth || y >= costHeight) return;

    const float stepX = static_cast<float>(sourceWidth) / costWidth;
    const float stepY = static_cast<float>(sourceHeight) / costHeight;
    const float cx = (x + 0.5f) * stepX;
    const float cy = (y + 0.5f) * stepY;

    float l[3][3];
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            l[j + 1][i + 1] = luminanceAt(d_rgb, sourceWidth, sourceHeight, channels, cx + i * stepX, cy + j * stepY);
        }
    }

    const float gx = (l[0][2] + 2.0f * l[1][2] + l[2][2]) - (l[0][0] + 2.0f * l[1][0] + l[2][0]);
    const float gy = (l[2][0] + 2.0f * l[2][1] + l[2][2]) - (l[0][0] + 2.0f * l[0][1] + l[0][2]);
    const float magnitude = sqrtf(gx * gx + gy * gy) * 0.25f;

    d_cost[static_cast<size_t>(y) * costWidth + x] = 1.0f / (1.0f + EDGE_GAIN * magnitude);
}
