#include "../../include/Kernels/DepthAnalysis.cuh"

namespace {

__device__ __forceinline__ float luminanceAt(const float* d_rgb, int x, int y, int width, int height, int channels) {
    x = min(max(x, 0), width - 1);
    y = min(max(y, 0), height - 1);
    int index = (x + y * width) * channels;
    return 0.2126f * d_rgb[index] + 0.7152f * d_rgb[index + 1] + 0.0722f * d_rgb[index + 2];
}

} // namespace

__global__ void depthFocusMeasure(const float* d_rgb, float* d_focus, int width, int height, int channels) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        float center = luminanceAt(d_rgb, dx, dy, width, height, channels);
        float laplacian =
            luminanceAt(d_rgb, dx - 1, dy, width, height, channels) +
            luminanceAt(d_rgb, dx + 1, dy, width, height, channels) +
            luminanceAt(d_rgb, dx, dy - 1, width, height, channels) +
            luminanceAt(d_rgb, dx, dy + 1, width, height, channels) -
            4.0f * center;

        d_focus[dx + dy * width] = fabsf(laplacian);
    }
}

__global__ void depthHazeMeasure(const float* d_rgb, float* d_haze, int width, int height, int channels) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        int index = (dx + dy * width) * channels;
        float red = d_rgb[index];
        float green = d_rgb[index + 1];
        float blue = d_rgb[index + 2];

        float maximum = fmaxf(red, fmaxf(green, blue));
        float minimum = fminf(red, fminf(green, blue));
        float saturation = maximum > 0.0f ? (maximum - minimum) / maximum : 0.0f;

        // Karanlık kanal yüksek ve renk soluk ise pus (uzaklık) olasılığı artar.
        d_haze[dx + dy * width] = minimum * (1.0f - 0.5f * saturation);
    }
}

__global__ void depthCombineCues(const float* d_focus, const float* d_haze, float* d_depth,
                                 int width, int height,
                                 float focusWeight, float hazeWeight, float verticalWeight,
                                 int bottomRowFirst) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        int index = dx + dy * width;

        // Görüntünün altı kameraya daha yakın kabul edilir (zemin düzlemi önsel bilgisi).
        float rowFromTop = bottomRowFirst ? static_cast<float>(height - 1 - dy) : static_cast<float>(dy);
        float vertical = height > 1 ? rowFromTop / static_cast<float>(height - 1) : 0.5f;

        float nearness =
            focusWeight * d_focus[index] +
            hazeWeight * (1.0f - d_haze[index]) +
            verticalWeight * vertical;

        float weightSum = focusWeight + hazeWeight + verticalWeight;
        d_depth[index] = weightSum > 0.0f ? nearness / weightSum : 0.5f;
    }
}

__global__ void depthNormalizeRange(float* d_values, int count, float lowValue, float highValue) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;

    float range = highValue - lowValue;
    float value = range > 1e-6f ? (d_values[index] - lowValue) / range : 0.5f;
    d_values[index] = fminf(1.0f, fmaxf(0.0f, value));
}

__global__ void depthJointBilateral(const float* d_depth, const float* d_guideRgb, float* d_out,
                                    int width, int height, int guideChannels,
                                    int radius, float sigmaSpatial, float sigmaColor) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= width || dy >= height) return;

    const int centerIndex = (dx + dy * width) * guideChannels;
    const float centerRed = d_guideRgb[centerIndex];
    const float centerGreen = d_guideRgb[centerIndex + 1];
    const float centerBlue = d_guideRgb[centerIndex + 2];

    const float spatialFactor = -0.5f / (sigmaSpatial * sigmaSpatial);
    const float colorFactor = -0.5f / (sigmaColor * sigmaColor);

    float sum = 0.0f;
    float weightSum = 0.0f;

    for (int oy = -radius; oy <= radius; ++oy) {
        const int y = min(max(dy + oy, 0), height - 1);
        for (int ox = -radius; ox <= radius; ++ox) {
            const int x = min(max(dx + ox, 0), width - 1);
            const int guideIndex = (x + y * width) * guideChannels;

            const float dr = d_guideRgb[guideIndex] - centerRed;
            const float dg = d_guideRgb[guideIndex + 1] - centerGreen;
            const float db = d_guideRgb[guideIndex + 2] - centerBlue;

            const float weight = __expf(static_cast<float>(ox * ox + oy * oy) * spatialFactor +
                                        (dr * dr + dg * dg + db * db) * colorFactor);
            sum += weight * d_depth[x + y * width];
            weightSum += weight;
        }
    }

    d_out[dx + dy * width] = weightSum > 0.0f ? sum / weightSum : d_depth[dx + dy * width];
}
