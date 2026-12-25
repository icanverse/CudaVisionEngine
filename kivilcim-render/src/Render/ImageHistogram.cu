#include "Render/ImageHistogram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace Krender {

namespace {

constexpr int BLOCK = 16;

__global__ void histogramKernel(const float* image, const unsigned char* coverage, int width, int height, int channels,
                                unsigned int* bins) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t pixel = static_cast<size_t>(y) * width + x;
    if (coverage != nullptr && coverage[pixel * 4 + 3] < 128) return;
    const float* color = image + pixel * channels;
    if (channels == 4 && color[3] < 0.5f) return;
    const float values[4] = {color[0], color[1], color[2], 0.2126f * color[0] + 0.7152f * color[1] + 0.0722f * color[2]};
    for (int c = 0; c < 4; ++c) {
        const int bin = static_cast<int>(fminf(fmaxf(values[c], 0.0f), 1.0f) * 255.0f + 0.5f);
        atomicAdd(bins + c * 256 + bin, 1u);
    }
}

__global__ void shrinkKernel(const float* image, int width, int height, int channels, float* output, int outWidth, int outHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= outWidth || y >= outHeight) return;
    const int x0 = static_cast<int>(static_cast<long long>(x) * width / outWidth);
    const int y0 = static_cast<int>(static_cast<long long>(y) * height / outHeight);
    const int x1 = max(x0 + 1, static_cast<int>(static_cast<long long>(x + 1) * width / outWidth));
    const int y1 = max(y0 + 1, static_cast<int>(static_cast<long long>(y + 1) * height / outHeight));
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (int sy = y0; sy < y1; ++sy) {
        for (int sx = x0; sx < x1; ++sx) {
            const float* color = image + (static_cast<size_t>(sy) * width + sx) * channels;
            for (int c = 0; c < 3; ++c) sum[c] += color[c];
        }
    }
    const float scale = 1.0f / static_cast<float>((x1 - x0) * (y1 - y0));
    float* target = output + (static_cast<size_t>(y) * outWidth + x) * 3;
    for (int c = 0; c < 3; ++c) target[c] = sum[c] * scale;
}

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

dim3 gridFor(int width, int height) {
    return dim3((width + BLOCK - 1) / BLOCK, (height + BLOCK - 1) / BLOCK);
}

// Kapsamdan çıkınca bırakılan cihaz belleği.
template <typename T>
struct DeviceArray {
    T* data = nullptr;
    explicit DeviceArray(std::size_t count) { check(cudaMalloc(&data, count * sizeof(T)), "bellek"); }
    ~DeviceArray() { if (data != nullptr) cudaFree(data); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

} // namespace

ImageHistogram ImageHistogram::compute(const float* d_image, int width, int height, int channels, const unsigned char* d_coverage) {
    ImageHistogram result;
    if (d_image == nullptr || width <= 0 || height <= 0 || channels < 3) return result;
    DeviceArray<unsigned int> bins(CHANNELS * BINS);
    check(cudaMemset(bins.data, 0, CHANNELS * BINS * sizeof(unsigned int)), "histogram");
    histogramKernel<<<gridFor(width, height), dim3(BLOCK, BLOCK)>>>(d_image, d_coverage, width, height, channels, bins.data);
    check(cudaGetLastError(), "histogram");
    static_assert(sizeof(result.bins) == CHANNELS * BINS * sizeof(unsigned int));
    check(cudaMemcpy(result.bins.data(), bins.data, sizeof(result.bins), cudaMemcpyDeviceToHost), "histogram");
    for (const std::uint32_t count : result.bins[LUMINANCE]) result.total += count;
    return result;
}

bool ImageHistogram::range(Channel channel, float clip, float& low, float& high) const {
    if (total == 0) return false;
    const auto& counts = bins[channel];
    const double limit = static_cast<double>(total) * clip;
    double sum = 0.0;
    int first = 0;
    for (; first < BINS - 1; ++first) {
        sum += counts[first];
        if (sum > limit) break;
    }
    sum = 0.0;
    int last = BINS - 1;
    for (; last > 0; --last) {
        sum += counts[last];
        if (sum > limit) break;
    }
    low = static_cast<float>(first) / (BINS - 1);
    high = static_cast<float>(last) / (BINS - 1);
    return true;
}

float ImageHistogram::mean(Channel channel) const {
    if (total == 0) return 0.0f;
    double sum = 0.0;
    for (int i = 0; i < BINS; ++i) sum += static_cast<double>(bins[channel][i]) * i;
    return static_cast<float>(sum / static_cast<double>(total) / (BINS - 1));
}

std::array<AutoLevels::Range, 3> AutoLevels::find(const ImageHistogram& histogram, bool perChannel, float clip) {
    // Bundan dar aralık gerilmez: düz renkli görselde gürültü büyümesin.
    constexpr float MIN_RANGE = 0.02f;
    std::array<Range, 3> result;
    float low = 1.0f;
    float high = 0.0f;
    for (int c = 0; c < 3; ++c) {
        float from = 0.0f, to = 1.0f;
        if (!histogram.range(static_cast<ImageHistogram::Channel>(c), clip, from, to)) return result;
        if (to - from >= MIN_RANGE && perChannel) result[c] = {from, to};
        low = std::min(low, from);
        high = std::max(high, to);
    }
    if (!perChannel && high - low >= MIN_RANGE) result.fill({low, high});
    return result;
}

SmallCopy SmallCopy::make(const float* d_image, int width, int height, int channels, int maxSide) {
    SmallCopy result;
    if (d_image == nullptr || width <= 0 || height <= 0 || channels < 3 || maxSide <= 0) return result;
    const double scale = std::min(1.0, static_cast<double>(maxSide) / std::max(width, height));
    result.width = std::max(1, static_cast<int>(width * scale + 0.5));
    result.height = std::max(1, static_cast<int>(height * scale + 0.5));
    const std::size_t count = static_cast<std::size_t>(result.width) * result.height * 3;
    DeviceArray<float> small(count);
    shrinkKernel<<<gridFor(result.width, result.height), dim3(BLOCK, BLOCK)>>>(d_image, width, height, channels, small.data,
                                                                            result.width, result.height);
    check(cudaGetLastError(), "küçük kopya");
    result.rgb.resize(count);
    check(cudaMemcpy(result.rgb.data(), small.data, count * sizeof(float), cudaMemcpyDeviceToHost), "küçük kopya");
    return result;
}

} // namespace Krender
