#include "Depth/HeuristicDepthEstimator.h"

#include <cuda_runtime.h>

#include "Cuda/CudaBuffer.cuh"
#include "OperationWrapper.cuh"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iostream>
#include <vector>

namespace Kdepth {

namespace {

// smoothing2D paylaşımlı bellek sınırı: yarıçap 40'ı aşmamalı.
constexpr int MAX_SMOOTHING_RADIUS = 40;

int smoothingRadius(int width, int height, int divisor, int minimum) {
    const int radius = std::max(width, height) / divisor;
    return std::clamp(radius, minimum, MAX_SMOOTHING_RADIUS);
}

// Uç değerler sonucu ezmesin diye %2 - %98 aralığına göre 0..1'e taşır.
// Yüzdelikler seyreltilmiş örnekten (her PERCENTILE_STRIDE'ıncı değer) bulunur: tüm haritayı
// indirip 1M değerde nth_element yapmak yerine ~1/7'si; sonuç pratikte aynıdır.
constexpr std::size_t PERCENTILE_STRIDE = 7;

void normalizeByPercentile(float* d_values, std::size_t count, std::vector<float>& scratch) {
    const std::size_t samples = std::max<std::size_t>(1, count / PERCENTILE_STRIDE);
    scratch.resize(samples);
    cudaMemcpy2D(scratch.data(), sizeof(float), d_values, PERCENTILE_STRIDE * sizeof(float),
                 sizeof(float), samples, cudaMemcpyDeviceToHost);

    // Not: count (tüm harita) aşağıda normalize için kullanılır; yüzdelikler örnekten.
    const std::size_t lowIndex = samples / 50;
    const std::size_t highIndex = samples - 1 - samples / 50;

    std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(lowIndex), scratch.end());
    const float low = scratch[lowIndex];
    std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(highIndex), scratch.end());
    const float high = scratch[highIndex];

    OperationWrapper::depthNormalizeRange(d_values, static_cast<int>(count), low, high);
}

} // namespace

bool HeuristicDepthEstimator::estimate(const float* d_rgb, int width, int height, int channels,
                                       bool bottomRowFirst, DepthMap& outDepth) {
    if (d_rgb == nullptr || width <= 2 || height <= 2 || channels < 3) {
        return false;
    }

    try {
        const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        Kivilcim::Core::Cuda::CudaBuffer<float> focus(count);
        Kivilcim::Core::Cuda::CudaBuffer<float> haze(count);
        Kivilcim::Core::Cuda::CudaBuffer<float> scratch(count);
        std::vector<float> hostScratch;

        outDepth.resize(width, height);

        // 1. Odak: Laplace büyüklüğü, geniş pencerede ortalanır (yerel keskinlik).
        OperationWrapper::depthFocusMeasure(d_rgb, focus.data(), width, height, channels);
        const int focusRadius = smoothingRadius(width, height, 48, 4);
        OperationWrapper::smoothing2D(focus.data(), scratch.data(), width, height, 1, focusRadius * 2 + 1);
        normalizeByPercentile(scratch.data(), count, hostScratch);
        focus.copyFromDevice(scratch.data(), count);

        // 2. Pus: koyu kanal ve soluk renk, orta pencerede ortalanır.
        OperationWrapper::depthHazeMeasure(d_rgb, haze.data(), width, height, channels);
        const int hazeRadius = smoothingRadius(width, height, 96, 2);
        OperationWrapper::smoothing2D(haze.data(), scratch.data(), width, height, 1, hazeRadius * 2 + 1);
        normalizeByPercentile(scratch.data(), count, hostScratch);
        haze.copyFromDevice(scratch.data(), count);

        // 3. Birleştir; önce hafif kutu yumuşatma, sonra görüntü rehberli
        //    (kenar korumalı) bilateral geçişler; en son tüm aralığa yay.
        OperationWrapper::depthCombineCues(focus.data(), haze.data(), scratch.data(), width, height,
                                           focusWeight, hazeWeight, verticalWeight, bottomRowFirst);
        OperationWrapper::smoothing2D(scratch.data(), outDepth.data(), width, height, 1, 5);

        const int bilateralRadius = std::clamp(std::max(width, height) / 96, 4, 12);
        const float sigmaSpatial = bilateralRadius * 0.5f;
        for (int pass = 0; pass < std::max(1, edgePasses); ++pass) {
            OperationWrapper::depthJointBilateral(outDepth.data(), d_rgb, scratch.data(), width, height, channels,
                                                  bilateralRadius, sigmaSpatial, edgeSensitivity);
            cudaMemcpy(outDepth.data(), scratch.data(), count * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        normalizeByPercentile(outDepth.data(), count, hostScratch);

        return cudaGetLastError() == cudaSuccess;
    } catch (const std::exception& error) {
        std::cerr << "[Kdepth] Derinlik tahmini basarisiz: " << error.what() << "\n";
        return false;
    }
}

} // namespace Kdepth
