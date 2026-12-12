#include "../../include/EngineFactory/EngineFactory.cuh"
#include "../../include/Kernels/LogTransformation.cuh"
#include "../../include/Kernels/ElementaryMatrixOp.cuh"
#include "../../include/Kernels/Reduction.cuh"
#include "../../include/Kernels/Normalization.cuh"
#include "OperationWrapper.cuh"
#include <cuda_runtime.h>

#include "Kernels/Convolution.cuh"
#include "Kernels/MaskOperation.cuh"

EngineFactory &EngineFactory::applyRetinex() {
    ensureMaskBuffer();
    ensureVTempBuffer();
    int total_pixels = width * height;
    int threads1D = 256;

    dim3 threads2D(16, 16);
    dim3 blocks2D((width + threads2D.x - 1) / threads2D.x,
                  (height + threads2D.y - 1) / threads2D.y);

    // Gaussian Bulanıklaştırma
    // Swap sonrası: d_data = bulanık, d_temp_data = orijinal
    applyGaussianBlurVChannel();

    // Log Dönüşümü
    logTransformationVChannel<<<blocks2D, threads2D>>>(d_temp_data, d_temp_data, width, height, channels);
    logTransformationVChannel<<<blocks2D, threads2D>>>(d_data,      d_data,      width, height, channels);
    //cudaDeviceSynchronize();

    // Çıkarma (log orijinal - log bulanık)
    ::subVCh<<<blocks2D, threads2D>>>(d_temp_data, d_data, d_temp_data, width, height, channels);
    //cudaDeviceSynchronize();
    std::swap(d_data, d_temp_data);

    // Min-Max Reduction
    k_InitGlobalMinMax<<<1, 1>>>(d_global_min, d_global_max);
    //cudaDeviceSynchronize();
    size_t sharedMemSize = 2 * threads1D * sizeof(float);
    ::k_MinMaxReduction<<<(total_pixels + threads1D - 1) / threads1D, threads1D, sharedMemSize>>>(d_data, d_global_min, d_global_max, width, height, channels);
    cudaDeviceSynchronize();

    // Normalizasyon
    OperationWrapper::applyRetinexNormalize(d_data, d_global_min, d_global_max, total_pixels, channels);
    //cudaDeviceSynchronize();

    // Orijinal ile Harman (d_mask = orijinal HSV)

    ::blendVChannel<<<blocks2D, threads2D>>>(d_mask_data, d_data, d_data, width, height, channels, 1.0f);    cudaDeviceSynchronize();

    return *this;
}

__global__ void k_FusedLogSubVChannel(
    const float* __restrict__ orig,
    const float* __restrict__ blur,
    float* __restrict__ out,
    int total_pixels,
    int channels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) return;

    int vIdx = idx * channels + 2; // V kanalı (HSV: 0=H, 1=S, 2=V)
    float o = fmaxf(orig[vIdx], 1e-6f);
    float b = fmaxf(blur[vIdx], 1e-6f);

    // log(o) - log(b) = log(o / b) -> 3 VRAM geçişi yerine 1 geçiş, 2 logf yerine 1 __logf
    out[vIdx] = __logf(o / b);
}

// 1D Gaussian çekirdeğini bir kez üreten yardımcı fonksiyon
static const std::vector<float>& getGaussianKernel1D(int kernelSize, float sigma) {
    static std::vector<float> kernel;
    static int cachedSize = 0;
    static float cachedSigma = 0.0f;

    if (cachedSize != kernelSize || cachedSigma != sigma) {
        kernel.resize(kernelSize);
        int radius = kernelSize / 2;
        float sum = 0.0f;
        for (int i = -radius; i <= radius; ++i) {
            float val = std::exp(-(i * i) / (2.0f * sigma * sigma));
            kernel[i + radius] = val;
            sum += val;
        }
        for (float& v : kernel) v /= sum;
        cachedSize = kernelSize;
        cachedSigma = sigma;
    }
    return kernel;
}

EngineFactory &EngineFactory::applyRetinexFast(float alpha) {
    ensureMaskBuffer();
    ensureVTempBuffer();
    int total_pixels = width * height;
    int threads1D = 256;
    int blocks1D = (total_pixels + threads1D - 1) / threads1D;

    // 1. Separable 1D Gaussian Blur (d_data = orijinal HSV, d_temp_data = bulanık V)
    // Not: kernelSize ve sigma değerlerini eski applyGaussianBlurVChannel() ile aynı ver
    constexpr int kernelSize = 31;   // Kendi kullandığın boyuta göre güncelle
    constexpr float sigma    = 5.0f; // Kendi kullandığın sigma'ya göre güncelle
    const auto& h_kernel1D   = getGaussianKernel1D(kernelSize, sigma);

    Convolution::launchSeparableGaussianVChannel(
        d_data, d_v_temp, d_temp_data,
        width, height, channels,
        kernelSize, h_kernel1D.data()
    );

    // 2. Fused Log + Çıkarma (orig = d_data, blur = d_temp_data -> sonuç doğrudan d_data'ya yazılır)
    k_FusedLogSubVChannel<<<blocks1D, threads1D>>>(
        d_data, d_temp_data, d_data, total_pixels, channels
    );

    // 3. Min-Max Reduction
    k_InitGlobalMinMax<<<1, 1>>>(d_global_min, d_global_max);
    size_t sharedMemSize = 2 * threads1D * sizeof(float);
    ::k_MinMaxReduction<<<blocks1D, threads1D, sharedMemSize>>>(
        d_data, d_global_min, d_global_max, width, height, channels
    );

    // 4. Normalizasyon
    OperationWrapper::applyRetinexNormalize(
        d_data, d_global_min, d_global_max, total_pixels, channels
    );

    // 5. Sadece alpha < 1.0f ise harmanla
    if (alpha < 1.0f) {
        dim3 threads2D(16, 16);
        dim3 blocks2D((width + threads2D.x - 1) / threads2D.x,
                      (height + threads2D.y - 1) / threads2D.y);
        ::blendVChannel<<<blocks2D, threads2D>>>(
            d_mask_data, d_data, d_data, width, height, channels, alpha
        );
    }

    return *this;
}

