#include "../../include/Kernels/Convolution.cuh"

__constant__ float c_kernel[MAX_KERNEL_SIZE * MAX_KERNEL_SIZE];
__constant__ float c_kernel1D[MAX_KERNEL_SIZE];

__global__ void applyConvolution(const float* input, float* output, int width, int height, int channels, int kernelSize) {
    // Thread Hazırlığı
    int dx = threadIdx.x;
    int dy = threadIdx.y;

    int tx = blockIdx.x * blockDim.x + dx;
    int ty = blockIdx.y * blockDim.y + dy;

    // Paylaşımlı Bellek Hazırlığı
    int radius = kernelSize / 2;

    // Paylaşımlı bellek genişliği (Örn: 16 + 2*1 = 18)
    int sharedW = blockDim.x + 2 * radius;

    // Dinamik paylaşımlı bellek tanımı (Launch sırasında boyutu verilecek)
    extern __shared__ float s_tile[];

    for (int c = 0; c < channels; c++) {
        for (int i = dy; i < sharedW; i += blockDim.y) {
            for (int j = dx; j < sharedW; j += blockDim.x) {

                // Global Memory'deki gerçek koordinat (Merkezden yarıçap kadar geriden başla)
                int gx = blockIdx.x * blockDim.x + j - radius;
                int gy = blockIdx.y * blockDim.y + i - radius;

                gx = min(max(gx, 0), width - 1);
                gy = min(max(gy, 0), height - 1);

                s_tile[i * sharedW + j] = input[(gy * width + gx) * channels + c];
            }
        }

        __syncthreads();

        if (tx < width && ty < height) {
            float sum = 0.0f;

            for (int ky = -radius; ky <= radius; ky++) {
                for (int kx = -radius; kx <= radius; kx++) {

                    float pixelVal = s_tile[(dy + radius + ky) * sharedW + (dx + radius + kx)];

                    int kernelIndex = (ky + radius) * kernelSize + (kx + radius);
                    sum += pixelVal * c_kernel[kernelIndex];
                }
            }
            output[(ty * width + tx) * channels + c] = sum;
        }

        __syncthreads();
    }
}


__global__ void applyConvolutionVChannel(const float* input, float* output, int width, int height, int channels, int kernelSize) {
    int dx = threadIdx.x;
    int dy = threadIdx.y;

    int tx = blockIdx.x * blockDim.x + dx;
    int ty = blockIdx.y * blockDim.y + dy;

    int radius = kernelSize / 2;
    int sharedW = blockDim.x + 2 * radius;

    extern __shared__ float s_tile[];

    int v_c = 2;

    for (int i = dy; i < sharedW; i += blockDim.y) {
        for (int j = dx; j < sharedW; j += blockDim.x) {
            int gx = blockIdx.x * blockDim.x + j - radius;
            int gy = blockIdx.y * blockDim.y + i - radius;

            gx = min(max(gx, 0), width - 1);
            gy = min(max(gy, 0), height - 1);

            s_tile[i * sharedW + j] = input[(gy * width + gx) * channels + v_c];
        }
    }

    __syncthreads();

    if (tx < width && ty < height) {
        float sum = 0.0f;

        for (int ky = -radius; ky <= radius; ky++) {
            for (int kx = -radius; kx <= radius; kx++) {
                float pixelVal = s_tile[(dy + radius + ky) * sharedW + (dx + radius + kx)];
                int kernelIndex = (ky + radius) * kernelSize + (kx + radius);
                sum += pixelVal * c_kernel[kernelIndex];
            }
        }

        int globalIdx = (ty * width + tx) * channels;

        output[globalIdx + 0] = input[globalIdx + 0]; // H
        output[globalIdx + 1] = input[globalIdx + 1]; // S

        output[globalIdx + 2] = sum;
    }

}

__global__ void k_GaussianHorizontalV(
    const float* __restrict__ input,
    float* __restrict__ tempV,
    int width, int height, int channels, int radius
) {
    extern __shared__ float s_row[];

    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y;
    if (ty >= height) return;

    int sharedW = blockDim.x + 2 * radius;
    int baseX = blockIdx.x * blockDim.x - radius;

    for (int i = threadIdx.x; i < sharedW; i += blockDim.x) {
        int gx = min(max(baseX + i, 0), width - 1);
        s_row[i] = input[(ty * width + gx) * channels + 2];
    }
    __syncthreads();

    if (tx < width) {
        float sum = 0.0f;
        int center = threadIdx.x + radius;
        for (int k = -radius; k <= radius; ++k) {
            sum += s_row[center + k] * c_kernel1D[k + radius];
        }
        tempV[ty * width + tx] = sum;
    }
}

__global__ void k_GaussianVerticalV(
    const float* __restrict__ tempV,
    float* __restrict__ output,
    int width, int height, int channels, int radius
) {
    extern __shared__ float s_col[];

    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= width) return;

    int sharedH = blockDim.y + 2 * radius;
    int baseY = blockIdx.y * blockDim.y - radius;

    for (int i = threadIdx.y; i < sharedH; i += blockDim.y) {
        int gy = min(max(baseY + i, 0), height - 1);
        s_col[i * blockDim.x + threadIdx.x] = tempV[gy * width + tx];
    }
    __syncthreads();

    if (ty < height) {
        float sum = 0.0f;
        int center = threadIdx.y + radius;
        for (int k = -radius; k <= radius; ++k) {
            sum += s_col[(center + k) * blockDim.x + threadIdx.x] * c_kernel1D[k + radius];
        }
        output[(ty * width + tx) * channels + 2] = sum;
    }
}

namespace Convolution {
    void launchConvolution(const float* input, float* output, int width, int height, int channels, int kernelSize, const float* h_kernel, dim3 blocks, dim3 threads) {

        size_t kernelBytes = kernelSize * kernelSize * sizeof(float);
        cudaMemcpyToSymbol(c_kernel, h_kernel, kernelBytes);

        int radius = kernelSize / 2;
        int sharedDim = threads.x + 2 * radius;
        size_t sharedMemSize = sharedDim * sharedDim * sizeof(float);

        applyConvolution<<<blocks, threads, sharedMemSize>>>(input, output, width, height, channels, kernelSize);

        cudaDeviceSynchronize();
    }

    void launchConvolutionVChannel(const float* input, float* output, int width, int height, int channels, int kernelSize, const float* h_kernel, dim3 blocks, dim3 threads) {

        size_t kernelBytes = kernelSize * kernelSize * sizeof(float);
        cudaMemcpyToSymbol(c_kernel, h_kernel, kernelBytes);

        int radius = kernelSize / 2;

        int sharedDimX = threads.x + 2 * radius;
        int sharedDimY = threads.y + 2 * radius;
        size_t sharedMemSize = sharedDimX * sharedDimY * sizeof(float);

        applyConvolutionVChannel<<<blocks, threads, sharedMemSize>>>(input, output, width, height, channels, kernelSize);

        cudaDeviceSynchronize();
    }

    void launchSeparableGaussianVChannel(
        const float* input,
        float* tempV,
        float* output,
        int width, int height, int channels,
        int kernelSize, const float* h_kernel1D
    ) {
        int radius = kernelSize / 2;
        cudaMemcpyToSymbol(c_kernel1D, h_kernel1D, kernelSize * sizeof(float));

        dim3 threadsH(256, 1);
        dim3 blocksH((width + threadsH.x - 1) / threadsH.x, height);
        size_t sharedH = (threadsH.x + 2 * radius) * sizeof(float);
        k_GaussianHorizontalV<<<blocksH, threadsH, sharedH>>>(
            input, tempV, width, height, channels, radius
        );

        dim3 threadsV(16, 16);
        dim3 blocksV((width + threadsV.x - 1) / threadsV.x,
                     (height + threadsV.y - 1) / threadsV.y);
        size_t sharedV = threadsV.x * (threadsV.y + 2 * radius) * sizeof(float);
        k_GaussianVerticalV<<<blocksV, threadsV, sharedV>>>(
            tempV, output, width, height, channels, radius
        );
    }

}

///// Paylaşımlı Bellek Kullanmayan Konvülasyon İşlemi

// __global__ void applyConvolution(const float* input, float* output, int width, int height, int channels, int kernelSize) {
//     int dx = threadIdx.x;
//     int dy = threadIdx.y;
//
//     int tx = dx + blockDim.x * blockIdx.x;
//     int ty = dy + blockDim.y * blockIdx.y;
//
//     if (tx < width && ty < height) {
//
//         int halfSize = kernelSize / 2;
//         int radius = kernelSize / 2;
//
//         for (int c = 0; c < channels; c++) {
//
//             float sum = 0.0f;
//
//             for (int kx = -halfSize; kx <= halfSize; kx++) {
//                 for (int ky = -halfSize; ky <= halfSize; ky++) {
//                     int nx = min(max(tx + kx, 0), width - 1);
//                     int ny = min(max(ty + ky, 0), height - 1);
//
//                     float pixelVal = input[(ny*width + nx) * channels + c];
//
//                     int kernelIndex = (ky + halfSize) * kernelSize + (kx + halfSize);
//                     float weight = c_kernel[kernelIndex];
//
//                     sum += pixelVal * weight;
//                 }
//             }
//
//             output[(ty * width + tx) * channels + c] = sum;
//         }
//
//     } else {
//         return;
//     }
//
// }
