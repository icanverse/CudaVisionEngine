#include "OperationWrapper.cuh"
#include "../../include/Kernels/DepthAnalysis.cuh"

void OperationWrapper::depthFocusMeasure(const float* d_rgb, float* d_focus, int width, int height, int channels) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::depthFocusMeasure<<<gridSize, blockSize>>>(d_rgb, d_focus, width, height, channels);

    checkKernelError("Depth Focus Measure");
}

void OperationWrapper::depthHazeMeasure(const float* d_rgb, float* d_haze, int width, int height, int channels) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::depthHazeMeasure<<<gridSize, blockSize>>>(d_rgb, d_haze, width, height, channels);

    checkKernelError("Depth Haze Measure");
}

void OperationWrapper::depthCombineCues(const float* d_focus, const float* d_haze, float* d_depth,
                                        int width, int height,
                                        float focusWeight, float hazeWeight, float verticalWeight,
                                        bool bottomRowFirst) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::depthCombineCues<<<gridSize, blockSize>>>(d_focus, d_haze, d_depth, width, height,
                                                 focusWeight, hazeWeight, verticalWeight,
                                                 bottomRowFirst ? 1 : 0);

    checkKernelError("Depth Combine Cues");

    cudaDeviceSynchronize();
}

void OperationWrapper::depthNormalizeRange(float* d_values, int count, float lowValue, float highValue) {
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;

    ::depthNormalizeRange<<<blocks, threads>>>(d_values, count, lowValue, highValue);

    checkKernelError("Depth Normalize Range");

    cudaDeviceSynchronize();
}

void OperationWrapper::depthJointBilateral(const float* d_depth, const float* d_guideRgb, float* d_out,
                                           int width, int height, int guideChannels,
                                           int radius, float sigmaSpatial, float sigmaColor) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::depthJointBilateral<<<gridSize, blockSize>>>(d_depth, d_guideRgb, d_out, width, height, guideChannels,
                                                    radius, sigmaSpatial, sigmaColor);

    checkKernelError("Depth Joint Bilateral");

    cudaDeviceSynchronize();
}
