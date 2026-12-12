#include "OperationWrapper.cuh"
#include "../../include/Kernels/ToneAdjustment.cuh"

void OperationWrapper::brightnessAdjustment(float *d_hsv, int width, int height, int channels, float value) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::brightnessAdjustment<<<gridSize, blockSize>>>(d_hsv, width, height, channels, value);

    checkKernelError("Brightness Adjustment");

    cudaDeviceSynchronize();
}

void OperationWrapper::saturationAdjustment(float *d_hsv, int width, int height, int channels, float value) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::saturationAdjustment<<<gridSize, blockSize>>>(d_hsv, width, height, channels, value);

    checkKernelError("Saturation Adjustment");

    cudaDeviceSynchronize();
}

void OperationWrapper::contrastAdjustment(float *d_hsv, int width, int height, int channels, float contrastFactor, float midpoint) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::contrastAdjustment<<<gridSize, blockSize>>>(d_hsv, width, height, channels, contrastFactor, midpoint);

    checkKernelError("Contrast Adjustment");

    cudaDeviceSynchronize();
}

void OperationWrapper::shadowsHighlightsAdjustment(float *d_hsv, int width, int height, int channels, float shadowAmount, float highlightAmount) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::shadowsHighlightsAdjustment<<<gridSize, blockSize>>>(d_hsv, width, height, channels, shadowAmount, highlightAmount);

    checkKernelError("Shadows - Highlights Adjustment");

    cudaDeviceSynchronize();
}

void OperationWrapper::temperatureAdjustment(float *d_rgb, int width, int height, int channels, float temperature) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::temperatureAdjustment<<<gridSize, blockSize>>>(d_rgb, width, height, channels, temperature);

    checkKernelError("Temperature Adjustment");

    cudaDeviceSynchronize();
}

void OperationWrapper::gammaCorrectionAdjustment(float *d_hsv, int width, int height, int channels, float gamma) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::gammaCorrectionAdjustment<<<gridSize, blockSize>>>(d_hsv, width, height, channels, gamma);

    checkKernelError("Gamma Correction Adjustment");

    cudaDeviceSynchronize();
}

void OperationWrapper::tintAdjustment(float *d_rgb, int width, int height, int channels, float tint) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::tintAdjustment<<<gridSize, blockSize>>>(d_rgb, width, height, channels, tint);

    checkKernelError("Tint Adjustment");

    cudaDeviceSynchronize();
}

void OperationWrapper::exposureAdjustment(float *d_rgb, int width, int height, int channels, float ev) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::exposureAdjustment<<<gridSize, blockSize>>>(d_rgb, width, height, channels, ev);

    checkKernelError("Exposure Adjustment");

    cudaDeviceSynchronize();
}

void OperationWrapper::hueShiftAdjustment(float *d_hsv, int width, int height, int channels, float degrees) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::hueShiftAdjustment<<<gridSize, blockSize>>>(d_hsv, width, height, channels, degrees);

    checkKernelError("Hue Shift Adjustment");

    cudaDeviceSynchronize();
}

void OperationWrapper::lightnessAdjustment(float *d_hsv, int width, int height, int channels, float lightness) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::lightnessAdjustment<<<gridSize, blockSize>>>(d_hsv, width, height, channels, lightness);

    checkKernelError("Lightness Adjustment");

    cudaDeviceSynchronize();
}

void OperationWrapper::brightnessAdjustmentRgb(float *d_rgb, int width, int height, int channels, float value) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::brightnessAdjustmentRgb<<<gridSize, blockSize>>>(d_rgb, width, height, channels, value);

    checkKernelError("Brightness Adjustment RGB");

    cudaDeviceSynchronize();
}

void OperationWrapper::contrastAdjustmentRgb(float *d_rgb, int width, int height, int channels, float contrastFactor, float midpoint) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::contrastAdjustmentRgb<<<gridSize, blockSize>>>(d_rgb, width, height, channels, contrastFactor, midpoint);

    checkKernelError("Contrast Adjustment RGB");

    cudaDeviceSynchronize();
}

void OperationWrapper::shadowsHighlightsAdjustmentRgb(float *d_rgb, int width, int height, int channels, float shadowAmount, float highlightAmount) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::shadowsHighlightsAdjustmentRgb<<<gridSize, blockSize>>>(d_rgb, width, height, channels, shadowAmount, highlightAmount);

    checkKernelError("Shadows - Highlights Adjustment RGB");

    cudaDeviceSynchronize();
}

void OperationWrapper::gammaCorrectionAdjustmentRgb(float *d_rgb, int width, int height, int channels, float gamma) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::gammaCorrectionAdjustmentRgb<<<gridSize, blockSize>>>(d_rgb, width, height, channels, gamma);

    checkKernelError("Gamma Correction Adjustment RGB");

    cudaDeviceSynchronize();
}
