#include "OperationWrapper.cuh"
#include "../../include/Kernels/LayerComposite.cuh"

void OperationWrapper::initializeCompositeFromRgb(const float* d_rgb, float* d_rgba, int width, int height, int rgbChannels, float alpha) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::initializeCompositeFromRgb<<<gridSize, blockSize>>>(d_rgb, d_rgba, width, height, rgbChannels, alpha);

    checkKernelError("Initialize Composite");
}

void OperationWrapper::compositeLayerRgba8(float* d_rgba, const unsigned char* d_layer, int width, int height, float opacity, int blendMode,
                                           const unsigned char* d_mask, bool keepAlpha) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::compositeLayerRgba8<<<gridSize, blockSize>>>(d_rgba, d_layer, d_mask, width, height, opacity, blendMode, keepAlpha);

    checkKernelError("Composite Layer");
}

void OperationWrapper::compositeLayerRgbaFloat(float* d_rgba, const float* d_layer, int width, int height, float opacity, int blendMode,
                                               const unsigned char* d_mask, bool keepAlpha) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::compositeLayerRgbaFloat<<<gridSize, blockSize>>>(d_rgba, d_layer, d_mask, width, height, opacity, blendMode, keepAlpha);

    checkKernelError("Composite Float Layer");
}

void OperationWrapper::mixRgbaByMask(float* d_after, const float* d_before, const unsigned char* d_mask, int width, int height, float opacity) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::mixRgbaByMask<<<gridSize, blockSize>>>(d_after, d_before, d_mask, width, height, opacity);

    checkKernelError("Mix RGBA by mask");
}

void OperationWrapper::scaleAlphaByMaskFloat(float* d_rgba, const unsigned char* d_mask, int width, int height) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::scaleAlphaByMaskFloat<<<gridSize, blockSize>>>(d_rgba, d_mask, width, height);

    checkKernelError("Scale float alpha by mask");
}

void OperationWrapper::copyRgbaToRgb(const float* d_rgba, float* d_rgb, int width, int height, int rgbChannels) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::copyRgbaToRgb<<<gridSize, blockSize>>>(d_rgba, d_rgb, width, height, rgbChannels);

    checkKernelError("Copy RGBA to RGB");
}

void OperationWrapper::copyRgbToRgbaKeepAlpha(const float* d_rgb, float* d_rgba, int width, int height, int rgbChannels) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::copyRgbToRgbaKeepAlpha<<<gridSize, blockSize>>>(d_rgb, d_rgba, width, height, rgbChannels);

    checkKernelError("Copy RGB to RGBA (keep alpha)");
}

void OperationWrapper::packRgba8(const float* d_rgba, unsigned char* d_rgba8, int width, int height) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::packRgba8<<<gridSize, blockSize>>>(d_rgba, d_rgba8, width, height);

    checkKernelError("Pack RGBA8");
}

void OperationWrapper::resizeMask8(const unsigned char* d_src, int srcWidth, int srcHeight, unsigned char* d_dst, int dstWidth, int dstHeight) {
    dim3 gridSize, blockSize;
    calculateGrid(dstWidth, dstHeight, gridSize, blockSize);

    ::resizeMask8<<<gridSize, blockSize>>>(d_src, srcWidth, srcHeight, d_dst, dstWidth, dstHeight);

    checkKernelError("Resize mask");
}

void OperationWrapper::invertMask8(unsigned char* d_mask, int width, int height) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::invertMask8<<<gridSize, blockSize>>>(d_mask, width, height);

    checkKernelError("Invert mask");
}

void OperationWrapper::tintByMask(float* d_rgba, const unsigned char* d_mask, int width, int height, float strength) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::tintByMask<<<gridSize, blockSize>>>(d_rgba, d_mask, width, height, strength);

    checkKernelError("Tint by mask");
}

void OperationWrapper::convertRgbToRgba8(const float* d_rgb, unsigned char* d_rgba8, int width, int height, int rgbChannels) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::convertRgbToRgba8<<<gridSize, blockSize>>>(d_rgb, d_rgba8, width, height, rgbChannels);

    checkKernelError("Convert RGB to RGBA8");

    cudaDeviceSynchronize();
}

void OperationWrapper::convertRgba8ToRgb(const unsigned char* d_rgba8, float* d_rgb, int width, int height, int rgbChannels) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::convertRgba8ToRgb<<<gridSize, blockSize>>>(d_rgba8, d_rgb, width, height, rgbChannels);

    checkKernelError("Convert RGBA8 to RGB");
}

void OperationWrapper::convertRgbToRgba8KeepAlpha(const float* d_rgb, const unsigned char* d_alphaSource,
                                                  unsigned char* d_rgba8, int width, int height, int rgbChannels) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::convertRgbToRgba8KeepAlpha<<<gridSize, blockSize>>>(d_rgb, d_alphaSource, d_rgba8, width, height, rgbChannels);

    checkKernelError("Convert RGB to RGBA8 (keep alpha)");

    cudaDeviceSynchronize();
}

void OperationWrapper::blendRgbByMask(float* d_adjusted, const float* d_original, const unsigned char* d_mask,
                                      int width, int height, int rgbChannels) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::blendRgbByMask<<<gridSize, blockSize>>>(d_adjusted, d_original, d_mask, width, height, rgbChannels);

    checkKernelError("Blend RGB by mask");
}

void OperationWrapper::scaleAlphaByMask(unsigned char* d_rgba8, const unsigned char* d_mask, int width, int height, bool keepOutside) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::scaleAlphaByMask<<<gridSize, blockSize>>>(d_rgba8, d_mask, width, height, keepOutside);

    checkKernelError("Scale alpha by mask");
}

void OperationWrapper::compositeOffsetRgba8(unsigned char* d_dst, const unsigned char* d_base, const unsigned char* d_floating,
                                            int width, int height, int offsetX, int offsetY) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::compositeOffsetRgba8<<<gridSize, blockSize>>>(d_dst, d_base, d_floating, width, height, offsetX, offsetY);

    checkKernelError("Composite offset RGBA8");
}

void OperationWrapper::applyLightingRgba(float* d_rgba, int width, int height,
                                         const float* d_shade, const float* d_specular, int lightWidth, int lightHeight,
                                         float opacity) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::applyLightingRgba<<<gridSize, blockSize>>>(d_rgba, width, height, d_shade, d_specular, lightWidth, lightHeight, opacity);

    checkKernelError("Apply lighting");
}

void OperationWrapper::applyColorTransformRgba(float* d_rgba, int width, int height, const float* d_decode,
                                               const float* d_matrix, const float* d_encode, int lutSize) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::applyColorTransformRgba<<<gridSize, blockSize>>>(d_rgba, width, height, d_decode, d_matrix, d_encode, lutSize);

    checkKernelError("Apply color transform");
}

void OperationWrapper::applyProofRgba(float* d_rgba, int width, int height, const float* d_table, int size, float warnAbove) {
    dim3 gridSize, blockSize;
    calculateGrid(width, height, gridSize, blockSize);

    ::applyProofRgba<<<gridSize, blockSize>>>(d_rgba, width, height, d_table, size, warnAbove);

    checkKernelError("Apply print proof");
}

void OperationWrapper::resizeRgba8(const unsigned char* d_src, int srcWidth, int srcHeight,
                                   unsigned char* d_dst, int dstWidth, int dstHeight) {
    dim3 gridSize, blockSize;
    calculateGrid(dstWidth, dstHeight, gridSize, blockSize);

    ::resizeRgba8<<<gridSize, blockSize>>>(d_src, srcWidth, srcHeight, d_dst, dstWidth, dstHeight);

    checkKernelError("Resize RGBA8");
}
