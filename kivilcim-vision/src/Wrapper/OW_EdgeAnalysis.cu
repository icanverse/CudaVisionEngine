#include "OperationWrapper.cuh"
#include "../../include/Kernels/EdgeAnalysis.cuh"

void OperationWrapper::edgeCostMap(const float* d_rgb, int sourceWidth, int sourceHeight, int channels,
                                   float* d_cost, int costWidth, int costHeight) {
    dim3 gridSize, blockSize;
    calculateGrid(costWidth, costHeight, gridSize, blockSize);

    ::edgeCostMap<<<gridSize, blockSize>>>(d_rgb, sourceWidth, sourceHeight, channels, d_cost, costWidth, costHeight);

    checkKernelError("Edge Cost Map");
}
