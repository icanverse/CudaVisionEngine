// Programın bu kart için derlenmiş GPU kodu içerip içermediğini sınayan boş kernel.
// Kernel, programın geri kalanıyla aynı mimari listesiyle derlenir; uyumlu bir makine kodu
// ya da PTX yoksa cudaFuncGetAttributes cudaErrorNoKernelImageForDevice döndürür.

#include <cuda_runtime.h>

namespace Kcore::detail {

__global__ void gpuProbeKernel(int* value) {
    if (value != nullptr) *value = 1;
}

cudaError_t probeKernelImage() {
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, gpuProbeKernel);
}

} // namespace Kcore::detail
