#ifndef KIVILCIM_UTILITY_TRANSFORM_WARPSAMPLER_H
#define KIVILCIM_UTILITY_TRANSFORM_WARPSAMPLER_H

#include "Cuda/CudaBuffer.cuh"
#include "Transform/WarpField.h"

namespace Kutil {

    // Sıvılaştırma alanını görüntüye uygular (GPU). Kaynak ve hedef aynı boyutta, ayrı tamponlardır; satır 0 alt kenar.
    // Kayması olmayan pikseller bit bit aynı kalır. Süzgeç bikübiktir, sıkışan yerde çoklu örnek alınır.
    class WarpSampler {
    public:
        void rgba8(const unsigned char* source, unsigned char* target, int width, int height, const WarpField& field);     // dışı saydam
        void rgbFloat(const float* source, float* target, int width, int height, const WarpField& field);                  // dışı kenar rengi

    private:
        Kivilcim::Core::Cuda::CudaBuffer<float> offsets;
        std::uint64_t uploaded = 0;     // offsets'in sürümü

        void upload(const WarpField& field);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TRANSFORM_WARPSAMPLER_H
