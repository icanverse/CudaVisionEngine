#ifndef KIVILCIM_LIGHTING_LIGHTING_LIGHTINGRENDERER_H
#define KIVILCIM_LIGHTING_LIGHTING_LIGHTINGRENDERER_H

#include "Cuda/CudaBuffer.cuh"
#include "Lighting/LightTypes.h"

namespace Klight {

    // Derinlik haritasından sanal ışıklandırma (GPU).
    //
    // Derinlik (1 = yakın, 0 = uzak) önce Gauss ile yumuşatılır (surfaceSmoothing),
    // sonra yüksekliğe çevrilir (reliefHeight); yüzey normali merkezi farklarla
    // bulunur ve eğimi sınırlanır (siluetteki derinlik sıçramaları dik duvar olmaz). Her piksel için ortam + dağınık (N·L) +
    // parlama (Blinn-Phong) hesaplanır; gölge açıksa ışık yönünde derinlik
    // haritası üzerinde ışın yürütülür (yumuşak yükseklik alanı gölgesi).
    //
    // Çıktı derinlikle aynı boyut ve satır düzenindedir (satır 0 alt kenar):
    //   shade    : RGB çarpan (altındaki görüntü bununla çarpılır)
    //   specular : RGB eklenen parlama
    class LightingRenderer {
    public:
        static constexpr int MAX_LIGHTS = 16;

        // d_depth: width × height float derinlik (VRAM, satır 0 alt kenar).
        bool render(const float* d_depth, int width, int height, const LightingSettings& settings);

        [[nodiscard]] const float* shade() const noexcept { return shadeBuffer.data(); }
        [[nodiscard]] const float* specular() const noexcept { return specularBuffer.data(); }
        [[nodiscard]] int getWidth() const noexcept { return width; }
        [[nodiscard]] int getHeight() const noexcept { return height; }
        [[nodiscard]] bool isReady() const noexcept { return width > 0 && !shadeBuffer.empty(); }

        void release();

    private:
        int width = 0;
        int height = 0;
        Kivilcim::Core::Cuda::CudaBuffer<float> shadeBuffer;
        Kivilcim::Core::Cuda::CudaBuffer<float> specularBuffer;
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> lightBuffer;   // GpuLight dizisi
        Kivilcim::Core::Cuda::CudaBuffer<float> surfaceBuffer;         // yumuşatılmış derinlik
        Kivilcim::Core::Cuda::CudaBuffer<float> scratchBuffer;         // yatay geçiş ara sonucu
        Kivilcim::Core::Cuda::CudaBuffer<float> kernelBuffer;          // Gauss ağırlıkları

        // Derinliği yumuşatır; yumuşatma kapalıysa d_depth'i döndürür.
        const float* smoothSurface(const float* d_depth, float sigmaRatio);   // sigma = oran × genişlik
    };

} // namespace Klight

#endif // KIVILCIM_LIGHTING_LIGHTING_LIGHTINGRENDERER_H
