#ifndef KIVILCIM_UTILITY_TRANSFORM_LAYERRESAMPLER_H
#define KIVILCIM_UTILITY_TRANSFORM_LAYERRESAMPLER_H

#include "Cuda/CudaBuffer.cuh"
#include "Transform/LayerTransform.h"

namespace Kutil {

    // Dönüştürülmüş katmanı hedef boyutta üretir (GPU, tek örnekleme: kaynak → sonuç).
    //
    // Ölçek ve döndürmede ters matris kullanılır. Bükmede katman ince bir üçgen ağına bölünür, ağ ileri eşlemle tuvale
    // taşınır ve her piksel onu örten üçgenin ters matrisini kullanır; üst üste binen yerde sonraki üçgen üsttedir.
    // Süzgeç: büyütmede bikübik (Catmull-Rom), küçültmede piksel alanı kadar çoklu örnek. Renk alfa ağırlıklıdır.
    // Kaynağın dışı saydamdır; maskede kenar değeri uzar.
    //
    // bottomUp: satır 0 görüntünün alt kenarı (GPU tamponları); false: üst kenarı (betik resimleri).
    class LayerResampler {
    public:
        void rgba8(const unsigned char* source, int sourceWidth, int sourceHeight, unsigned char* target, int width,
                   int height, const TransformChain& chain, bool bottomUp = true);
        void rgbaFloat(const float* source, int sourceWidth, int sourceHeight, float* target, int width, int height,
                       const TransformChain& chain, bool bottomUp = true);
        void mask8(const unsigned char* source, int sourceWidth, int sourceHeight, unsigned char* target, int width,
                   int height, const TransformChain& chain, bool bottomUp = true);
        void maskFloat(const float* source, int sourceWidth, int sourceHeight, float* target, int width, int height,
                       const TransformChain& chain, bool bottomUp = true);

        // Tuval uzayındaki maskeyi (seçim, fırça kapsaması) katmanın kendi piksellerine taşır (ileri eşlem, dışı 0).
        void canvasMaskToLayer(const unsigned char* canvasMask, int canvasWidth, int canvasHeight, unsigned char* layerMask,
                               int width, int height, const TransformChain& chain);

        // Saydam olmayan piksellerin normalize kutusu (y aşağı). Katman boşsa false.
        static bool contentBounds(const unsigned char* rgba, int width, int height, float& left, float& top, float& right, float& bottom);

        void release();

    private:
        Kivilcim::Core::Cuda::CudaBuffer<float> matrices;        // üçgen başına 6: hedef piksel → kaynak piksel
        Kivilcim::Core::Cuda::CudaBuffer<float> corners;         // üçgen başına 6: hedef piksel köşeleri
        Kivilcim::Core::Cuda::CudaBuffer<int> jobs;              // {üçgen, döşeme x, döşeme y}
        Kivilcim::Core::Cuda::CudaBuffer<int> owner;             // piksel → üçgen (-1: yok)

        // Döndürülen dizi dolu; affine ise tek matris ve owner kullanılmaz.
        bool prepare(int sourceWidth, int sourceHeight, int width, int height, const TransformChain& chain, bool extend,
                     float affine[6]);
        template <typename Pixel, int CHANNELS>
        void resample(const Pixel* source, int sourceWidth, int sourceHeight, Pixel* target, int width, int height,
                      const TransformChain& chain, bool bottomUp);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TRANSFORM_LAYERRESAMPLER_H
