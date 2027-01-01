#ifndef KIVILCIM_DEPTH_DEPTH_PARALLAXPHOTO_H
#define KIVILCIM_DEPTH_DEPTH_PARALLAXPHOTO_H

#include "Cuda/CudaBuffer.cuh"
#include "Depth/DepthMap.h"

#include <vector>

namespace Kdepth {

    // Sanal kamera. Kaymalar görüntünün uzun kenarının oranıdır (y yukarı).
    struct ParallaxCamera {
        float x = 0.0f;
        float y = 0.0f;
        float zoom = 0.0f;      // yakın katmanın büyümesi; uzak daha az büyür
        float margin = 0.0f;    // hareket boyunca en büyük kayma: kenarlar görünmesin diye baştan bu kadar büyütülür
    };

    // 2,5B hareketli fotoğraf: derinlik haritasıyla tek fotoğraf, kamera oynuyormuş gibi çizilir.
    //
    // Yakındaki nesnenin arkasından açılan yer, nesnenin çevresindeki arka planın aynalanmasıyla önceden doldurulmuş
    // ikinci bir levhadan okunur. Görüntüler float RGBA, satır 0 alt kenar. Hata: exception.
    class ParallaxPhoto {
    public:
        // overlay: doluysa fotoğrafın üstünde sabit duran yazı ve şekiller (aynı boyut, düz alfa).
        void prepare(const std::vector<float>& rgba, int width, int height, const DepthMap& depth, const std::vector<float>& overlay = {});

        // Kareyi çizer; sonuç GPU'da RGBA float (prepare'daki boyut).
        const float* render(const ParallaxCamera& camera);

        [[nodiscard]] bool isReady() const { return width > 0; }
        [[nodiscard]] int getWidth() const { return width; }
        [[nodiscard]] int getHeight() const { return height; }
        void release();

    private:
        int width = 0, height = 0;
        int mapWidth = 0, mapHeight = 0;
        Kivilcim::Core::Cuda::CudaBuffer<float> color, over, frame;
        Kivilcim::Core::Cuda::CudaBuffer<float> front;              // derinlik
        Kivilcim::Core::Cuda::CudaBuffer<float> plate, plateDepth;  // nesnelerin arkası (harita boyutunda)
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_PARALLAXPHOTO_H
