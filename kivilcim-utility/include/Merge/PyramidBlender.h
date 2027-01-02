#ifndef KIVILCIM_UTILITY_MERGE_PYRAMIDBLENDER_H
#define KIVILCIM_UTILITY_MERGE_PYRAMIDBLENDER_H

#include "Cuda/CudaBuffer.cuh"
#include "Merge/ImageAligner.h"

#include <cstddef>
#include <vector>

namespace Kutil {

    // Kareleri Laplace piramidinde maskeleriyle karıştırır: ek yerleri görünmez. Kareler sırayla eklenir, bellekte tutulmaz.
    // normalize: maskelerin toplamı 1 olmak zorunda değildir, her katta toplama bölünür (toplam 0 ise siyah kalır).
    class PyramidBlender {
    public:
        using Buffer = Kivilcim::Core::Cuda::CudaBuffer<float>;

        void begin(int width, int height, bool normalize);
        // Sıradaki karenin maskesi: add'den önce doldurulur (width x height).
        [[nodiscard]] Buffer& mask() { return levels.front().mask; }
        void add(const Buffer& rgb);
        // Sonuç, RGB (begin'den beri eklenenler). Aynı karelerle ikinci kez çağrılmaz.
        const Buffer& finish();
        void release();

        [[nodiscard]] bool started() const { return !levels.empty(); }
        [[nodiscard]] static std::size_t memoryNeeded(int width, int height, bool normalize);

        // Kareyi hedefin çerçevesine getirir (RGB, aynı boyut).
        static void warp(const Buffer& source, Buffer& target, int width, int height, const Similarity& transform, float gain);

    private:
        struct Layer {
            int width = 0, height = 0;
            Buffer image, mask, sum, weight;    // en ince katta image yok; weight yalnızca normalize'da
        };
        std::vector<Layer> levels;
        Buffer upsampled;
        bool normalizing = false;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MERGE_PYRAMIDBLENDER_H
