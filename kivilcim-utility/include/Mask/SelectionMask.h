#ifndef KIVILCIM_UTILITY_MASK_SELECTIONMASK_H
#define KIVILCIM_UTILITY_MASK_SELECTIONMASK_H

#include "Cuda/CudaBuffer.cuh"
#include "Mask/SelectionShape.h"
#include "Roi/RoiRect.h"

#include <cstdint>
#include <vector>

namespace Kutil {

    // Seçim şekillerinden GPU'da üretilen 8 bit maske (0 = seçili değil, 255 = seçili).
    //
    // Şekiller sırasıyla birleştirilir (yeni / ekle / çıkar / kesişim); kenarlar
    // piksel başına 2×2 örnekle yumuşak rasterleştirilir. Yumuşatma (feather)
    // sert maskeye üç geçişli kutu bulanıklığıyla (Gauss yaklaşımı) uygulanır.
    // Tampon düzeni görüntü tamponlarıyla aynıdır: flipRows true ise satır 0
    // görüntünün alt kenarıdır (proxy ve katmanlar böyle saklanır).
    class SelectionMask {
    public:
        SelectionMask() = default;
        SelectionMask(const SelectionMask&) = delete;
        SelectionMask& operator=(const SelectionMask&) = delete;
        SelectionMask(SelectionMask&&) noexcept = default;
        SelectionMask& operator=(SelectionMask&&) noexcept = default;

        // Boyut değişirse tamponlar yeniden ayrılır ve maske boşalır.
        void resize(int width, int height);
        void release();

        // Şekiller veya yumuşatma (maske pikseli) değiştiyse maskeyi günceller.
        // Yalnızca yumuşatma değiştiyse rasterleştirme atlanır. Güncellendiyse true.
        bool update(const std::vector<SelectionShape>& shapes, float featherRadius, bool flipRows = true);

        [[nodiscard]] bool empty() const noexcept { return !hasShapes; }
        [[nodiscard]] int getWidth() const noexcept { return width; }
        [[nodiscard]] int getHeight() const noexcept { return height; }

        // Yumuşatılmış maske (yumuşatma 0 ise sert maske). Seçim yoksa nullptr.
        [[nodiscard]] const unsigned char* data() const noexcept;
        [[nodiscard]] const unsigned char* hardData() const noexcept;

        // Seçili alanın piksel sınırı (yumuşatma payı dahil, görüntü koordinatı, y aşağı).
        [[nodiscard]] RoiRect bounds() const noexcept { return boundsRect; }

        // Tuval üstü kaplama: seçilmeyen alan koyulaşır, kenarda yürüyen karıncalar.
        // Çıktı overlayWidth × overlayHeight float RGBA (0-255), maskeyle aynı satır düzeni.
        void renderOverlay(float* d_rgba, int overlayWidth, int overlayHeight,
                           int antsPhase, float dimOpacity) const;

    private:
        int width = 0;
        int height = 0;
        bool hasShapes = false;
        float appliedFeather = -1.0f;
        std::uint64_t shapesSignature = 0;
        RoiRect boundsRect;

        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> hardMask;
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> softMask;
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> scratch;
        Kivilcim::Core::Cuda::CudaBuffer<float> points;

        void rasterize(const std::vector<SelectionShape>& shapes, bool flipRows);
        void feather(float radius);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MASK_SELECTIONMASK_H
