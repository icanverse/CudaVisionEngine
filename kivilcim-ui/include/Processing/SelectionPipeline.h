#ifndef KIVILCIM_UI_PROCESSING_SELECTIONPIPELINE_H
#define KIVILCIM_UI_PROCESSING_SELECTIONPIPELINE_H

#include "Cuda/CudaBuffer.cuh"
#include "Data/WorkspaceStateData.h"
#include "Mask/SelectionMask.h"

#include <memory>

class CudaDynamicTexture;

namespace Kui {

    // Çalışma alanının aktif seçimi: Kdata::SelectionData şekillerinden katmanlarla
    // aynı (belge) boyutta GPU maskesi üretir (Kutil::SelectionMask) ve tuval kaplamasını
    // (koyulaşan dışarısı + yürüyen karıncalar) bir dokuya yazar.
    //
    // Maske yalnızca şekiller veya yumuşatma değişince yeniden üretilir; kaplama
    // karınca animasyonu için saniyede birkaç kez yenilenir.
    class SelectionPipeline {
    public:
        static constexpr int MAX_OVERLAY_SIDE = 1024;

        SelectionPipeline();
        ~SelectionPipeline();

        SelectionPipeline(const SelectionPipeline&) = delete;
        SelectionPipeline& operator=(const SelectionPipeline&) = delete;

        // sourceWidth: tam çözünürlüklü görüntünün genişliği (yumuşatma kaynak pikseli cinsindendir).
        void initialize(int proxyWidth, int proxyHeight, int sourceWidth);
        void release();

        // Maskeyi ve kaplamayı günceller; state.selection.overlayTextureId'yi doldurur.
        void update(Kdata::WorkspaceStateData& state, float deltaTime);

        [[nodiscard]] bool hasSelection() const { return !mask.empty(); }
        // Yumuşatılmış seçim maskesi (initialize'daki boyut, satır 0 alt kenar). Seçim yoksa nullptr.
        [[nodiscard]] const unsigned char* maskData() const { return mask.data(); }

        // Kaynak pikseli cinsinden yumuşatmayı proxy pikseline çevirir.
        [[nodiscard]] static float featherToProxy(float sourceFeather, int proxyWidth, int sourceWidth);

    private:
        Kutil::SelectionMask mask;
        Kivilcim::Core::Cuda::CudaBuffer<float> overlay;     // RGBA, 0-255
        std::unique_ptr<CudaDynamicTexture> overlayTexture;

        int proxyWidth = 0;
        int proxyHeight = 0;
        int sourceWidth = 0;
        int overlayWidth = 0;
        int overlayHeight = 0;

        float antsTime = 0.0f;
        int antsPhase = -1;
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_SELECTIONPIPELINE_H
