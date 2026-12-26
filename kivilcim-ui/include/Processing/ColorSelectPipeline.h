#ifndef KIVILCIM_UI_PROCESSING_COLORSELECTPIPELINE_H
#define KIVILCIM_UI_PROCESSING_COLORSELECTPIPELINE_H

#include "Cuda/CudaBuffer.cuh"
#include "Data/WorkspaceStateData.h"
#include "Mask/ColorSelection.h"

#include <vector>

namespace Kui {

    class AdjustmentPipeline;
    class LayerStack;

    // Sihirli değnek ve renk aralığı: tuvalin tıklamasını (Kdata::ColorSelectInput) belge çözünürlüğünde seçim
    // şekline çevirir. Son tıklama oturum olarak tutulur: tolerans ya da kip değişince aynı seçim yenilenir.
    class ColorSelectPipeline {
    public:
        void update(Kdata::WorkspaceStateData& state, const LayerStack& layerStack, AdjustmentPipeline& adjustments);
        void reset();

    private:
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> pixels;          // tıklama anındaki görüntü (RGBA8, belge boyutu)
        int width = 0;
        int height = 0;
        std::vector<Kutil::ColorSeed> seeds;
        std::vector<Kutil::SelectionShape> before;                       // tıklamadan önceki seçim
        Kutil::SelectionOperation operation = Kutil::SelectionOperation::REPLACE;
        std::shared_ptr<const Kutil::SelectionRaster> last;              // oturumun ürettiği parça
        Kdata::ColorSelectContext used;

        void apply(Kdata::WorkspaceStateData& state);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_COLORSELECTPIPELINE_H
