#ifndef KIVILCIM_UI_PROCESSING_RETOUCHPIPELINE_H
#define KIVILCIM_UI_PROCESSING_RETOUCHPIPELINE_H

#include "Data/WorkspaceStateData.h"
#include "Paint/BrushStroke.h"
#include "Processing/LayerStack.h"
#include "Retouch/ContentFill.h"
#include "Retouch/HealBlend.h"

#include <memory>

namespace Kui {

    class AdjustmentPipeline;
    class SelectionPipeline;

    // Klonlama, iyileştirme ve içeriğe duyarlı doldurma.
    //
    // Sonuç her zaman bir rötuş katmanına yazılır (Kdata::Layer::isRetouch); özgün görüntü ve diğer katmanlar
    // değişmez. Seçili katman rötuş katmanı değilse hemen üstündeki kullanılır, yoksa yenisi açılır. Örneklenen
    // görüntü vuruş başında belge çözünürlüğünde üretilir (AdjustmentPipeline::sampleAt); varsayılan kapsam
    // rötuş katmanı ve altıdır. İyileştirmede vuruş sürerken klonun (kendiliğinden kaynakta: boyanan alanın)
    // önizlemesi görünür, bırakınca dikişsiz karıştırma ya da doldurma çalışır.
    class RetouchPipeline {
    public:
        // PaintPipeline'dan önce çağrılır; rötuş aracının vuruşunu tüketir. Katman değiştiyse true.
        bool update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& adjustments,
                    const SelectionPipeline& selection);
        void release();

    private:
        using Buffer = Kivilcim::Core::Cuda::CudaBuffer<unsigned char>;

        Kutil::BrushStroke stroke;
        Kutil::HealBlend healer;
        Kutil::ContentFill filler;
        Buffer sample;
        std::shared_ptr<const LayerStack::PixelBuffer> base;
        std::shared_ptr<const LayerStack::PixelBuffer> targetKeep;
        LayerStack::PixelBuffer* target = nullptr;
        Kdata::CanvasTool strokeTool = Kdata::CanvasTool::NONE;
        bool automatic = false;
        int offsetX = 0;
        int offsetY = 0;

        void cancel();
        // Yazılacak rötuş katmanını seçer ya da açar; kimliği, yoksa -1.
        static int resolveLayer(Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        // Katmanı ve örneği hazırlar: base, target, sample.
        bool prepare(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& adjustments);
        bool begin(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& adjustments, const SelectionPipeline& selection);
        void finish(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack, const SelectionPipeline& selection);
        bool fillSelection(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& adjustments,
                           const SelectionPipeline& selection);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_RETOUCHPIPELINE_H
