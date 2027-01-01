#ifndef KIVILCIM_UI_PROCESSING_PAINTPIPELINE_H
#define KIVILCIM_UI_PROCESSING_PAINTPIPELINE_H

#include "Data/WorkspaceStateData.h"
#include "Paint/BrushStroke.h"
#include "Processing/LayerStack.h"
#include "Processing/LiquifyPipeline.h"

#include <memory>

namespace Kui {

    class SelectionPipeline;

    // Tuvalin fırça / silgi girdisini (Kdata::CanvasStroke) piksel katmanına ya da düzenlenen maskeye işler;
    // maske isteklerini (Kdata::MaskRequest) de burası uygular (Kui::MaskOperations).
    //
    // Hedef: seçili piksel katmanı. Arka plan, fiziksel veya metin katmanı
    // seçiliyse fırça üstüne yeni piksel katmanı açar; silgi yalnızca piksel
    // katmanında çalışır. Kilitli katmana boyanmaz. Vuruş başında katmanın
    // içeriği kopyalanır (LayerStack::beginPixelWrite); vuruş bitince
    // WorkspaceHistory bunu tek geri alma adımı olarak yakalar. Seçim varsa
    // boya yalnızca seçimin içine (yumuşatmasıyla) düşer.
    class PaintPipeline {
    public:
        // projectWidth: fırça yarıçapı proje pikseli cinsindendir, katman (belge) pikseline ölçeklenir.
        bool update(Kdata::WorkspaceStateData& state, LayerStack& layerStack,
                    const SelectionPipeline& selection, int projectWidth);
        void cancel();

    private:
        Kutil::BrushStroke stroke;
        LiquifyPipeline liquify;
        std::shared_ptr<const LayerStack::PixelBuffer> strokeBase;     // vuruş öncesi içerik
        std::shared_ptr<const LayerStack::PixelBuffer> strokeTarget;   // yazılan kopya (vuruş boyunca canlı tutulur)
        int strokeLayerId = -1;
        int strokeMaskId = 0;                                          // maskeye boyanıyorsa

        // Maske düzenleme modunda vuruş seçili maskeye gider (piksel katmanı açılmaz).
        bool beginMaskStroke(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const SelectionPipeline& selection, int projectWidth);

        static int resolveTarget(Kdata::WorkspaceStateData& state, LayerStack& layerStack, Kdata::CanvasTool tool);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_PAINTPIPELINE_H
