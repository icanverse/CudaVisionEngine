#ifndef KIVILCIM_UI_PROCESSING_CLIPBOARDPIPELINE_H
#define KIVILCIM_UI_PROCESSING_CLIPBOARDPIPELINE_H

#include "Cuda/CudaBuffer.cuh"
#include "Data/WorkspaceStateData.h"
#include "Processing/LayerStack.h"

#include <memory>
#include <vector>

namespace Kui {

    class AdjustmentPipeline;
    class SelectionPipeline;

    // Seçimle kopyala / kes / yapıştır / sil ve taşıma aracı.
    //
    // Kaynak seçili katmandır; seçim varsa yalnızca seçili alan (yumuşatmasıyla)
    // alınır. Piksel katmanında kes ve taşı gerçekten boşluk açar; arka plan ve
    // metin katmanı değişmez (kopyala gibi davranır), taşınan parça yeni katmana
    // gider. Yapıştır içeriği yerinde, yeni bir piksel katmanı olarak ekler.
    // Fiziksel (DEPTH) katmandan alınmaz. Pano katmanlarla aynı (belge) boyuttadır.
    class ClipboardPipeline {
    public:
        // Seçili katman kesilebilir mi (piksel katmanı, kilitsiz)?
        static bool canRemove(const Kdata::WorkspaceStateData& state);

        ClipboardPipeline();
        ~ClipboardPipeline();

        // Pano eylemleri (Kdata::InstantAction: COPY, CUT, PASTE, COPY_TO_LAYER, CUT_TO_LAYER, ACTION_DELETE).
        void handleAction(Kdata::WorkspaceStateData& state, LayerStack& layerStack,
                          AdjustmentPipeline& adjustments, const SelectionPipeline& selection);

        // Taşıma aracının sürükleme girdisi (Kdata::MoveInput).
        void updateMove(Kdata::WorkspaceStateData& state, LayerStack& layerStack,
                        AdjustmentPipeline& adjustments, const SelectionPipeline& selection);

        [[nodiscard]] bool hasContent() const { return hasClipboard; }
        void release();

    private:
        using Buffer = Kivilcim::Core::Cuda::CudaBuffer<unsigned char>;

        Buffer clipboard;
        int clipboardWidth = 0;
        int clipboardHeight = 0;
        bool hasClipboard = false;

        // Taşıma oturumu
        bool moving = false;
        int moveLayerId = -1;
        Buffer moveRemainder;      // katmanın taşınan parça çıkarılmış hali
        Buffer moveFloating;       // taşınan parça
        LayerStack::PixelBuffer* moveTarget = nullptr;
        std::shared_ptr<const LayerStack::PixelBuffer> moveTargetKeep;
        std::vector<Kutil::SelectionShape> moveStartShapes;

        // Seçili katmanın (seçimle maskelenmiş) piksellerini out'a alır.
        static bool capture(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack,
                            AdjustmentPipeline& adjustments, const unsigned char* mask, Buffer& out);
        // Seçili katman ya da içinde olduğu gruplardan biri dönüştürülmüş mü?
        static bool isTransformed(const Kdata::WorkspaceStateData& state);
        static bool removeSelected(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const unsigned char* mask);
        static int pasteAsLayer(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const Buffer& pixels);
        void cancelMove();
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_CLIPBOARDPIPELINE_H
