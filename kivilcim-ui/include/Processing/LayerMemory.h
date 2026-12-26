#ifndef KIVILCIM_UI_PROCESSING_LAYERMEMORY_H
#define KIVILCIM_UI_PROCESSING_LAYERMEMORY_H

#include "Data/LayerData.h"

#include <cstddef>

namespace Kui {

    class LayerStack;
    class WorkspaceHistory;

    // Ek belleğin katman tarafı: VRAM azalınca hangi piksel tamponu RAM'e iner, yer açılınca hangisi döner.
    //
    // İnme sırası: yalnızca geçmişin tuttuğu tamponlar (şu anki adıma en uzak önce), gizli katmanlar, son çare olarak
    // seçili olmayan görünür katmanlar (önizleme küçültülmüş kopyadan çizildiği için kayıp azdır). Tampon yerinde
    // taşınır (CudaBuffer::moveTo); süren bir vuruş ya da işlem tamponu ayrıca tutuyorsa ona dokunulmaz.
    class LayerMemory {
    public:
        // Kare başında, araçlar çalışmadan önce: karede en çok bir tampon taşır.
        static void update(const Kdata::LayerData& layers, const LayerStack& layerStack, const WorkspaceHistory& history);

        // İstenen kadar VRAM boşaltmaya çalışır; boşaltılan bayt (Kcore::GpuMemory boşaltıcısı).
        static std::size_t reclaim(std::size_t bytes, const Kdata::LayerData& layers, const LayerStack& layerStack,
                                   const WorkspaceHistory& history, bool includeVisible = false, int maxBuffers = 0);

        // Yalnızca geçmişin tuttuğu tamponların VRAM'deki boyutu; historyOnlyHost verilirse RAM'deki boyutu.
        static std::size_t historyBytes(const LayerStack& layerStack, const WorkspaceHistory& history,
                                        std::size_t* historyOnlyHost = nullptr);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_LAYERMEMORY_H
