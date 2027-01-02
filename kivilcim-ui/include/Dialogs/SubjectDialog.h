#ifndef KIVILCIM_UI_DIALOGS_SUBJECTDIALOG_H
#define KIVILCIM_UI_DIALOGS_SUBJECTDIALOG_H

#include "Data/WorkspaceStateData.h"
#include "Processing/SubjectJob.h"
#include "imgui.h"

namespace Kui {

    class AdjustmentPipeline;
    class LayerStack;

    // "Konuyu seç" ve "Arka planı sil". Model kurulu değilse boyutunu söyleyip indirme onayı ister ve kapanır: indirme köşede
    // sürer (ModelDownloadCard). Kuruluysa ilerlemeyi gösterir ve kendiliğinden kapanır.
    //   Konuyu seç    : görünen görüntünün konusu piksel seçimi olur (var olan seçimin yerine).
    //   Arka planı sil: seçili katmanın kopyası maskelenip üstüne eklenir, özgünü gizlenir (silinmez). Tek geri alma adımı.
    class SubjectDialog {
    public:
        static void request(Kdata::WorkspaceStateData& state, Kdata::SubjectAction action);
        [[nodiscard]] static bool canRemoveBackground(const Kdata::LayerData& layers);

        void render(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline, ImGuiID viewportId);

        SubjectJob job;

    private:
        static constexpr const char* POPUP_ID = "##Subject";

        bool opened = false;
        int layerId = -1;
        int width = 0, height = 0;

        bool begin(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline);
        void applySelection(Kdata::WorkspaceStateData& state);
        bool applyCutout(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline);
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_SUBJECTDIALOG_H
