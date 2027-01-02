#ifndef KIVILCIM_UI_DIALOGS_SUBJECTDIALOG_H
#define KIVILCIM_UI_DIALOGS_SUBJECTDIALOG_H

#include "Data/WorkspaceStateData.h"
#include "Inference/ModelStore.h"
#include "Processing/DepthJob.h"
#include "Processing/SubjectJob.h"
#include "Depth/DepthLayerDocument.h"
#include "imgui.h"

#include <memory>

namespace Kui {

    class AdjustmentPipeline;
    class LayerStack;

    // Yapay zekâ işleri: "Konuyu seç", "Arka planı sil", "Derinliği çıkar". Model kurulu değilse boyutunu söyleyip indirme onayı ister ve kapanır: indirme köşede
    // sürer (ModelDownloadCard). Kuruluysa ilerlemeyi gösterir ve kendiliğinden kapanır.
    //   Konuyu seç    : görünen görüntünün konusu piksel seçimi olur (var olan seçimin yerine).
    //   Arka planı sil: seçili katmanın kopyası maskelenip üstüne eklenir, özgünü gizlenir (silinmez). Tek geri alma adımı.
    //   Derinliği çıkar: fiziksel katman eklenir; derinlikli ayarlar, ışık ve hareketli fotoğraf onu kullanır. Belgede fiziksel
    //                    katman varsa onun düzenleyicisi açılır (yeniden çıkarma oradadır).
    class SubjectDialog {
    public:
        static void request(Kdata::WorkspaceStateData& state, Kdata::SubjectAction action);
        [[nodiscard]] static bool canRemoveBackground(const Kdata::LayerData& layers);
        [[nodiscard]] static const Kinfer::ModelInfo& modelFor(Kdata::SubjectAction action);
        // Derinlik kullanan ayarın altındaki öneri; belgede fiziksel katman varsa çizilmez.
        static void depthOffer(Kdata::WorkspaceStateData& state);

        void render(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline, ImGuiID viewportId);

        SubjectJob job;
        DepthJob depthJob;

    private:
        static constexpr const char* POPUP_ID = "##Subject";

        bool opened = false;
        int layerId = -1;
        int width = 0, height = 0;
        std::unique_ptr<Kdepth::DepthLayerDocument> depthDocument;      // derinliği çıkarılan, henüz katman olmamış belge

        bool begin(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline);
        bool beginDepth(const AdjustmentPipeline& pipeline);
        bool applyDepth(Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        void applySelection(Kdata::WorkspaceStateData& state);
        bool applyCutout(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline);
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_SUBJECTDIALOG_H
