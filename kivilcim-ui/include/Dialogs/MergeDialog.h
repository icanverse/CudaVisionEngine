#ifndef KIVILCIM_UI_DIALOGS_MERGEDIALOG_H
#define KIVILCIM_UI_DIALOGS_MERGEDIALOG_H

#include "Data/WorkspaceStateData.h"
#include "Processing/MergeJob.h"
#include "imgui.h"

#include <string>
#include <vector>

namespace Kui {

    // Dosya › Birleştir: odak birleştirme, HDR, panorama (EditorData::mergeKind). Araçlar uygulamadadır, OZELLIK birlestirme bildiren eklenti kuruluyken görünür.
    class MergeDialog {
    public:
        static constexpr const char* PLUGIN_ID = "kivilcim.birlestirme";

        [[nodiscard]] static bool available();
        static void open(Kdata::WorkspaceStateData& state, Kdata::MergeKind kind);
        static void openPluginPage(Kdata::WorkspaceStateData& state);

        // Sonuç hazır olduğunda dosyanın yolunu döndürür (yeni belge olarak açılır); yoksa boş.
        std::string render(Kdata::WorkspaceStateData& state, ImGuiID viewportId);

        void setFiles(std::vector<std::string> paths);

    private:
        static constexpr const char* POPUP_ID = "##MergeFrames";

        bool opened = false;
        bool option = true;     // kareleri hizala; panoramada boş kenarları kırp
        std::vector<std::string> files;
        MergeJob job;

        bool pickFiles();
        void renderFiles();
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_MERGEDIALOG_H
