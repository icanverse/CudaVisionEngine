#ifndef KIVILCIM_UI_DIALOGS_FOCUSSTACKDIALOG_H
#define KIVILCIM_UI_DIALOGS_FOCUSSTACKDIALOG_H

#include "Data/WorkspaceStateData.h"
#include "Processing/FocusStackJob.h"
#include "imgui.h"

#include <string>
#include <vector>

namespace Kui {

    // Dosya › Birleştir › Odak birleştirme. Araç uygulamadadır, OZELLIK birlestirme bildiren eklenti kuruluyken görünür.
    class FocusStackDialog {
    public:
        static constexpr const char* PLUGIN_ID = "kivilcim.birlestirme";

        [[nodiscard]] static bool available();
        static void openPluginPage(Kdata::WorkspaceStateData& state);

        // Sonuç hazır olduğunda dosyanın yolunu döndürür (yeni belge olarak açılır); yoksa boş.
        std::string render(Kdata::WorkspaceStateData& state, ImGuiID viewportId);

        void setFiles(std::vector<std::string> paths);

    private:
        static constexpr const char* POPUP_ID = "##FocusStack";

        bool opened = false;
        bool align = true;
        std::vector<std::string> files;
        FocusStackJob job;

        bool pickFiles();
        void renderFiles();
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_FOCUSSTACKDIALOG_H
