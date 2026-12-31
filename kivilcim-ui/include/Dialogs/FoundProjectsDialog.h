#ifndef KIVILCIM_UI_DIALOGS_FOUNDPROJECTSDIALOG_H
#define KIVILCIM_UI_DIALOGS_FOUNDPROJECTSDIALOG_H

#include "Persistence/ProjectFinder.h"
#include "imgui.h"

#include <vector>

namespace Kui {

    // Diskte duran ama listede olmayan projeler için soru penceresi (başlangıç ekranının ortasında).
    class FoundProjectsDialog {
    public:
        enum class Choice { NONE, CONFIRM, LATER };

        void open(std::vector<FoundProject> projects);
        [[nodiscard]] bool isOpen() const { return shown; }
        Choice render(ImGuiID viewportId);
        // CONFIRM sonrası: eklenecekler (true) ya da eklenmeyecekler (false).
        [[nodiscard]] std::vector<FoundProject> chosen(bool selected) const;
        void release();     // küçük resimler (GL bağlamı kapanmadan)

    private:
        static constexpr const char* POPUP_ID = "##FoundProjects";

        struct Row {
            FoundProject found;
            bool selected = true;
            bool previewRead = false;
            unsigned int texture = 0;
            float aspect = 1.0f;
        };
        std::vector<Row> rows;
        bool shown = false;
        bool openRequested = false;

        void readPreview(Row& row);
        void renderRow(Row& row, bool& previewReadThisFrame);
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_FOUNDPROJECTSDIALOG_H
