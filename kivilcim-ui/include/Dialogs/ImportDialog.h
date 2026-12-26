#ifndef KIVILCIM_UI_DIALOGS_IMPORTDIALOG_H
#define KIVILCIM_UI_DIALOGS_IMPORTDIALOG_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

#include <string>

namespace Kui {

    // Dosya › İçe aktar. ExclusiveEditor::IMPORT_DIALOG iken önce dosya seçici, ardından çalışma alanının
    // ortasında "katman mı, yeni sayfa mı" penceresi açılır. Onaylanınca true döner; seçim
    // EditorData::importCtx'tedir, içe aktarmayı MainUI yapar.
    class ImportDialog {
    public:
        bool render(Kdata::WorkspaceStateData& state, ImGuiID viewportId);

        // İçe aktarma başarısızsa pencere açık kalır ve hata gösterilir.
        void reportFailure(const std::string& message) { error = message; }
        void close(Kdata::WorkspaceStateData& state);

    private:
        static constexpr const char* POPUP_ID = "##ImportDialog";

        bool pickFiles(Kdata::WorkspaceStateData& state);   // iptal edilirse false
        void loadPreview(const std::string& path);
        void releasePreview();

        bool opened = false;
        std::string error;
        unsigned int previewTexture = 0;
        int previewWidth = 0;       // görselin kendi boyutu
        int previewHeight = 0;
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_IMPORTDIALOG_H
