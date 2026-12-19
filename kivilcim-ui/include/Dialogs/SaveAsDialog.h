#ifndef KIVILCIM_UI_DIALOGS_SAVEASDIALOG_H
#define KIVILCIM_UI_DIALOGS_SAVEASDIALOG_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

#include <string>

namespace Kui {

    // Dosya › Farklı kaydet. ExclusiveEditor::SAVE_AS_DIALOG iken çalışma
    // alanının ortasında açılır: önizleme, proje adı, konum (klasör seçici),
    // "kopyayla devam et". Onaylanınca true döner; ayarlar
    // EditorData::saveAsCtx'tedir, kaydı MainUI yapar ve sonucu bildirir.
    class SaveAsDialog {
    public:
        bool render(Kdata::WorkspaceStateData& state, ImGuiID viewportId, unsigned int previewTexture);

        // Kayıt başarısızsa pencere açık kalır ve hata gösterilir.
        void reportFailure(const std::string& message) { error = message; }
        void close(Kdata::WorkspaceStateData& state);

    private:
        static constexpr const char* POPUP_ID = "##SaveAsDialog";

        bool opened = false;
        char nameBuffer[256] = {};
        std::string error;
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_SAVEASDIALOG_H
