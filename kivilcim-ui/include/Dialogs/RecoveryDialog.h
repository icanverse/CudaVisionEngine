#ifndef KIVILCIM_UI_DIALOGS_RECOVERYDIALOG_H
#define KIVILCIM_UI_DIALOGS_RECOVERYDIALOG_H

#include "Persistence/RecoveryStore.h"
#include "imgui.h"

namespace Kui {

    // Beklenmedik kapanıştan kalan kurtarma kopyası için soru penceresi (başlangıç ekranının ortasında).
    class RecoveryDialog {
    public:
        enum class Choice { NONE, OPEN, LATER, DISCARD };

        void open(const RecoveryStore::Entry& entry);
        [[nodiscard]] bool isOpen() const { return shown; }
        [[nodiscard]] const RecoveryStore::Entry& entry() const { return current; }
        Choice render(ImGuiID viewportId);
        void release();     // önizleme dokusu (GL bağlamı kapanmadan)

    private:
        static constexpr const char* POPUP_ID = "##RecoveryDialog";

        RecoveryStore::Entry current;
        bool shown = false;
        bool openRequested = false;
        bool discardAsked = false;
        int pageCount = 1;
        unsigned int previewTexture = 0;
        float previewAspect = 1.0f;
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_RECOVERYDIALOG_H
