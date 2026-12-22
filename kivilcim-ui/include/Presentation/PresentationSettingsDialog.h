#pragma once

#include <string>

#include "imgui.h"

namespace Kdata {
    struct WorkspaceStateData;
}

namespace Kui {

    // Dosya › Sunum ayarları (ya da sayfa barındaki dişli): slayt boyutu, arka plan müziği,
    // etkin sayfanın sesi ve gösterim (otomatik ilerleme, döngü). Değişiklikler anında state->pages'e
    // yazılır ve sayfa listesiyle (sayfalar.kvlcm) kaydedilir; pencere state->pages.settingsOpen ile açılır.
    class PresentationSettingsDialog {
    public:
        void render(Kdata::WorkspaceStateData& state, ImGuiID viewportId);

    private:
        bool opened = false;
        std::string message;
        bool messageError = false;
    };

} // namespace Kui
