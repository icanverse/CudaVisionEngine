#ifndef KIVILCIM_UI_TOOLS_CANVASKEYS_H
#define KIVILCIM_UI_TOOLS_CANVASKEYS_H

#include "Data/WorkspaceStateData.h"

namespace Kui {

    // Çalışma alanında Delete ve Esc: ne yapılacağı seçili olana bağlıdır.
    class CanvasKeys {
    public:
        // Sırayla: seçim varsa seçili pikseller, seçili ayar, seçili katman. Çizim ya da maske düzenleme
        // sürerken bir şey silmez. Yazı / kement / şekil taslağı kendi tuşlarını kullanır.
        static void pressDelete(Kdata::WorkspaceStateData& state);

        // Seçimi kaldırır; seçim yoksa maske düzenlemeyi bitirir. Esc'i o an başka bir araç
        // (kırpma, dönüştürme, kement, yazı, odak modu) kullanıyorsa dokunmaz.
        static void pressEscape(Kdata::WorkspaceStateData& state);

    private:
        [[nodiscard]] static bool isDrafting(const Kdata::WorkspaceStateData& state);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_CANVASKEYS_H
