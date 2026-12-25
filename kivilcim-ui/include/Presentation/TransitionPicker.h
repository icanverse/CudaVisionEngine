#pragma once

#include "Presentation/TransitionPlayer.h"

namespace Kdata {
    struct WorkspaceStateData;
}

namespace Kui {

    // Sayfanın giriş geçişini seçen açılır pencerenin içeriği (sayfa şeridindeki iki küçük resim arası düğme ve
    // sağ tık menüsü). Üstte iki sayfanın küçük resmiyle dönen canlı önizleme; altında geçişler, süre, yön,
    // geçişin kendi ayarları. Açılır pencereyi çağıran açar (BeginPopup içinde her kare çağrılır).
    class TransitionPicker {
    public:
        static constexpr float WIDTH = 420.0f;

        void render(Kdata::WorkspaceStateData& state, int pageIndex);
        // Açılır pencere kapalıyken: önizleme dokuları bırakılır.
        void close();

    private:
        void renderPreview(Kdata::WorkspaceStateData& state, int pageIndex, const Krender::TransitionDefinition* definition,
                           const Kdata::PageTransition& settings);

        TransitionPlayer player;
        unsigned int capturedFrom = 0;   // önizlemeye kopyalanan dokular; değişince yeniden kopyalanır
        unsigned int capturedTo = 0;
        int capturedPage = -1;           // sayfa kimliği
        bool captured = false;
        std::string playingId;           // önizlenen geçiş; değişince baştan oynar
        double previewStart = 0.0;
        std::string hoveredId;           // listede üzerinde durulan geçiş (seçmeden önizlenir)
    };

} // namespace Kui
