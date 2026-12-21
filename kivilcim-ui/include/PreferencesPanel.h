#pragma once

#include "imgui.h"

#include "Data/PreferenceData.h"

namespace Kivilcim {
    namespace UI {

        class PreferencesPanel {
        public:
            PreferencesPanel();
            ~PreferencesPanel();

            // Pencerenin açık/kapalı durumunu ve kullanıcı ayarlarını referans olarak alır.
            // hostViewportId: pencere bu viewport'un ortasında, onun içinde açılır
            // (0 = ana pencere). Çalışma alanından açılınca onun arkasına düşmez.
            void render(bool& isOpen, Kdata::PreferenceData& userPrefs, ImGuiID hostViewportId = 0);

            // Sekmeler: 0 Merhaba, 1 Genel, 2 Performans, 3 Konumlar, 4 Eklentiler.
            static constexpr int PLUGINS_TAB = 4;
            // Bir sonraki açılışta (ya da açıksa hemen) bu sekmeye geçer (ör. Filtreler › Eklentileri yönet).
            static void requestTab(int tab);

        private:
            bool wasOpen = false;
            bool ownsViewport = false;    // çalışma alanından açıldı: kendi işletim sistemi penceresi
            int pendingFocusFrames = 0;   // işletim sistemi penceresi öne alınana kadar
            int activeTab = 0;            // Merhaba, Genel, Performans, Konumlar, Eklentiler
            static inline int requestedTab = -1;
        };

    }
}