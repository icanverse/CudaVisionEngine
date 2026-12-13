#pragma once

#include "imgui.h"

#include "Data/PreferenceData.h"
#include "TextureUtility/CudaDynamicTexture.cuh"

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

        private:
            bool wasOpen = false;
            bool ownsViewport = false;    // çalışma alanından açıldı: kendi işletim sistemi penceresi
            int pendingFocusFrames = 0;   // işletim sistemi penceresi öne alınana kadar
            CudaDynamicTexture* bgShaderTexture;
            float flowTime;
        };

    }
}