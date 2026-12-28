#ifndef KIVILCIM_UI_DIALOGS_ABOUTVIEW_H
#define KIVILCIM_UI_DIALOGS_ABOUTVIEW_H

#include "Data/PreferenceData.h"

#include <string>

namespace Kui {

    // Ayarlar › Hakkında: sürüm, yayıncı, kaynak kod ve üçüncü taraf lisansları. Metinler
    // resources/lisanslar/ altındadır (tools/lisans_topla.py) ve satır açılınca okunur.
    class AboutView {
    public:
        void render(const Kdata::PreferenceData& preferences);

    private:
        unsigned int logoTexture = 0;
        bool logoLoaded = false;
        int openLicense = -1;
        std::string licenseText;
        double copiedAt = -1.0;   // "Kopyalandı" notu
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_ABOUTVIEW_H
