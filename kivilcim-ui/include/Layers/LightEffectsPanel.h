#ifndef KIVILCIM_UI_LAYERS_LIGHTEFFECTSPANEL_H
#define KIVILCIM_UI_LAYERS_LIGHTEFFECTSPANEL_H

#include "Data/WorkspaceStateData.h"

namespace Kui {

    // Özellikler'deki ışık efektleri: hazır efektlerin küçük resimleri, renkler, güç (işleri Kui::LightEffects yapar).
    class LightEffectsPanel {
    public:
        static void panel(Kdata::WorkspaceStateData& state);

    private:
        static inline bool colorsChosen = false;    // kullanıcı rengi değiştirdiyse paket değişince korunur
    };

} // namespace Kui

#endif // KIVILCIM_UI_LAYERS_LIGHTEFFECTSPANEL_H
