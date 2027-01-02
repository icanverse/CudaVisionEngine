#ifndef KIVILCIM_UI_LAYERS_QUICKACTIONS_H
#define KIVILCIM_UI_LAYERS_QUICKACTIONS_H

#include "Data/WorkspaceStateData.h"

namespace Kui {

    // Araç seçili değilken Özellikler panelini dolduran düğmeler: seçili katmanla en sık yapılan işler.
    class QuickActions {
    public:
        static void render(Kdata::WorkspaceStateData& state);
    };

} // namespace Kui

#endif // KIVILCIM_UI_LAYERS_QUICKACTIONS_H
