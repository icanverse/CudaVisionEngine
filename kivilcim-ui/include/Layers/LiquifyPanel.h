#ifndef KIVILCIM_UI_LAYERS_LIQUIFYPANEL_H
#define KIVILCIM_UI_LAYERS_LIQUIFYPANEL_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

namespace Kui {

    // Sıvılaştırma aracının Özellikler paneli ve bağlam barı.
    class LiquifyPanel {
    public:
        static void panel(Kdata::WorkspaceStateData& state);
        static void bar(Kdata::WorkspaceStateData& state, const ImVec2& position, float iconSide);
    };

} // namespace Kui

#endif // KIVILCIM_UI_LAYERS_LIQUIFYPANEL_H
