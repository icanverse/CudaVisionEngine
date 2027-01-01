#ifndef KIVILCIM_UI_LAYERS_GRADIENTEDITOR_H
#define KIVILCIM_UI_LAYERS_GRADIENTEDITOR_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

namespace Kui {

    // Degrade aracının Özellikler paneli ve bağlam barı.
    class GradientEditor {
    public:
        static void panel(Kdata::WorkspaceStateData& state);        // renk durakları, tür, hazır geçişler
        static void maskPanel(Kdata::WorkspaceStateData& state);    // maske düzenlenirken
        static void bar(Kdata::WorkspaceStateData& state, const ImVec2& position, float iconSide);

        // Saydam yeri damalı geçiş şeridi (katman küçük resmi de bunu kullanır).
        static void strip(ImDrawList* drawList, const ImVec2& min, const ImVec2& max, const Kutil::GradientStyle& style);
    };

} // namespace Kui

#endif // KIVILCIM_UI_LAYERS_GRADIENTEDITOR_H
