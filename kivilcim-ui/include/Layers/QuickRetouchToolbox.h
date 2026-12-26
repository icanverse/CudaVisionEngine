#ifndef KIVILCIM_UI_LAYERS_QUICKRETOUCHTOOLBOX_H
#define KIVILCIM_UI_LAYERS_QUICKRETOUCHTOOLBOX_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

// Üst Araç Paneli - Rötuş Bar: iyileştir / klonla, boyut, sertlik, opaklık, kaynak.
// renderPanel: aynı aracın Özellikler panelindeki değerleri. renderFill: içeriğe duyarlı doldurma
// (seçim araçlarının ve rötuş aracının panelinde).
class QuickRetouchToolbox {
public:
    QuickRetouchToolbox() = default;
    ~QuickRetouchToolbox() = default;

    void render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide);
    static void renderPanel(Kdata::WorkspaceStateData& state);
    static void renderFill(Kdata::WorkspaceStateData& state);

    // Renk okuyan araçların kapsam seçimi.
    static bool scopeCombo(const char* id, Kdata::SampleScope& scope, float width);
};

#endif // KIVILCIM_UI_LAYERS_QUICKRETOUCHTOOLBOX_H
