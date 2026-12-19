#ifndef KIVILCIM_UI_LAYERS_QUICKDRAWTOOLBOX_H
#define KIVILCIM_UI_LAYERS_QUICKDRAWTOOLBOX_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

// Üst Araç Paneli - Çizim Bar: fırça / silgi, boyut, sertlik veya opaklık, renk.
// Fırça, silgi ve renk seçici aktifken görünür.
class QuickDrawToolbox {
public:
    QuickDrawToolbox() = default;
    ~QuickDrawToolbox() = default;

    void render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide);
};

#endif // KIVILCIM_UI_LAYERS_QUICKDRAWTOOLBOX_H
