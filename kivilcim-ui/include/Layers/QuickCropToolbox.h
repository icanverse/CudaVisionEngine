#ifndef KIVILCIM_UI_LAYERS_QUICKCROPTOOLBOX_H
#define KIVILCIM_UI_LAYERS_QUICKCROPTOOLBOX_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

// Üst Araç Paneli - Kırpma Bar: en-boy oranı, onayla / iptal.
// Kırp aracı aktifken görünür.
class QuickCropToolbox {
public:
    QuickCropToolbox() = default;
    ~QuickCropToolbox() = default;

    void render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide);
};

#endif // KIVILCIM_UI_LAYERS_QUICKCROPTOOLBOX_H
