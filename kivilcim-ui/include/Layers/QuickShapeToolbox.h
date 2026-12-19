#ifndef KIVILCIM_UI_LAYERS_QUICKSHAPETOOLBOX_H
#define KIVILCIM_UI_LAYERS_QUICKSHAPETOOLBOX_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

// Üst Araç Paneli - Şekil Bar: daire, çizgi, dikdörtgen, vektör; kontur/dolgu,
// kalınlık ve renk. Şekiller aracı aktifken görünür.
class QuickShapeToolbox {
public:
    QuickShapeToolbox() = default;
    ~QuickShapeToolbox() = default;

    void render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide);
};

#endif // KIVILCIM_UI_LAYERS_QUICKSHAPETOOLBOX_H
