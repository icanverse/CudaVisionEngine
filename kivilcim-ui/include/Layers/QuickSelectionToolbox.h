#ifndef KIVILCIM_UI_LAYERS_QUICKSELECTIONTOOLBOX_H
#define KIVILCIM_UI_LAYERS_QUICKSELECTIONTOOLBOX_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

// Üst Araç Paneli - Seçim Bar: yeni / ekle / çıkar / kesiştir ve yumuşatma.
// Dikdörtgen ve serbest seçim araçları aktifken görünür.
class QuickSelectionToolbox {
public:
    QuickSelectionToolbox() = default;
    ~QuickSelectionToolbox() = default;

    void render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide);
};

#endif // KIVILCIM_UI_LAYERS_QUICKSELECTIONTOOLBOX_H
