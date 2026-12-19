#ifndef KIVILCIM_UI_LAYERS_QUICKBASETOOLBOX_H
#define KIVILCIM_UI_LAYERS_QUICKBASETOOLBOX_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

// Üst Araç Paneli - Baz Bar: geri al / yinele, döndür, yakınlaştır, aynala.
// Sol üst köşede durur; bağlam barı hemen sağından başlar.
class QuickBaseToolbox {
public:
    QuickBaseToolbox() = default;
    ~QuickBaseToolbox() = default;

    // Barın genişliğini döndürür.
    float render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide);
};

#endif // KIVILCIM_UI_LAYERS_QUICKBASETOOLBOX_H
