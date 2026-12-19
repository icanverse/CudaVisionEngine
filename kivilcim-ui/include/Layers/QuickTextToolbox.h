#ifndef KIVILCIM_UI_LAYERS_QUICKTEXTTOOLBOX_H
#define KIVILCIM_UI_LAYERS_QUICKTEXTTOOLBOX_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

// Üst Araç Paneli - Metin Bar: font, boyut, renk, hizalama, kalın / italik /
// altı / üstü çizili; aralık, dış çizgi ve gölge açılır pencerelerde.
// Metin aracı aktifken görünür.
class QuickTextToolbox {
public:
    QuickTextToolbox() = default;
    ~QuickTextToolbox() = default;

    void render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide);

private:
    void renderFontCombo(Kdata::TextStyle& style);

    char fontFilter[64] = {};
};

#endif // KIVILCIM_UI_LAYERS_QUICKTEXTTOOLBOX_H
