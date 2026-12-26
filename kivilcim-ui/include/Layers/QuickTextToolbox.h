#ifndef KIVILCIM_UI_LAYERS_QUICKTEXTTOOLBOX_H
#define KIVILCIM_UI_LAYERS_QUICKTEXTTOOLBOX_H

#include "Data/WorkspaceStateData.h"
#include "Layers/FontPreviews.h"
#include "imgui.h"

// Üst Araç Paneli - Metin Bar: font, boyut, renk, hizalama, kalın / italik /
// altı / üstü çizili; aralık, dış çizgi ve gölge açılır pencerelerde.
// Metin aracı aktifken görünür.
class QuickTextToolbox {
public:
    QuickTextToolbox() = default;
    ~QuickTextToolbox() = default;

    void render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide);

    // Tuvalde yazılan metnin yanındaki küçük çubuk: font, boyut, renk, kalın / italik, hizalama. İmlecin (ImGui)
    // bulunduğu yere çizilir; boyutunu döndürür.
    ImVec2 renderCompact(Kdata::TextStyle& style);

private:
    void renderFontCombo(Kdata::TextStyle& style, float width);
    static void renderSize(Kdata::TextStyle& style);
    static void renderAlignment(Kdata::TextStyle& style, float iconSide);

    char fontFilter[64] = {};
};

#endif // KIVILCIM_UI_LAYERS_QUICKTEXTTOOLBOX_H
