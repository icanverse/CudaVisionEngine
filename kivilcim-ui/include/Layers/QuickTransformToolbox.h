#ifndef KIVILCIM_UI_LAYERS_QUICKTRANSFORMTOOLBOX_H
#define KIVILCIM_UI_LAYERS_QUICKTRANSFORMTOOLBOX_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

// Üst Araç Paneli - Dönüştürme Bar: oran kilidi, aynalama, bükme kipi, sıfırla, onayla / vazgeç.
// Dönüştür aracı aktifken görünür. renderPanel: aynı aracın Özellikler panelindeki sayısal değerleri.
class QuickTransformToolbox {
public:
    QuickTransformToolbox() = default;
    ~QuickTransformToolbox() = default;

    void render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide);
    static void renderPanel(Kdata::WorkspaceStateData& state);
};

#endif // KIVILCIM_UI_LAYERS_QUICKTRANSFORMTOOLBOX_H
