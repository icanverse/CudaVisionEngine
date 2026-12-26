#ifndef KIVILCIM_UI_LAYERS_QUICKCONTEXTTOOLBOX_H
#define KIVILCIM_UI_LAYERS_QUICKCONTEXTTOOLBOX_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

#include "Layers/QuickCropToolbox.h"
#include "Layers/QuickTransformToolbox.h"
#include "Layers/QuickDrawToolbox.h"
#include "Layers/QuickRetouchToolbox.h"
#include "Layers/QuickSelectionToolbox.h"
#include "Layers/QuickShapeToolbox.h"
#include "Layers/QuickTextToolbox.h"

// Üst Araç Paneli - bağlam barı. Baz Bar'ın sağında durur ve aktif tuval
// aracına göre Seçim / Kırpma / Çizim / Şekil / Metin barlarından birini çizer.
class QuickContextToolbox {
public:
    QuickContextToolbox() = default;
    ~QuickContextToolbox() = default;

    void render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide);

    // Araç için bir bağlam barı tanımlı mı?
    static bool hasBar(Kdata::CanvasTool tool);

private:
    QuickSelectionToolbox selectionToolbox;
    QuickCropToolbox cropToolbox;
    QuickTransformToolbox transformToolbox;
    QuickDrawToolbox drawToolbox;
    QuickRetouchToolbox retouchToolbox;
    QuickShapeToolbox shapeToolbox;
    QuickTextToolbox textToolbox;
};

#endif // KIVILCIM_UI_LAYERS_QUICKCONTEXTTOOLBOX_H
