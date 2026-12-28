#pragma once

#include "Data/WorkspaceStateData.h" // YENİ: State merkezimiz

#include "CanvasPanel.h"
#include "Layers/QuickLayersToolbox.h"
#include "Layers/QuickRightToolbox.h"
#include "Layers/PageStrip.h"

// Tuval ve sağ taraftaki paneller. Tuvalin kenar boşlukları çevresindeki
// araç kutularının ölçülerinden hesaplanır.
class WorkspaceToolboxes {
public:
    // YENİ: Artık state objesini alıp alt panellere dağıtacak
    void render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight);

    // Tuvalin araç kutularından kalan alanı (render'dan sonra; içerik penceresine göre).
    [[nodiscard]] const ImVec2& freeAreaMin() const { return areaMin; }
    [[nodiscard]] const ImVec2& freeAreaMax() const { return areaMax; }

    CanvasPanel& canvas() { return canvasPanel; }
    QuickRightToolbox& right() { return rightToolbox; }
    QuickLayersToolbox& layers() { return layersToolbox; }

private:
    ImVec2 areaMin;
    ImVec2 areaMax;
    CanvasPanel canvasPanel;
    QuickRightToolbox rightToolbox;
    QuickLayersToolbox layersToolbox;
    PageStrip pageStrip;
};
