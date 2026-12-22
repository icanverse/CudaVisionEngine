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

    CanvasPanel& canvas() { return canvasPanel; }
    QuickRightToolbox& right() { return rightToolbox; }
    QuickLayersToolbox& layers() { return layersToolbox; }

private:
    CanvasPanel canvasPanel;
    QuickRightToolbox rightToolbox;
    QuickLayersToolbox layersToolbox;
    PageStrip pageStrip;
};
