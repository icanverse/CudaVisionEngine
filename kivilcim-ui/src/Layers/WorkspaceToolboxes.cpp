#include "Layers/WorkspaceToolboxes.h"
#include "Layers/QuickLeftToolbox.h"
#include "Layers/ToolboxIconButton.h"

void WorkspaceToolboxes::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    if (!state) return;

    const float margin = ToolboxUI::PANEL_MARGIN;
    const float iconSide = ToolboxUI::iconSide(displayHeight);
    const float layersWidth = QuickLayersToolbox::getPanelWidth();
    const float rightToolboxWidth = QuickRightToolbox::getPanelWidth(iconSide);

    // Ayar hattının proxy dokusu; yoksa (boş tuval, okunamayan görsel) kütüphane dokusu.
    const unsigned int compositeTexture =
        state->project.proxyID != 0 ? state->project.proxyID : state->project.textureID;

    // Tuval en önce çizilir; araç kutuları üstünde kalır.
    canvasPanel.render(
        state,
        compositeTexture,
        displayWidth,
        displayHeight,
        margin + QuickLeftToolbox::getPanelWidth(iconSide) + margin,        // sol araç paneli
        margin + layersWidth + margin + rightToolboxWidth + margin,         // katmanlar + sağ araç paneli
        margin + ToolboxUI::barHeight(iconSide) + margin,                   // Baz Bar + bağlam barı
        margin
    );

    rightToolbox.render(state, displayWidth - layersWidth - margin, displayHeight);
    layersToolbox.render(state, displayWidth, displayHeight);
}
