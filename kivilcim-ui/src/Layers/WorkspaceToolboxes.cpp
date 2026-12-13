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

    // Gizli araç çubuklarının yeri tuvalin serbest alanına katılır.
    const Kdata::ToolbarVisibility& toolbars = state->editors.toolbars;
    const bool rightColumn = toolbars.properties || toolbars.layers;
    const float leftInset = margin + (toolbars.leftPanel ? QuickLeftToolbox::getPanelWidth(iconSide) + margin : 0.0f);
    const float rightInset = margin + (rightColumn ? layersWidth + margin : 0.0f) +
                             (toolbars.rightPanel ? rightToolboxWidth + margin : 0.0f);
    const float topInset = margin + ((toolbars.baseBar || toolbars.contextBar) ? ToolboxUI::barHeight(iconSide) + margin : 0.0f);

    // Tuval en önce çizilir; araç kutuları üstünde kalır.
    canvasPanel.render(state, compositeTexture, displayWidth, displayHeight, leftInset, rightInset, topInset, margin);

    if (toolbars.rightPanel) {
        rightToolbox.render(state, rightColumn ? displayWidth - layersWidth - margin : displayWidth, displayHeight);
    }
    if (toolbars.layers) layersToolbox.render(state, displayWidth, displayHeight);
}
