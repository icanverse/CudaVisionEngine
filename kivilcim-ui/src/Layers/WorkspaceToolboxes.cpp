#include "Layers/WorkspaceToolboxes.h"
#include "Layers/QuickLeftToolbox.h"
#include "Layers/ToolboxIconButton.h"
#include "Layers/WorkspaceLayout.h"

void WorkspaceToolboxes::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    if (!state) return;

    const float margin = ToolboxUI::PANEL_MARGIN;
    const float iconSide = ToolboxUI::iconSide(displayHeight);
    const float layersWidth = WorkspaceLayout::columnWidth(*state);   // betik paneli açıkken geniş
    const float rightToolboxWidth = QuickRightToolbox::getPanelWidth(iconSide);

    // Ayar hattının proxy dokusu; yoksa (boş tuval, okunamayan görsel) kütüphane dokusu.
    const unsigned int compositeTexture =
        state->project.proxyID != 0 ? state->project.proxyID : state->project.textureID;

    // Gizli araç çubuklarının yeri tuvalin serbest alanına katılır.
    const Kdata::ToolbarVisibility& toolbars = state->editors.toolbars;
    const bool rightColumn = WorkspaceLayout::hasRightColumn(*state);
    const float leftInset = margin + (toolbars.leftPanel ? QuickLeftToolbox::getPanelWidth(iconSide) + margin : 0.0f);
    const float rightInset = margin + (rightColumn ? layersWidth + margin : 0.0f) +
                             (toolbars.rightPanel ? rightToolboxWidth + margin : 0.0f);
    const float topInset = margin + ((toolbars.baseBar || toolbars.contextBar) ? ToolboxUI::barHeight(iconSide) + margin : 0.0f);

    // Alttaki sayfa paneli tuvalin serbest alanının altını kaplar.
    const float pagesHeight = state->pages.pages.empty() ? 0.0f : PageStrip::height(*state);
    const float bottomInset = margin + (pagesHeight > 0.0f ? pagesHeight + margin : 0.0f);

    areaMin = ImVec2(leftInset, topInset);
    areaMax = ImVec2(displayWidth - rightInset, displayHeight - bottomInset);

    // Tuval en önce çizilir; araç kutuları üstünde kalır.
    canvasPanel.render(state, state->viewport.detailTexture != 0 ? state->viewport.detailTexture : compositeTexture, displayWidth, displayHeight, leftInset, rightInset, topInset, bottomInset);
    if (pagesHeight > 0.0f) {
        pageStrip.renderGrid(state, ImVec2(leftInset, topInset), ImVec2(displayWidth - rightInset, displayHeight - bottomInset));
        pageStrip.render(state, leftInset, displayWidth - rightInset, displayHeight - margin);
    }

    if (toolbars.rightPanel) {
        rightToolbox.render(state, rightColumn ? displayWidth - layersWidth - margin : displayWidth, displayHeight);
    }
    if (toolbars.layers) layersToolbox.render(state, displayWidth, displayHeight);
}
