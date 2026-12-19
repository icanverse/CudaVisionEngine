#ifndef KIVILCIM_UI_LAYERS_WORKSPACELAYOUT_H
#define KIVILCIM_UI_LAYERS_WORKSPACELAYOUT_H

#include "Data/WorkspaceStateData.h"
#include "Layers/QuickInspectorToolbox.h"
#include "Layers/ToolboxIconButton.h"

#include <algorithm>

// Çalışma alanının sağ sütunu (Özellikler / Betik paneli + Katmanlar).
// Betik paneli açıkken sütun genişler (tuval daralır), panel Özellikler'in
// yerinden aşağı uzanır ve Katmanlar altta küçülür.
namespace WorkspaceLayout {

    constexpr float COLUMN_WIDTH = 400.0f;
    constexpr float SCRIPT_COLUMN_WIDTH = 600.0f;
    constexpr float MIN_LAYERS_HEIGHT = 200.0f;
    constexpr float SCRIPT_HEIGHT_RATIO = 0.66f;

    inline bool scriptOpen(const Kdata::WorkspaceStateData& state) {
        return state.editors.script.open;
    }

    inline bool hasRightColumn(const Kdata::WorkspaceStateData& state) {
        return scriptOpen(state) || state.editors.toolbars.properties || state.editors.toolbars.layers;
    }

    inline float columnWidth(const Kdata::WorkspaceStateData& state) {
        return scriptOpen(state) ? SCRIPT_COLUMN_WIDTH : COLUMN_WIDTH;
    }

    inline float scriptPanelTop() {
        return ToolboxUI::PANEL_MARGIN;
    }

    inline float scriptPanelHeight(const Kdata::WorkspaceStateData& state, float displayHeight) {
        const float margin = ToolboxUI::PANEL_MARGIN;
        const float full = displayHeight - margin * 2.0f;
        if (!state.editors.toolbars.layers) return full;
        const float wanted = std::max(QuickInspectorToolbox::getPanelHeight(), displayHeight * SCRIPT_HEIGHT_RATIO);
        return std::max(QuickInspectorToolbox::getPanelHeight(), std::min(wanted, full - MIN_LAYERS_HEIGHT - margin));
    }

    inline float layersTop(const Kdata::WorkspaceStateData& state, float displayHeight) {
        const float margin = ToolboxUI::PANEL_MARGIN;
        if (scriptOpen(state)) return scriptPanelTop() + scriptPanelHeight(state, displayHeight) + margin;
        if (state.editors.toolbars.properties) {
            return QuickInspectorToolbox::getPanelTop() + QuickInspectorToolbox::getPanelHeight() + margin;
        }
        return margin;
    }

} // namespace WorkspaceLayout

#endif // KIVILCIM_UI_LAYERS_WORKSPACELAYOUT_H
