#include "Layers/QuickRightToolbox.h"
#include "Layers/ToolboxIconButton.h"
#include "imgui.h"

#include "Data/ToolRegistry.h"
#include "Processing/LayerAdjustments.h"

float QuickRightToolbox::getPanelWidth(float iconSide) {
    return ToolboxUI::buttonSide(iconSide) + ToolboxUI::PANEL_PADDING * 2.0f;
}

void QuickRightToolbox::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    if (!state) return; // Güvenlik kontrolü

    const auto& availableTools = UIRegistry::ToolRegistry::getAdjustmentTools();
    const float iconSide = ToolboxUI::iconSide(displayHeight);
    const float toolCount = static_cast<float>(availableTools.size());

    const float panelWidth = getPanelWidth(iconSide);
    const float panelHeight = ToolboxUI::PANEL_PADDING * 2.0f +
                              ToolboxUI::buttonSide(iconSide) * toolCount +
                              ToolboxUI::ITEM_SPACING * (toolCount - 1.0f);

    ImGui::SetCursorPos(ImVec2(displayWidth - panelWidth - ToolboxUI::PANEL_MARGIN,
                              (displayHeight - panelHeight) * 0.5f));
    ToolboxUI::pushFloatingPanelStyle();

    ImGui::BeginChild("Sag Arac Kutusu", ImVec2(panelWidth, panelHeight), ImGuiChildFlags_Borders,
                      ToolboxUI::floatingPanelFlags());

    // Ayarlar seçili katmana eklenir; fiziksel veya kilitli katmanda pasif.
    const bool canAdjust = Kui::LayerAdjustments::canAdjust(state->layers);

    for (const auto& tool : availableTools) {
        const bool selected = (state->tools.activeAdjustment == tool.id);

        ImGui::BeginDisabled(!canAdjust && !selected);
        if (ToolboxUI::toolButton(tool.name.c_str(), tool.icon, iconSide, selected, tool.tooltip.c_str())) {
            if (selected) {
                Kui::LayerAdjustments::deselect(*state);
            } else {
                Kui::LayerAdjustments::selectOrAdd(*state, tool.id);
            }
        }
        ImGui::EndDisabled();
        if (!canAdjust) {
            ImGui::SetItemTooltip("Seçili katmana ayar uygulanamaz (fiziksel veya kilitli katman)");
        }
    }

    ImGui::EndChild();
    ToolboxUI::popFloatingPanelStyle();
}
