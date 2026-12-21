#include "Layers/QuickRightToolbox.h"
#include "Layers/ToolboxIconButton.h"
#include "imgui.h"

#include "Data/ToolRegistry.h"
#include "Plugins/PluginIcons.h"
#include "Processing/LayerAdjustments.h"

#include <algorithm>

float QuickRightToolbox::getPanelWidth(float iconSide) {
    return ToolboxUI::buttonSide(iconSide) + ToolboxUI::PANEL_PADDING * 2.0f;
}

void QuickRightToolbox::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    if (!state) return; // Güvenlik kontrolü

    const auto& availableTools = UIRegistry::ToolRegistry::getAdjustmentTools();
    const float iconSide = ToolboxUI::iconSide(displayHeight);
    const float toolCount = static_cast<float>(availableTools.size());
    // Eklenti ayarları yerleşiklerden ince bir çizgiyle ayrılır ("Eklentiler" grubu).
    const bool hasBuiltin = std::any_of(availableTools.begin(), availableTools.end(), [](const auto& tool) { return !tool.fromPlugin; });
    const bool hasPlugin = std::any_of(availableTools.begin(), availableTools.end(), [](const auto& tool) { return tool.fromPlugin; });
    const bool separated = hasBuiltin && hasPlugin;

    const float panelWidth = getPanelWidth(iconSide);
    const float panelHeight = ToolboxUI::PANEL_PADDING * 2.0f +
                              ToolboxUI::buttonSide(iconSide) * toolCount +
                              ToolboxUI::ITEM_SPACING * (toolCount - 1.0f) +
                              (separated ? ToolboxUI::VERTICAL_SEPARATOR : 0.0f);

    ImGui::SetCursorPos(ImVec2(displayWidth - panelWidth - ToolboxUI::PANEL_MARGIN,
                              (displayHeight - panelHeight) * 0.5f));
    ToolboxUI::pushFloatingPanelStyle();

    ImGui::BeginChild("Sag Arac Kutusu", ImVec2(panelWidth, panelHeight), ImGuiChildFlags_Borders,
                      ToolboxUI::floatingPanelFlags());

    // Ayarlar seçili katmana eklenir; fiziksel veya kilitli katmanda pasif.
    const bool canAdjust = Kui::LayerAdjustments::canAdjust(state->layers);

    bool separatorDrawn = false;
    for (const auto& tool : availableTools) {
        const bool selected = (state->tools.activeAdjustment == tool.id);
        if (separated && tool.fromPlugin && !separatorDrawn) {
            ToolboxUI::verticalSeparator(ToolboxUI::buttonSide(iconSide));
            separatorDrawn = true;
        }

        ImGui::BeginDisabled(!canAdjust && !selected);
        const std::string tooltip = tool.fromPlugin ? tool.tooltip + "  (eklenti)" : tool.tooltip;
        if (ToolboxUI::toolButton(tool.name.c_str(), tool.icon, Kui::PluginIcons::texture(tool.iconFile), iconSide, selected,
                                  tooltip.c_str())) {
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
