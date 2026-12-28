#include "Layers/QuickRightToolbox.h"
#include "Platform/Locale.h"
#include "Layers/ToolboxIconButton.h"
#include "imgui.h"

#include "Data/ToolRegistry.h"
#include "Plugins/PluginIcons.h"
#include "Plugins/PluginUi.h"
#include "Processing/LayerAdjustments.h"

#include <algorithm>

using Kcore::tr;

float QuickRightToolbox::getPanelWidth(float iconSide) {
    return ToolboxUI::buttonSide(iconSide) + ToolboxUI::PANEL_PADDING * 2.0f;
}

void QuickRightToolbox::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    if (!state) return; // Güvenlik kontrolü

    const auto& availableTools = UIRegistry::ToolRegistry::getAdjustmentTools();
    const float iconSide = ToolboxUI::iconSide(displayHeight);
    // Eklenti panelleri (PANEL): ayarlardan sonra, ayrı bir grup.
    const std::vector<Kplugin::UiItem>& pluginPanels = Kui::PluginUi::visible(Kplugin::UiPoint::PANEL);
    const float toolCount = static_cast<float>(availableTools.size() + pluginPanels.size());
    // Eklenti ayarları yerleşiklerden ince bir çizgiyle ayrılır ("Eklentiler" grubu).
    const bool hasBuiltin = std::any_of(availableTools.begin(), availableTools.end(), [](const auto& tool) { return !tool.fromPlugin; });
    const bool hasPlugin = std::any_of(availableTools.begin(), availableTools.end(), [](const auto& tool) { return tool.fromPlugin; });
    const bool separated = hasBuiltin && hasPlugin;

    const float panelWidth = getPanelWidth(iconSide);
    // Hesaplanan yükseklik bir önceki karede ölçülen içerikten kısa kalırsa ölçülen kullanılır
    // (ayırıcılar ve eklenti düğmeleri eklendikçe son düğme panelin dışına taşmasın).
    static float measuredHeight = 0.0f;
    const float computedHeight = ToolboxUI::PANEL_PADDING * 2.0f +
                              ToolboxUI::buttonSide(iconSide) * toolCount +
                              ToolboxUI::ITEM_SPACING * (toolCount - 1.0f) +
                              (separated ? ToolboxUI::VERTICAL_SEPARATOR : 0.0f) +
                              (!pluginPanels.empty() && !availableTools.empty() ? ToolboxUI::VERTICAL_SEPARATOR : 0.0f);
    const float panelHeight = std::max(computedHeight, measuredHeight);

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
        const std::string tooltip = tool.fromPlugin ? tool.tooltip + tr("  (eklenti)") : tool.tooltip;
        if (ToolboxUI::toolButton(tool.name.c_str(), tool.icon, Kui::PluginIcons::texture(tool.iconFile), iconSide, selected,
                                  tooltip.c_str())) {
            if (selected) {
                Kui::LayerAdjustments::deselect(*state);
            } else {
                state->tools.activePluginPanel.clear();
                Kui::LayerAdjustments::selectOrAdd(*state, tool.id);
            }
        }
        ImGui::EndDisabled();
        if (!canAdjust) {
            ImGui::SetItemTooltip(tr("Seçili katmana ayar uygulanamaz (fiziksel veya kilitli katman)"));
        }
    }

    // Eklenti panelleri: seçilince Özellikler panelinde denetimleri görünür (ayar seçimini kaldırır).
    if (!pluginPanels.empty() && !availableTools.empty()) ToolboxUI::verticalSeparator(ToolboxUI::buttonSide(iconSide));
    for (const Kplugin::UiItem& item : pluginPanels) {
        const bool selected = state->tools.activePluginPanel == item.id && !state->tools.isAdjustmentActive();
        const std::string id = "##panel_" + item.id;
        const std::string tooltip = item.displayName() + tr("  (eklenti paneli)");
        if (ToolboxUI::toolButton(id.c_str(), Kui::PluginUi::icon(item), Kui::PluginUi::texture(item), iconSide, selected,
                                  tooltip.c_str())) {
            if (selected) {
                state->tools.activePluginPanel.clear();
            } else {
                if (state->tools.isAdjustmentActive()) Kui::LayerAdjustments::deselect(*state);
                state->tools.activePluginPanel = item.id;
            }
        }
    }
    measuredHeight = ImGui::GetCursorPosY() - ToolboxUI::ITEM_SPACING + ToolboxUI::PANEL_PADDING;

    ImGui::EndChild();
    ToolboxUI::popFloatingPanelStyle();
}
