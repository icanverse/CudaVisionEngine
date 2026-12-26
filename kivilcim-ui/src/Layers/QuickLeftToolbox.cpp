#include "Layers/QuickLeftToolbox.h"
#include "Layers/ToolboxIconButton.h"
#include "imgui.h"
#include "Data/ToolRegistry.h"

float QuickLeftToolbox::getPanelWidth(float iconSide) {
    return ToolboxUI::buttonSide(iconSide) + ToolboxUI::PANEL_PADDING * 2.0f;
}

bool QuickLeftToolbox::isToolActive(Kdata::CanvasTool tool, Kdata::CanvasTool activeTool) {
    if (tool == activeTool) return true;
    if (tool == Kdata::CanvasTool::HEAL) return activeTool == Kdata::CanvasTool::CLONE_STAMP;
    return tool == Kdata::CanvasTool::BRUSH && activeTool == Kdata::CanvasTool::ERASE;
}

void QuickLeftToolbox::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    if (!state) return; // Güvenlik kontrolü
    (void)displayWidth;

    const auto& availableTools = UIRegistry::ToolRegistry::getCanvasTools();
    const float iconSide = ToolboxUI::iconSide(displayHeight);
    const float toolCount = static_cast<float>(availableTools.size());

    const float panelWidth = getPanelWidth(iconSide);
    const float panelHeight = ToolboxUI::PANEL_PADDING * 2.0f +
                              ToolboxUI::buttonSide(iconSide) * toolCount +
                              ToolboxUI::ITEM_SPACING * (toolCount - 1.0f);

    ImGui::SetCursorPos(ImVec2(ToolboxUI::PANEL_MARGIN, (displayHeight - panelHeight) * 0.5f));
    ToolboxUI::pushFloatingPanelStyle();

    ImGui::BeginChild("Sol Arac Kutusu", ImVec2(panelWidth, panelHeight), ImGuiChildFlags_Borders,
                      ToolboxUI::floatingPanelFlags());

    for (const auto& tool : availableTools) {
        const bool selected = isToolActive(tool.id, state->tools.activeCanvasTool);

        if (ToolboxUI::toolButton(tool.name.c_str(), tool.icon, iconSide, selected, tool.tooltip.c_str())) {
            // Fırça zaten seçiliyken (silgi dahil) tekrar basmak modu değiştirmez.
            if (!selected) {
                state->tools.activeCanvasTool = tool.id;
            }
            // Yeni bir araç seçildiğinde sağ paneldeki ayar editörü kapanır.
            state->tools.activeAdjustment.clear();
        }
    }

    ImGui::EndChild();
    ToolboxUI::popFloatingPanelStyle();
}
