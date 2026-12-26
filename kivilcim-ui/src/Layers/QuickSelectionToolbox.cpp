#include "Layers/QuickSelectionToolbox.h"
#include "Theme/SircaWidgets.h"
#include "Layers/ToolboxIconButton.h"
#include "Data/ToolRegistry.h"

void QuickSelectionToolbox::render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide) {
    if (!state) return;

    Kdata::SelectionToolContext& selection = state->tools.selectionCtx;
    const auto& modes = UIRegistry::ToolRegistry::getSelectionModes();

    ToolboxUI::beginBar("Secim Bar", position, iconSide);

    for (std::size_t i = 0; i < modes.size(); ++i) {
        const auto& mode = modes[i];
        if (ToolboxUI::toolButton(mode.name.c_str(), mode.icon, iconSide,
                                  selection.mode == mode.id, mode.tooltip.c_str())) {
            selection.mode = mode.id;
        }
        if (i + 1 < modes.size()) ToolboxUI::barNext();
    }

    ToolboxUI::barSeparator(iconSide);

    if (state->tools.activeCanvasTool == Kdata::CanvasTool::SELECT_WAND) {
        Kdata::ColorSelectContext& color = state->tools.colorSelectCtx;
        if (ToolboxUI::toolButton("Degnek##Color", Icon::Magic_Wand, iconSide, !color.range, "Sihirli değnek: tıklanan yere benzeyen alan")) color.range = false;
        ToolboxUI::barNext();
        if (ToolboxUI::toolButton("Aralik##Color", Icon::Swatches, iconSide, color.range,
                                  "Renk aralığı: rengi resmin tamamında bulur; Shift+tık yeni örnek ekler")) color.range = true;
        ToolboxUI::barSeparator(iconSide);
        ToolboxUI::barLabel("Tolerans", iconSide);
        ToolboxUI::barNext();
        ToolboxUI::pushInlineFieldStyle(iconSide);
        ImGui::SetNextItemWidth(130.0f);
        Kui::SircaWidgets::slider("##ColorTolerance", &color.tolerance, 0.0f, 100.0f, "%.0f");
        ToolboxUI::popInlineFieldStyle();
        ImGui::SetItemTooltip("Renk farkına izin. Tıkladıktan sonra değiştirince seçim yenilenir.");
        ToolboxUI::barSeparator(iconSide);
    }

    ToolboxUI::barLabel("Yumuşatma", iconSide);
    ToolboxUI::barNext();
    ToolboxUI::pushInlineFieldStyle(iconSide);
    ImGui::SetNextItemWidth(170.0f);
    Kui::SircaWidgets::slider("##SelectionFeather", &selection.feather, 0.0f, 250.0f, "%.0f px");
    ToolboxUI::popInlineFieldStyle();
    ImGui::SetItemTooltip("Seçim kenarının yumuşatma yarıçapı");

    ToolboxUI::endBar();
}
