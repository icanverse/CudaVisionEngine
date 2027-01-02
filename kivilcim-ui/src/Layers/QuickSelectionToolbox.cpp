#include "Layers/QuickSelectionToolbox.h"
#include "Platform/Locale.h"
#include "Theme/SircaWidgets.h"
#include "Layers/ToolboxIconButton.h"
#include "Data/ToolRegistry.h"
#include "Dialogs/SubjectDialog.h"

using Kcore::tr;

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
        if (ToolboxUI::toolButton("Degnek##Color", Icon::Magic_Wand, iconSide, !color.range, tr("Sihirli değnek: tıklanan yere benzeyen alan"))) color.range = false;
        ToolboxUI::barNext();
        if (ToolboxUI::toolButton("Aralik##Color", Icon::Swatches, iconSide, color.range,
                                  tr("Renk aralığı: rengi resmin tamamında bulur; Shift+tık yeni örnek ekler"))) color.range = true;
        ToolboxUI::barSeparator(iconSide);
        ToolboxUI::barLabel(tr("Tolerans"), iconSide);
        ToolboxUI::barNext();
        ToolboxUI::pushInlineFieldStyle(iconSide);
        ImGui::SetNextItemWidth(130.0f);
        Kui::SircaWidgets::slider("##ColorTolerance", &color.tolerance, 0.0f, 100.0f, "%.0f");
        ToolboxUI::popInlineFieldStyle();
        ImGui::SetItemTooltip(tr("Renk farkına izin. Tıkladıktan sonra değiştirince seçim yenilenir."));
        ToolboxUI::barSeparator(iconSide);
    }

    // Elle çizmeden: ana konuyu program bulur.
    ToolboxUI::pushInlineFieldStyle(iconSide);
    if (ImGui::Button(tr("Konuyu seç##Selection"))) Kui::SubjectDialog::request(*state, Kdata::SubjectAction::SELECT);
    ToolboxUI::popInlineFieldStyle();
    ImGui::SetItemTooltip(tr("Görüntünün ana konusunu (kişi, ürün, hayvan…) yapay zekâ ile seçer."));
    ToolboxUI::barSeparator(iconSide);

    ToolboxUI::barLabel(tr("Yumuşatma"), iconSide);
    ToolboxUI::barNext();
    ToolboxUI::pushInlineFieldStyle(iconSide);
    ImGui::SetNextItemWidth(170.0f);
    Kui::SircaWidgets::slider("##SelectionFeather", &selection.feather, 0.0f, 250.0f, "%.0f px");
    ToolboxUI::popInlineFieldStyle();
    ImGui::SetItemTooltip(tr("Seçim kenarının yumuşatma yarıçapı"));

    if (state->selection.hasSelection()) {
        ToolboxUI::barSeparator(iconSide);
        if (ToolboxUI::toolButton("Kaldir##Selection", Icon::Deselect, iconSide, false, tr("Seçimi kaldır (Esc)"))) state->selection.clear();
    }

    ToolboxUI::endBar();
}
