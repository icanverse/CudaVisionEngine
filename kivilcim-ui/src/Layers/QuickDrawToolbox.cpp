#include "Layers/QuickDrawToolbox.h"
#include "Theme/SircaWidgets.h"
#include "Layers/ToolboxIconButton.h"

void QuickDrawToolbox::render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide) {
    if (!state) return;

    Kdata::ToolData& tools = state->tools;
    const bool brushing = tools.activeCanvasTool == Kdata::CanvasTool::BRUSH;
    const bool erasing = tools.activeCanvasTool == Kdata::CanvasTool::ERASE;
    const bool pickingColor = tools.activeCanvasTool == Kdata::CanvasTool::COLOR_PICKER;

    ToolboxUI::beginBar("Cizim Bar", position, iconSide);

    if (pickingColor) {
        // Renk seçici: ön plan rengini hex ile birlikte gösterir.
        ToolboxUI::barIcon(Icon::Color, iconSide);
        ToolboxUI::barLabel("Ön plan rengi", iconSide);
        ToolboxUI::barNext();

        ToolboxUI::pushInlineFieldStyle(iconSide);
        ImGui::SetNextItemWidth(190.0f);
        ImGui::ColorEdit4("##DrawForeground", tools.brushCtx.color,
                          ImGuiColorEditFlags_DisplayHex | ImGuiColorEditFlags_AlphaBar |
                          ImGuiColorEditFlags_AlphaPreviewHalf | ImGuiColorEditFlags_NoLabel);
        ToolboxUI::popInlineFieldStyle();

        ToolboxUI::endBar();
        return;
    }

    if (ToolboxUI::toolButton("Firca##Draw", Icon::Brush, iconSide, brushing, "Fırça")) {
        tools.activeCanvasTool = Kdata::CanvasTool::BRUSH;
    }
    ToolboxUI::barNext();
    if (ToolboxUI::toolButton("Silgi##Draw", Icon::Erase, iconSide, erasing, "Silgi")) {
        tools.activeCanvasTool = Kdata::CanvasTool::ERASE;
    }

    ToolboxUI::barSeparator(iconSide);

    float& radius = erasing ? tools.eraseCtx.radius : tools.brushCtx.radius;

    ToolboxUI::barLabel("Boyut", iconSide);
    ToolboxUI::barNext();
    ToolboxUI::pushInlineFieldStyle(iconSide);
    ImGui::SetNextItemWidth(180.0f);
    Kui::SircaWidgets::slider("##DrawRadius", &radius, 1.0f, 300.0f, "%.0f px", Kui::SircaWidgets::SliderOptions{true});
    ToolboxUI::popInlineFieldStyle();
    ToolboxUI::barNext();

    if (erasing) {
        ToolboxUI::barLabel("Opaklık", iconSide);
        ToolboxUI::barNext();
        ToolboxUI::pushInlineFieldStyle(iconSide);
        ToolboxUI::percentSlider("##EraseOpacity", tools.eraseCtx.opacity, 150.0f);
        ToolboxUI::popInlineFieldStyle();
    } else {
        ToolboxUI::barLabel("Sertlik", iconSide);
        ToolboxUI::barNext();
        ToolboxUI::pushInlineFieldStyle(iconSide);
        ToolboxUI::percentSlider("##BrushHardness", tools.brushCtx.hardness, 150.0f);
        ToolboxUI::popInlineFieldStyle();

        ToolboxUI::barSeparator(iconSide);

        ToolboxUI::pushInlineFieldStyle(iconSide);
        ToolboxUI::colorSwatch("##BrushColor", tools.brushCtx.color);
        ToolboxUI::popInlineFieldStyle();
        ImGui::SetItemTooltip("Fırça rengi");
    }

    ToolboxUI::endBar();
}
