#include "Layers/QuickShapeToolbox.h"
#include "Theme/SircaWidgets.h"
#include "Layers/ToolboxIconButton.h"
#include "Data/ToolRegistry.h"

void QuickShapeToolbox::render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide) {
    if (!state) return;

    Kdata::ShapeToolContext& shape = state->tools.shapeCtx;
    const auto& shapeTools = UIRegistry::ToolRegistry::getShapeTools();

    ToolboxUI::beginBar("Sekil Bar", position, iconSide);

    for (std::size_t i = 0; i < shapeTools.size(); ++i) {
        const auto& tool = shapeTools[i];
        if (ToolboxUI::toolButton(tool.name.c_str(), tool.icon, iconSide,
                                  shape.currentShape == tool.id, tool.tooltip.c_str())) {
            shape.currentShape = tool.id;
        }
        if (i + 1 < shapeTools.size()) ToolboxUI::barNext();
    }

    ToolboxUI::barSeparator(iconSide);

    // Çizgi yalnızca kontur olarak çizilebilir.
    const bool isLine = shape.currentShape == Kdata::ShapeType::LINE;
    const bool stroke = isLine || shape.drawMode == Kdata::ShapeDrawMode::STROKE;

    if (ToolboxUI::toolButton("Kontur##Shape", Icon::Shape_Stroke, iconSide, stroke, "Kontur")) {
        shape.drawMode = Kdata::ShapeDrawMode::STROKE;
    }
    ToolboxUI::barNext();
    ImGui::BeginDisabled(isLine);
    if (ToolboxUI::toolButton("Dolgu##Shape", Icon::Shape_Fill, iconSide, !stroke, "Dolgu")) {
        shape.drawMode = Kdata::ShapeDrawMode::FILL;
    }
    ImGui::EndDisabled();

    ToolboxUI::barSeparator(iconSide);

    if (stroke) {
        ToolboxUI::barLabel("Kalınlık", iconSide);
        ToolboxUI::barNext();
        ToolboxUI::pushInlineFieldStyle(iconSide);
        ImGui::SetNextItemWidth(170.0f);
        Kui::SircaWidgets::slider("##ShapeThickness", &shape.thickness, 1.0f, 64.0f, "%.0f px");
        ToolboxUI::popInlineFieldStyle();
        ToolboxUI::barNext();
    }

    ToolboxUI::pushInlineFieldStyle(iconSide);
    ToolboxUI::colorSwatch("##ShapeColor", shape.color);
    ToolboxUI::popInlineFieldStyle();
    ImGui::SetItemTooltip("Şekil rengi");

    ToolboxUI::endBar();
}
