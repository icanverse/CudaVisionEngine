#include "Layers/QuickShapeToolbox.h"
#include "Platform/Locale.h"
#include "Theme/SircaWidgets.h"
#include "Layers/ToolboxIconButton.h"
#include "Data/ToolRegistry.h"

using Kcore::tr;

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
    const bool stroke = isLine || shape.style.drawMode == Kdata::ShapeDrawMode::STROKE;

    if (ToolboxUI::toolButton("Kontur##Shape", Icon::Shape_Stroke, iconSide, stroke, tr("Kontur"))) {
        shape.style.drawMode = Kdata::ShapeDrawMode::STROKE;
    }
    ToolboxUI::barNext();
    ImGui::BeginDisabled(isLine);
    if (ToolboxUI::toolButton("Dolgu##Shape", Icon::Shape_Fill, iconSide, !stroke, tr("Dolgu"))) {
        shape.style.drawMode = Kdata::ShapeDrawMode::FILL;
    }
    ImGui::EndDisabled();

    ToolboxUI::barSeparator(iconSide);

    if (stroke) {
        ToolboxUI::barLabel(tr("Kalınlık"), iconSide);
        ToolboxUI::barNext();
        ToolboxUI::pushInlineFieldStyle(iconSide);
        ImGui::SetNextItemWidth(170.0f);
        Kui::SircaWidgets::slider("##ShapeThickness", &shape.style.thickness, 0.5f, 300.0f, "%.1f px", Kui::SircaWidgets::SliderOptions{true});
        ToolboxUI::popInlineFieldStyle();
        ToolboxUI::barNext();
    }

    if (shape.currentShape == Kdata::ShapeType::SQUARE) {
        ToolboxUI::barLabel(tr("Köşe"), iconSide);
        ToolboxUI::barNext();
        ToolboxUI::pushInlineFieldStyle(iconSide);
        ImGui::SetNextItemWidth(130.0f);
        Kui::SircaWidgets::slider("##ShapeCorner", &shape.style.cornerRadius, 0.0f, 500.0f, "%.0f px", Kui::SircaWidgets::SliderOptions{true});
        ToolboxUI::popInlineFieldStyle();
        ToolboxUI::barNext();
    } else if (shape.currentShape == Kdata::ShapeType::VECTOR) {
        if (ToolboxUI::toolButton("Yumusak##Shape", Icon::Curves, iconSide, shape.style.smooth, tr("Yumuşak eğri"))) {
            shape.style.smooth = !shape.style.smooth;
        }
        ToolboxUI::barNext();
    }

    ToolboxUI::pushInlineFieldStyle(iconSide);
    ToolboxUI::colorSwatch("##ShapeColor", shape.style.color);
    ToolboxUI::popInlineFieldStyle();
    ImGui::SetItemTooltip(tr("Şekil rengi"));

    ToolboxUI::endBar();
}
