#include "Layers/QuickContextToolbox.h"
#include "Layers/GradientEditor.h"
#include "Layers/LiquifyPanel.h"

bool QuickContextToolbox::hasBar(Kdata::CanvasTool tool) {
    switch (tool) {
        case Kdata::CanvasTool::SELECT_RECTANGLE:
        case Kdata::CanvasTool::SELECT_FREE:
        case Kdata::CanvasTool::SELECT_MAGNETIC:
        case Kdata::CanvasTool::SELECT_WAND:
        case Kdata::CanvasTool::CLONE_STAMP:
        case Kdata::CanvasTool::HEAL:
        case Kdata::CanvasTool::CROP:
        case Kdata::CanvasTool::TRANSFORM:
        case Kdata::CanvasTool::BRUSH:
        case Kdata::CanvasTool::ERASE:
        case Kdata::CanvasTool::COLOR_PICKER:
        case Kdata::CanvasTool::SHAPES:
        case Kdata::CanvasTool::GRADIENT:
        case Kdata::CanvasTool::LIQUIFY:
        case Kdata::CanvasTool::TEXT:
            return true;
        default:
            return false;
    }
}

void QuickContextToolbox::render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide) {
    if (!state) return;

    switch (state->tools.activeCanvasTool) {
        case Kdata::CanvasTool::SELECT_RECTANGLE:
        case Kdata::CanvasTool::SELECT_FREE:
        case Kdata::CanvasTool::SELECT_MAGNETIC:
        case Kdata::CanvasTool::SELECT_WAND:
            selectionToolbox.render(state, position, iconSide);
            break;

        case Kdata::CanvasTool::CLONE_STAMP:
        case Kdata::CanvasTool::HEAL:
            retouchToolbox.render(state, position, iconSide);
            break;

        case Kdata::CanvasTool::CROP:
            cropToolbox.render(state, position, iconSide);
            break;

        case Kdata::CanvasTool::TRANSFORM:
            transformToolbox.render(state, position, iconSide);
            break;

        case Kdata::CanvasTool::BRUSH:
        case Kdata::CanvasTool::ERASE:
        case Kdata::CanvasTool::COLOR_PICKER:
            drawToolbox.render(state, position, iconSide);
            break;

        case Kdata::CanvasTool::GRADIENT:
            Kui::GradientEditor::bar(*state, position, iconSide);
            break;

        case Kdata::CanvasTool::LIQUIFY:
            Kui::LiquifyPanel::bar(*state, position, iconSide);
            break;

        case Kdata::CanvasTool::SHAPES:
            shapeToolbox.render(state, position, iconSide);
            break;

        case Kdata::CanvasTool::TEXT:
            textToolbox.render(state, position, iconSide);
            break;

        default:
            // Kaydır aracı ve araç seçilmemişken yalnızca Baz Bar görünür.
            break;
    }
}
