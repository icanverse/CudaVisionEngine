#include "Processing/ColorPicker.h"

#include <algorithm>

namespace Kui {

void ColorPicker::update(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& adjustments) {
    Kdata::ColorPickInput& input = state.colorPick;
    const bool commit = input.commit;
    input.commit = false;
    if (!input.active) return;
    input.valid = adjustments.readColor(input.x, input.y, state.tools.colorPickCtx.sampleSide, input.color);
    if (!commit || !input.valid) return;
    std::copy(input.color, input.color + 3, state.tools.brushCtx.color);
    std::copy(input.color, input.color + 3, state.tools.shapeCtx.style.color);
    std::copy(input.color, input.color + 3, state.tools.textCtx.style.color);
}

} // namespace Kui
