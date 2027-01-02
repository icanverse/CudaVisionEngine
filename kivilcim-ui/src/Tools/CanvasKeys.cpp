#include "Tools/CanvasKeys.h"

#include "Processing/ClipboardPipeline.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"

namespace Kui {

bool CanvasKeys::isDrafting(const Kdata::WorkspaceStateData& state) {
    return state.magnetic.active || !state.shapeEdit.draft.empty() || state.textEdit.layerId >= 0 || state.moveInput.active;
}

void CanvasKeys::pressDelete(Kdata::WorkspaceStateData& state) {
    if (isDrafting(state) || !state.layers.hasActiveLayer()) return;
    const Kdata::Layer& layer = state.layers.layers[state.layers.activeLayerIndex];

    if (state.selection.hasSelection()) {
        // Metin, şekil, ışık gibi katmanlarda silinecek piksel yoktur: katmanın kendisi silinir.
        if (ClipboardPipeline::canRemove(state)) {
            state.tools.lastFiredAction = Kdata::InstantAction::ACTION_DELETE;
            return;
        }
        if (layer.type == Kdata::LayerType::PIXEL) return;   // arka plan ya da kilitli
    }
    if (state.layers.maskEditing || layer.isLocked) return;
    if (LayerAdjustments::removeActive(state)) return;
    if (LayerStack::canDelete(state.layers)) state.tools.lastFiredAction = Kdata::InstantAction::LAYER_DELETE;
}

void CanvasKeys::pressEscape(Kdata::WorkspaceStateData& state) {
    const Kdata::CanvasTool tool = state.tools.activeCanvasTool;
    if (isDrafting(state) || tool == Kdata::CanvasTool::CROP || tool == Kdata::CanvasTool::TRANSFORM ||
        state.pages.gridView || state.pages.focusMode || state.assistant.focused) return;
    if (state.editors.lightEffects.previewing) {
        state.editors.lightEffects.request = Kdata::LightEffectRequest::CANCEL;
        return;
    }
    if (state.selection.hasSelection()) state.selection.clear();
    else state.layers.maskEditing = false;
}

} // namespace Kui
