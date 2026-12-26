#include "Processing/MaskOperations.h"

#include "Mask/SelectionMask.h"
#include "OperationWrapper.cuh"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "Processing/SelectionPipeline.h"
#include "Processing/TransformPipeline.h"

#include <exception>
#include <iostream>

namespace Kui {

void MaskOperations::beginEditing(Kdata::WorkspaceStateData& state) {
    const Kdata::PixelMask* mask = state.layers.activeMask();
    if (mask == nullptr) return;
    if (!mask->exists()) state.layers.maskRequest = Kdata::MaskRequest::ADD;
    state.layers.maskEditing = true;
    state.tools.activeCanvasTool = Kdata::CanvasTool::BRUSH;
    state.tools.activeAdjustment.clear();   // Özellikler fırçayı gösterir; ayar seçili kalır
}

bool MaskOperations::apply(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const SelectionPipeline& selection,
                           int projectWidth, Kdata::MaskRequest request) {
    Kdata::LayerData& layers = state.layers;
    Kdata::PixelMask* mask = layers.activeMask();
    if (mask == nullptr) return false;
    Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    if (layer.isLocked) return false;
    Kdata::LayerAdjustment* adjustment = LayerAdjustments::findActive(layers);
    const int width = layerStack.getWidth();
    const int height = layerStack.getHeight();
    // Maskeler katmanın uzayındadır: katman dönüştürülmüşse seçim oraya taşınır.
    TransformPipeline mapper;
    LayerStack::PixelBuffer mapped;
    const bool usesSelection = request == Kdata::MaskRequest::ADD || request == Kdata::MaskRequest::ADD_HIDDEN ||
                               request == Kdata::MaskRequest::FROM_SELECTION;
    const unsigned char* selected = usesSelection && selection.hasSelection()
        ? mapper.maskForLayer(selection.maskData(), layers, layers.activeLayerIndex, layerStack, mapped) : nullptr;

    switch (request) {
        case Kdata::MaskRequest::ADD:
        case Kdata::MaskRequest::ADD_HIDDEN: {
            if (mask->exists()) return false;
            const bool hidden = request == Kdata::MaskRequest::ADD_HIDDEN;
            Kutil::SelectionMask shapes;
            const unsigned char* source = selected;
            if (adjustment != nullptr && !adjustment->maskShapes.empty()) {   // ayarın şekil maskesi piksele çevrilir
                shapes.resize(width, height);
                shapes.update(adjustment->maskShapes, SelectionPipeline::featherToProxy(adjustment->maskFeather, width, projectWidth), true);
                source = shapes.data();
            }
            const int id = layerStack.createMask(layers, source, hidden && source == nullptr ? 0 : 255);
            if (id == 0) return false;
            if (hidden && source != nullptr) {
                if (LayerStack::PixelBuffer* target = layerStack.beginMaskWrite(id)) OperationWrapper::invertMask8(target->data(), width, height);
            }
            *mask = {id, true};
            if (adjustment != nullptr) {
                adjustment->maskShapes.clear();
                adjustment->maskFeather = 0.0f;
            }
            // Boş maskede fırça işe yarayan yönde başlar: görünen yerde gizler, gizlenende gösterir.
            state.tools.brushCtx.maskReveal = hidden;
            return true;
        }

        case Kdata::MaskRequest::FROM_SELECTION: {
            if (selected == nullptr) return false;
            const int id = layerStack.createMask(layers, selected);
            if (id == 0) return false;
            *mask = {id, true};
            if (adjustment != nullptr) {
                adjustment->maskShapes.clear();
                adjustment->maskFeather = 0.0f;
            }
            return true;
        }

        case Kdata::MaskRequest::INVERT: {
            LayerStack::PixelBuffer* target = layerStack.beginMaskWrite(mask->id);
            if (target == nullptr) return false;
            OperationWrapper::invertMask8(target->data(), width, height);
            return true;
        }

        case Kdata::MaskRequest::REMOVE:
            if (!mask->exists()) return false;
            *mask = {};
            return true;

        case Kdata::MaskRequest::APPLY: {
            if (adjustment != nullptr || layer.type != Kdata::LayerType::PIXEL || layer.isBackground || !mask->exists()) return false;
            const auto source = layerStack.maskBuffer(mask->id);
            LayerStack::PixelBuffer* target = source ? layerStack.beginPixelWrite(layer.id) : nullptr;
            if (target == nullptr) return false;
            OperationWrapper::scaleAlphaByMask(target->data(), source->data(), width, height, false);
            layerStack.markContentChanged();
            *mask = {};
            return true;
        }

        case Kdata::MaskRequest::NONE:
            break;
    }
    return false;
}

bool MaskOperations::update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const SelectionPipeline& selection,
                            int projectWidth) {
    Kdata::LayerData& layers = state.layers;
    const Kdata::MaskRequest request = layers.maskRequest;
    layers.maskRequest = Kdata::MaskRequest::NONE;

    bool changed = false;
    if (request != Kdata::MaskRequest::NONE) {
        try {
            changed = apply(state, layerStack, selection, projectWidth, request);
        } catch (const std::exception& error) {
            std::cerr << "[Maske] Islem basarisiz: " << error.what() << "\n";
        }
        if (changed) layerStack.pruneMasks(layers);
    }
    if (layers.maskEditing && !editing(layers)) layers.maskEditing = false;   // silindi ya da geri alındı
    return changed;
}

} // namespace Kui
