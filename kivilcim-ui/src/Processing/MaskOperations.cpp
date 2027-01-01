#include "Processing/MaskOperations.h"

#include "Data/LayerTree.h"
#include "Mask/SelectionMask.h"
#include "OperationWrapper.cuh"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "Processing/SelectionPipeline.h"
#include "Processing/TransformPipeline.h"
#include "Shape/GradientRasterizer.h"

#include <algorithm>
#include <exception>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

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
            state.selection.clear();   // seçim maskeye dönüştü; kalsaydı sonraki fırça onunla sınırlanırdı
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
            if (source) layerStack.bakeLiquify(layer);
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

void MaskOperations::bakeRasterShapes(Kdata::LayerData& layers, LayerStack& layerStack, int projectWidth) {
    for (int i = 0; i < static_cast<int>(layers.layers.size()); ++i) {
        const auto bake = [&](std::vector<Kutil::SelectionShape>& shapes, float& feather) {
            const int width = layerStack.getWidth(), height = layerStack.getHeight();
            Kutil::SelectionMask mask;
            mask.resize(width, height);
            mask.update(shapes, SelectionPipeline::featherToProxy(feather, width, projectWidth), true);
            TransformPipeline mapper;
            LayerStack::PixelBuffer mapped;
            const unsigned char* source = mask.data() != nullptr ? mapper.maskForLayer(mask.data(), layers, i, layerStack, mapped) : nullptr;
            const int id = layerStack.createMask(layers, source, 0);
            shapes.clear();
            feather = 0.0f;
            return id;
        };
        Kdata::Layer& layer = layers.layers[i];
        for (Kdata::LayerAdjustment& adjustment : layer.adjustments) {
            if (!Kutil::hasRasterShape(adjustment.maskShapes)) continue;
            adjustment.maskSource = Kutil::selectionSignature(adjustment.maskShapes, adjustment.maskFeather);
            const int id = bake(adjustment.maskShapes, adjustment.maskFeather);
            if (id != 0) adjustment.pixelMask = {id, true};
        }
        if (Kutil::hasRasterShape(layer.material.maskShapes)) {
            const int id = bake(layer.material.maskShapes, layer.material.maskFeather);
            if (id != 0) layer.pixelMask = {id, true};
        }
    }
}

bool MaskOperations::applyGradient(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const SelectionPipeline& selection) {
    Kdata::LayerData& layers = state.layers;
    if (!editing(layers) || layers.layers[layers.activeLayerIndex].isLocked) return false;
    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    const Kdata::GradientToolContext& context = state.tools.gradientCtx;
    const Kutil::TransformChain chain = Kdata::LayerTree::transformChain(layers, layers.activeLayerIndex, static_cast<float>(width) / std::max(height, 1));
    std::vector<unsigned char> values;
    Kutil::GradientRasterizer::mask(context.maskKind, chain.unmap(state.gradientEdit.maskStart), chain.unmap(state.gradientEdit.maskEnd),
                                    context.maskReversed, width, height, values);

    TransformPipeline mapper;
    LayerStack::PixelBuffer mapped;
    const unsigned char* selected = selection.hasSelection()
        ? mapper.maskForLayer(selection.maskData(), layers, layers.activeLayerIndex, layerStack, mapped) : nullptr;
    LayerStack::PixelBuffer* target = layerStack.beginMaskWrite(layers.activeMask()->id);
    if (target == nullptr) return false;
    if (context.maskMultiply || selected != nullptr) {
        std::vector<unsigned char> old(values.size()), chosen;
        target->copyToHost(old.data(), old.size());
        if (selected != nullptr) {
            chosen.resize(values.size());
            if (cudaMemcpy(chosen.data(), selected, chosen.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        }
        for (std::size_t i = 0; i < values.size(); ++i) {
            int value = values[i];
            if (context.maskMultiply) value = (value * old[i] + 127) / 255;
            if (selected != nullptr) value = (value * chosen[i] + old[i] * (255 - chosen[i]) + 127) / 255;
            values[i] = static_cast<unsigned char>(value);
        }
    }
    target->copyFromHost(values.data(), values.size());
    return true;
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
    if (state.gradientEdit.maskRequested) {
        state.gradientEdit.maskRequested = false;
        try {
            changed = applyGradient(state, layerStack, selection) || changed;
        } catch (const std::exception& error) {
            std::cerr << "[Maske] Degrade yazilamadi: " << error.what() << "\n";
        }
    }
    try {
        bakeRasterShapes(layers, layerStack, projectWidth);
    } catch (const std::exception& error) {
        std::cerr << "[Maske] Piksel secimi maskeye cevrilemedi: " << error.what() << "\n";
    }
    if (layers.maskEditing && !editing(layers)) layers.maskEditing = false;   // silindi ya da geri alındı
    return changed;
}

} // namespace Kui
