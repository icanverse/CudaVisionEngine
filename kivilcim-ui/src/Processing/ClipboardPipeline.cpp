#include "Processing/ClipboardPipeline.h"

#include "Transform/WarpSampler.h"

#include "Data/LayerTree.h"
#include "OperationWrapper.cuh"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/SelectionPipeline.h"
#include "Processing/TransformPipeline.h"

#include <cuda_runtime.h>

#include <cmath>
#include <exception>
#include <iostream>

namespace Kui {

namespace {

const Kdata::Layer* activeLayer(const Kdata::WorkspaceStateData& state) {
    const Kdata::LayerData& layers = state.layers;
    return layers.hasActiveLayer() ? &layers.layers[layers.activeLayerIndex] : nullptr;
}

} // namespace

ClipboardPipeline::ClipboardPipeline() = default;
ClipboardPipeline::~ClipboardPipeline() = default;

void ClipboardPipeline::release() {
    cancelMove();
    clipboard.reset();
    moveRemainder.reset();
    moveFloating.reset();
    hasClipboard = false;
    clipboardWidth = 0;
    clipboardHeight = 0;
}

bool ClipboardPipeline::capture(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack,
                                AdjustmentPipeline& adjustments, const unsigned char* mask, Buffer& out) {
    const Kdata::Layer* layer = activeLayer(state);
    const int width = layerStack.getWidth();
    const int height = layerStack.getHeight();
    if (layer == nullptr || width <= 0 || height <= 0 || layer->type == Kdata::LayerType::DEPTH ||
        layer->type == Kdata::LayerType::MATERIAL || layer->type == Kdata::LayerType::ADJUSTMENT) return false;

    const std::size_t count = static_cast<std::size_t>(width) * height * 4;
    if (out.size() != count) out.resizeDiscard(count);

    if (layer->isBackground) {
        // Arka plan: ayarlanmış hali katmanların boyutunda (belge çözünürlüğü) opak RGBA8 olarak alınır.
        const float* adjusted = adjustments.adjustedBackgroundAt(state.layers, width, height);
        if (adjusted == nullptr) return false;
        OperationWrapper::convertRgbToRgba8(adjusted, out.data(), width, height, 3);
    } else {
        auto pixels = layerStack.pixelBuffer(layer->id);
        if (!pixels || pixels->size() != count) return false;
        if (layer->liquify != nullptr) {
            auto warped = std::make_shared<LayerStack::PixelBuffer>(count);
            Kutil::WarpSampler().rgba8(pixels->data(), warped->data(), width, height, *layer->liquify);
            pixels = warped;
        }
        const Kutil::TransformChain chain =
            Kdata::LayerTree::transformChain(state.layers, state.layers.activeLayerIndex, TransformPipeline::aspectOf(layerStack));
        if (chain.isIdentity()) {
            out.copyFromDevice(*pixels);
        } else {   // tuvalde göründüğü haliyle alınır
            Kutil::LayerResampler().rgba8(pixels->data(), width, height, out.data(), width, height, chain);
        }
    }

    OperationWrapper::scaleAlphaByMask(out.data(), mask, width, height, false);
    return true;
}

bool ClipboardPipeline::canRemove(const Kdata::WorkspaceStateData& state) {
    const Kdata::Layer* layer = activeLayer(state);
    return layer != nullptr && layer->type == Kdata::LayerType::PIXEL && !layer->isBackground && !layer->isLocked;
}

bool ClipboardPipeline::isTransformed(const Kdata::WorkspaceStateData& state) {
    return !Kdata::LayerTree::transformChain(state.layers, state.layers.activeLayerIndex, 1.0f).isIdentity();
}

bool ClipboardPipeline::removeSelected(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const unsigned char* mask) {
    if (!canRemove(state)) return false;
    layerStack.bakeLiquify(state.layers.layers[state.layers.activeLayerIndex]);
    LayerStack::PixelBuffer* target = layerStack.beginPixelWrite(activeLayer(state)->id);
    if (target == nullptr) return false;
    TransformPipeline mapper;
    Buffer mapped;
    mask = mapper.maskForLayer(mask, state.layers, state.layers.activeLayerIndex, layerStack, mapped);
    OperationWrapper::scaleAlphaByMask(target->data(), mask, layerStack.getWidth(), layerStack.getHeight(), true);
    return true;
}

int ClipboardPipeline::pasteAsLayer(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const Buffer& pixels) {
    const int id = layerStack.addPixelLayer(state.layers);
    if (id < 0) return -1;
    Kdata::LayerTree::placeOutsideTransforms(state.layers, id);
    LayerStack::PixelBuffer* target = layerStack.beginPixelWrite(id);
    if (target == nullptr || target->size() != pixels.size()) return -1;
    target->copyFromDevice(pixels);
    LayerAdjustments::selectLayer(state, state.layers.activeLayerIndex);
    return id;
}

void ClipboardPipeline::handleAction(Kdata::WorkspaceStateData& state, LayerStack& layerStack,
                                     AdjustmentPipeline& adjustments, const SelectionPipeline& selection) {
    const Kdata::InstantAction action = state.tools.lastFiredAction;
    switch (action) {
        case Kdata::InstantAction::COPY:
        case Kdata::InstantAction::CUT:
        case Kdata::InstantAction::PASTE:
        case Kdata::InstantAction::COPY_TO_LAYER:
        case Kdata::InstantAction::CUT_TO_LAYER:
        case Kdata::InstantAction::ACTION_DELETE:
            break;
        default:
            return;
    }
    state.tools.lastFiredAction = Kdata::InstantAction::NONE;

    const unsigned char* mask = selection.maskData();   // seçim yoksa katmanın tamamı
    try {
        switch (action) {
            case Kdata::InstantAction::COPY:
            case Kdata::InstantAction::CUT:
                if (capture(state, layerStack, adjustments, mask, clipboard)) {
                    hasClipboard = true;
                    clipboardWidth = layerStack.getWidth();
                    clipboardHeight = layerStack.getHeight();
                    // Arka plan / metin katmanında kes, kopyala gibi davranır.
                    if (action == Kdata::InstantAction::CUT) removeSelected(state, layerStack, mask);
                }
                break;

            case Kdata::InstantAction::PASTE:
                if (!hasClipboard) break;
                if (clipboardWidth != layerStack.getWidth() || clipboardHeight != layerStack.getHeight()) {
                    std::cerr << "[Clipboard] Pano baska boyutta bir projeden; yapistirilmadi.\n";
                    break;
                }
                pasteAsLayer(state, layerStack, clipboard);
                break;

            case Kdata::InstantAction::COPY_TO_LAYER:
            case Kdata::InstantAction::CUT_TO_LAYER: {
                Buffer piece;
                if (!capture(state, layerStack, adjustments, mask, piece)) break;
                if (action == Kdata::InstantAction::CUT_TO_LAYER) removeSelected(state, layerStack, mask);
                pasteAsLayer(state, layerStack, piece);
                break;
            }

            case Kdata::InstantAction::ACTION_DELETE:
                // Silmek için seçim gerekir (seçimsiz Delete katmanı boşaltmaz).
                if (mask != nullptr) removeSelected(state, layerStack, mask);
                break;

            default:
                break;
        }
    } catch (const std::exception& error) {
        std::cerr << "[Clipboard] Islem basarisiz: " << error.what() << "\n";
    }
}

void ClipboardPipeline::cancelMove() {
    moving = false;
    moveLayerId = -1;
    moveTarget = nullptr;
    moveTargetKeep.reset();
    moveStartShapes.clear();
}

void ClipboardPipeline::updateMove(Kdata::WorkspaceStateData& state, LayerStack& layerStack,
                                   AdjustmentPipeline& adjustments, const SelectionPipeline& selection) {
    Kdata::MoveInput& input = state.moveInput;
    const int width = layerStack.getWidth();
    const int height = layerStack.getHeight();

    try {
        if (input.began) {
            cancelMove();
            const Kdata::Layer* layer = activeLayer(state);
            const bool movable = layer != nullptr && !layer->isLocked && layer->type != Kdata::LayerType::DEPTH &&
                                 layer->type != Kdata::LayerType::MATERIAL && layer->type != Kdata::LayerType::ADJUSTMENT;

            if (movable && capture(state, layerStack, adjustments, selection.maskData(), moveFloating)) {
                const std::size_t count = static_cast<std::size_t>(width) * height * 4;
                if (moveRemainder.size() != count) moveRemainder.resizeDiscard(count);

                if (canRemove(state) && isTransformed(state)) {
                    // Dönüştürülmüş katman: parça yerinden kesilir, göründüğü haliyle yeni katmanda taşınır.
                    removeSelected(state, layerStack, selection.maskData());
                    layerStack.markContentChanged();
                    moveRemainder.zero();
                    moveLayerId = layerStack.addPixelLayer(state.layers);
                    if (moveLayerId >= 0) Kdata::LayerTree::placeOutsideTransforms(state.layers, moveLayerId);
                    if (moveLayerId >= 0) LayerAdjustments::selectLayer(state, state.layers.activeLayerIndex);
                } else if (canRemove(state)) {
                    // Piksel katmanı: parça yerinden kalkar, katman yerinde kalır.
                    moveLayerId = layer->id;
                    layerStack.bakeLiquify(state.layers.layers[state.layers.activeLayerIndex]);
                    moveRemainder.copyFromDevice(*layerStack.pixelBuffer(moveLayerId));
                    OperationWrapper::scaleAlphaByMask(moveRemainder.data(), selection.maskData(), width, height, true);
                } else {
                    // Arka plan / metin değişmez: taşınan parça yeni katmana gider.
                    moveRemainder.zero();
                    moveLayerId = layerStack.addPixelLayer(state.layers);
                    if (moveLayerId >= 0) Kdata::LayerTree::placeOutsideTransforms(state.layers, moveLayerId);
                    if (moveLayerId >= 0) LayerAdjustments::selectLayer(state, state.layers.activeLayerIndex);
                }

                moveTarget = moveLayerId >= 0 ? layerStack.beginPixelWrite(moveLayerId) : nullptr;
                moveTargetKeep = moveLayerId >= 0 ? layerStack.pixelBuffer(moveLayerId) : nullptr;
                moveStartShapes = state.selection.shapes;
                moving = moveTarget != nullptr;
            }
        }

        if (moving && (input.active || input.ended)) {
            // Görüntüde y aşağı; tamponda satır 0 alt kenar → dikey kayma ters işaretli.
            const int offsetX = static_cast<int>(std::lround(input.offsetX * width));
            const int offsetY = static_cast<int>(std::lround(input.offsetY * height));
            OperationWrapper::compositeOffsetRgba8(moveTarget->data(), moveRemainder.data(), moveFloating.data(),
                                                   width, height, offsetX, -offsetY);
            layerStack.markContentChanged();

            // Seçim de parçayla birlikte kayar.
            state.selection.shapes = moveStartShapes;
            for (Kutil::SelectionShape& shape : state.selection.shapes) {
                for (Kutil::RoiPoint& point : shape.points) {
                    point.x += static_cast<float>(offsetX) / width;
                    point.y += static_cast<float>(offsetY) / height;
                }
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "[Clipboard] Tasima basarisiz: " << error.what() << "\n";
        cancelMove();
    }

    if (input.ended) cancelMove();
    input.began = false;
    input.ended = false;
}

} // namespace Kui
