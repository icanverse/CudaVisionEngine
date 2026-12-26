#include "Processing/WorkspaceHistory.h"

#include "Data/LayerTree.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <unordered_set>

namespace Kui {

namespace {

bool sameAdjustments(const Kdata::AdjustmentContext& a, const Kdata::AdjustmentContext& b) {
    return a.brightness == b.brightness && a.contrast == b.contrast &&
           a.temperature == b.temperature && a.tint == b.tint &&
           a.hue == b.hue && a.saturation == b.saturation && a.lightness == b.lightness &&
           a.exposure == b.exposure && a.gamma == b.gamma &&
           a.shadows == b.shadows && a.highlights == b.highlights &&
           a.blur == b.blur && a.sharpen == b.sharpen;
}

// Seçili katman (activeLayerIndex) karşılaştırmaya girmez: seçim geri alma adımı değildir.
bool sameLayers(const Kdata::LayerData& a, const Kdata::LayerData& b) {
    if (a.layers.size() != b.layers.size()) return false;
    for (std::size_t i = 0; i < a.layers.size(); ++i) {
        const Kdata::Layer& x = a.layers[i];
        const Kdata::Layer& y = b.layers[i];
        if (x.id != y.id || x.name != y.name || x.type != y.type || x.blendMode != y.blendMode ||
            x.isVisible != y.isVisible || x.isLocked != y.isLocked || x.opacity != y.opacity ||
            x.isBackground != y.isBackground || x.adjustments.size() != y.adjustments.size() ||
            !x.text.sameContent(y.text) || !(x.shape == y.shape) || x.lighting != y.lighting || x.lightDepthLayerId != y.lightDepthLayerId ||
            !(x.material == y.material) || x.parentId != y.parentId || x.isClipped != y.isClipped || x.isRetouch != y.isRetouch ||
            !(x.pixelMask == y.pixelMask) || !(x.transform == y.transform)) {
            return false;
        }
        for (std::size_t k = 0; k < x.adjustments.size(); ++k) {
            const Kdata::LayerAdjustment& p = x.adjustments[k];
            const Kdata::LayerAdjustment& q = y.adjustments[k];
            if (p.id != q.id || p.kind != q.kind || p.isVisible != q.isVisible || p.params != q.params ||
                p.maskFeather != q.maskFeather || p.maskShapes != q.maskShapes || !(p.pixelMask == q.pixelMask)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

WorkspaceHistory::Step WorkspaceHistory::capture(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack) const {
    Step step;
    step.adjustments = state.tools.adjustmentCtx;
    step.layers = state.layers;
    step.selection = state.selection.shapes;
    step.crop = state.crop;
    step.content = layerStack.captureContent();
    step.contentSignature = layerStack.contentSignature();
    return step;
}

void WorkspaceHistory::reset(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack) {
    steps.clear();
    steps.push_back(capture(state, layerStack));
    current = 0;
    savedStep = 0;
    isSuspended = false;
}

void WorkspaceHistory::clear() {
    steps.clear();
    current = -1;
    savedStep = -1;
    isSuspended = false;
}

bool WorkspaceHistory::hasPendingChange(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack) const {
    if (current < 0) return false;
    const Step& last = steps[current];
    return !sameAdjustments(last.adjustments, state.tools.adjustmentCtx) || !sameLayers(last.layers, state.layers) ||
           last.selection != state.selection.shapes || !(last.crop == state.crop) ||
           last.contentSignature != layerStack.contentSignature();
}

void WorkspaceHistory::captureIfChanged(Kdata::WorkspaceStateData& state, const LayerStack& layerStack, bool interfaceBusy) {
    if (current < 0) return;
    updateFlags(state);
    if (isSuspended || interfaceBusy) return;
    if (!hasPendingChange(state, layerStack)) return;

    // Yeni dal: ileri adımlar atılır.
    steps.erase(steps.begin() + current + 1, steps.end());
    if (savedStep > current) savedStep = -2;   // kaydedilmiş durum artık ulaşılamaz

    steps.push_back(capture(state, layerStack));
    ++revision;
    current = static_cast<int>(steps.size()) - 1;

    if (steps.size() > maxSteps) {
        steps.erase(steps.begin());
        --current;
        if (savedStep >= 0) --savedStep;
    }
    enforceMemoryBudget(layerStack);
    updateFlags(state);
}

void WorkspaceHistory::apply(const Step& step, Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    ++revision;
    const int previousActive = state.layers.activeLayerIndex;
    const int previousId = state.layers.hasActiveLayer() ? state.layers.layers[previousActive].id : -1;
    const int previousAdjustment = state.layers.activeAdjustmentId;

    state.tools.adjustmentCtx = step.adjustments;
    const bool maskEditing = state.layers.maskEditing;
    const bool maskOverlay = state.layers.maskOverlay;
    state.layers = step.layers;
    state.layers.maskEditing = maskEditing;      // araç durumu geri alınmaz
    state.layers.maskOverlay = maskOverlay;
    state.layers.maskRequest = Kdata::MaskRequest::NONE;
    state.selection.shapes = step.selection;
    state.crop = step.crop;
    layerStack.restoreContent(step.content);

    // Seçim mümkünse korunur: önce aynı katman (taşınmış olabilir), yoksa aynı sıra.
    const int sameLayer = Kdata::LayerTree::indexOf(state.layers, previousId);
    if (sameLayer >= 0) {
        state.layers.activeLayerIndex = sameLayer;
    } else if (previousActive >= 0 && previousActive < static_cast<int>(state.layers.layers.size())) {
        state.layers.activeLayerIndex = previousActive;
    } else {
        state.layers.activeLayerIndex = std::max(0, static_cast<int>(state.layers.layers.size()) - 1);
    }

    // Seçili ayar hâlâ varsa seçili kalır, yoksa özellikler paneli kapanır.
    state.layers.activeAdjustmentId = -1;
    state.tools.activeAdjustment.clear();
    if (state.layers.hasActiveLayer()) {
        for (const Kdata::LayerAdjustment& adjustment : state.layers.layers[state.layers.activeLayerIndex].adjustments) {
            if (adjustment.id == previousAdjustment) {
                state.layers.activeAdjustmentId = adjustment.id;
                // Maskesi boyanmaya devam ediyorsa Özellikler maske fırçasında kalır.
                if (!maskEditing || !adjustment.pixelMask.exists()) state.tools.activeAdjustment = adjustment.kind;
            }
        }
    }

    // Geri yükleme imzayı değiştirir; adım bu yeni imzayla eşitlenir ki değişiklik sanılmasın.
    steps[current].contentSignature = layerStack.contentSignature();
    steps[current].layers.activeLayerIndex = state.layers.activeLayerIndex;
}

bool WorkspaceHistory::undo(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    if (!canUndo()) return false;
    --current;
    apply(steps[current], state, layerStack);
    updateFlags(state);
    return true;
}

bool WorkspaceHistory::redo(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    if (!canRedo()) return false;
    ++current;
    apply(steps[current], state, layerStack);
    updateFlags(state);
    return true;
}

bool WorkspaceHistory::handleAction(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    switch (state.tools.lastFiredAction) {
        case Kdata::InstantAction::UNDO:
            state.tools.lastFiredAction = Kdata::InstantAction::NONE;
            return undo(state, layerStack);
        case Kdata::InstantAction::REDO:
            state.tools.lastFiredAction = Kdata::InstantAction::NONE;
            return redo(state, layerStack);
        default:
            return false;
    }
}

void WorkspaceHistory::updateFlags(Kdata::WorkspaceStateData& state) const {
    state.history.canUndo = canUndo();
    state.history.canRedo = canRedo();
    state.history.currentStepIndex = current;
    state.history.totalSteps = static_cast<int>(steps.size());
    state.history.maxHistorySize = static_cast<int>(maxSteps);
}

std::size_t WorkspaceHistory::memoryBudget() {
    static const std::size_t budget = [] {
        std::size_t freeBytes = 0, totalBytes = 0;
        if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess || totalBytes == 0) {
            cudaGetLastError();
            return FALLBACK_BUDGET;
        }
        return static_cast<std::size_t>(static_cast<double>(totalBytes) * VRAM_BUDGET_FRACTION);
    }();
    return budget;
}

void WorkspaceHistory::enforceMemoryBudget(const LayerStack& layerStack) {
    // Katmanın şu anki tamponları zaten bellekte; geçmişin ek yükü yalnızca başka tamponlardır.
    std::unordered_set<const void*> live;
    const LayerStack::ContentSnapshot content = layerStack.captureContent();
    for (const auto* buffers : {&content.pixels, &content.masks}) {
        for (const auto& [id, buffer] : *buffers) live.insert(buffer.get());
    }

    const auto historyBytes = [&] {
        std::unordered_set<const void*> seen;
        std::size_t bytes = 0;
        for (const Step& step : steps) {
            for (const auto* buffers : {&step.content.pixels, &step.content.masks}) {
                for (const auto& [id, buffer] : *buffers) {
                    if (buffer && !live.count(buffer.get()) && seen.insert(buffer.get()).second) bytes += buffer->size();
                }
            }
        }
        return bytes;
    };

    const std::size_t budget = memoryBudget();
    std::size_t bytes = historyBytes();
    std::size_t dropped = 0;
    while (bytes > budget && steps.size() > MIN_STEPS && current > 0) {
        steps.erase(steps.begin());
        --current;
        if (savedStep >= 0) --savedStep;
        ++dropped;
        bytes = historyBytes();
    }
    if (dropped > 0) {
        std::cout << "[WorkspaceHistory] Bellek siniri (" << (budget >> 20) << " MB): en eski " << dropped
                  << " adim dusuruldu, gecmis " << (bytes >> 20) << " MB\n";
    }
}

} // namespace Kui
