#include "Processing/RetouchPipeline.h"

#include "Data/LayerTree.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/SelectionPipeline.h"
#include "Processing/TransformPipeline.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>

namespace Kui {

namespace {

constexpr float AUTOMATIC_TINT = 0.45f;      // kendiliğinden kaynakta boyanan alanın koyu önizlemesi

bool isRetouchTool(Kdata::CanvasTool tool) {
    return tool == Kdata::CanvasTool::CLONE_STAMP || tool == Kdata::CanvasTool::HEAL;
}

} // namespace

void RetouchPipeline::cancel() {
    stroke.end();
    base.reset();
    targetKeep.reset();
    target = nullptr;
    strokeTool = Kdata::CanvasTool::NONE;
}

void RetouchPipeline::release() {
    cancel();
    stroke.release();
    healer.release();
    sample.reset();
}

int RetouchPipeline::resolveLayer(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    Kdata::LayerData& layers = state.layers;
    const float aspect = TransformPipeline::aspectOf(layerStack);
    const auto usable = [&](int index) {
        const Kdata::Layer& layer = layers.layers[index];
        return layer.isRetouch && !layer.isLocked && Kdata::LayerTree::isShown(layers, index) &&
               Kdata::LayerTree::transformChain(layers, index, aspect).isIdentity();
    };
    if (layers.hasActiveLayer()) {
        if (usable(layers.activeLayerIndex)) return layers.layers[layers.activeLayerIndex].id;
        // Fotoğraf seçiliyken ikinci vuruş yeni katman açmasın.
        const int above = layers.activeLayerIndex + 1;
        if (above < static_cast<int>(layers.layers.size()) && layers.layers[above].parentId == layers.layers[layers.activeLayerIndex].parentId &&
            usable(above)) {
            LayerAdjustments::selectLayer(state, above);
            return layers.layers[above].id;
        }
    }
    const int id = layerStack.addRetouchLayer(layers);
    if (id < 0) return -1;
    Kdata::LayerTree::placeOutsideTransforms(layers, id);
    LayerAdjustments::selectLayer(state, Kdata::LayerTree::indexOf(layers, id));
    return id;
}

bool RetouchPipeline::prepare(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& adjustments) {
    const int id = resolveLayer(state, layerStack);
    if (id < 0 || !adjustments.sampleAt(state.layers, layerStack, state.tools.retouchCtx.scope, sample)) return false;
    layerStack.bakeLiquify(state.layers.layers[Kdata::LayerTree::indexOf(state.layers, id)]);
    base = layerStack.pixelBuffer(id);
    target = layerStack.beginPixelWrite(id);
    targetKeep = layerStack.pixelBuffer(id);
    return base != nullptr && target != nullptr;
}

bool RetouchPipeline::begin(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& adjustments,
                            const SelectionPipeline& selection) {
    Kdata::RetouchToolContext& context = state.tools.retouchCtx;
    const Kdata::CanvasStroke& input = state.stroke;
    automatic = input.tool == Kdata::CanvasTool::HEAL && context.automaticSource;
    if (input.points.empty() || (!automatic && !context.hasSource)) return false;
    if (!prepare(state, layerStack, adjustments)) return false;

    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    if (!automatic && (!context.aligned || !context.hasOffset)) {
        context.offsetX = context.sourceX - input.points.front().x;
        context.offsetY = context.sourceY - input.points.front().y;
        context.hasOffset = true;
    }
    offsetX = automatic ? 0 : static_cast<int>(std::lround(context.offsetX * width));
    offsetY = automatic ? 0 : static_cast<int>(std::lround(context.offsetY * height));

    const float projectToDocument = state.project.projectWidth > 0 ? static_cast<float>(width) / state.project.projectWidth : 1.0f;
    Kutil::BrushSettings settings;
    settings.radius = context.radius * projectToDocument;
    settings.hardness = context.hardness;
    settings.opacity = context.opacity;
    if (automatic) {
        settings.opacity = AUTOMATIC_TINT;
        std::fill_n(settings.color, 3, 0.0f);
    } else {
        settings.cloneSource = sample.data();
        settings.cloneX = offsetX;
        settings.cloneY = offsetY;
    }
    strokeTool = input.tool;
    stroke.begin(width, height, base->data(), target->data(), selection.maskData(), settings);
    return stroke.isActive();
}

void RetouchPipeline::finish(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack, const SelectionPipeline& selection) {
    if (strokeTool != Kdata::CanvasTool::HEAL) return;
    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    const float opacity = state.tools.retouchCtx.opacity;
    if (automatic) {
        if (!filler.apply(sample.data(), stroke.coverageData(), selection.maskData(), base->data(), target->data(), width, height, opacity, {})) {
            target->copyFromDevice(*base);   // örnek alınacak yer yok: önizleme geri alınır
        }
        return;
    }
    Kutil::HealBlend::Request request;
    request.width = width;
    request.height = height;
    request.source = request.destination = sample.data();
    request.base = base->data();
    request.target = target->data();
    request.coverage = stroke.coverageData();
    request.selection = selection.maskData();
    request.region = stroke.dirtyBounds();
    request.offsetX = offsetX;
    request.offsetY = offsetY;
    request.opacity = opacity;
    healer.apply(request);
}

bool RetouchPipeline::fillSelection(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& adjustments,
                                    const SelectionPipeline& selection) {
    if (!selection.hasSelection() || selection.maskData() == nullptr) return false;
    cancel();
    if (!prepare(state, layerStack, adjustments)) return false;
    const Kdata::ContentFillContext& context = state.tools.fillCtx;
    const float projectToDocument = state.project.projectWidth > 0 ? static_cast<float>(layerStack.getWidth()) / state.project.projectWidth : 1.0f;
    Kutil::ContentFillSettings settings;
    settings.expand = static_cast<int>(std::lround(context.expand * projectToDocument));
    settings.colorAdaptation = context.colorAdaptation;
    settings.seed = static_cast<std::uint32_t>(std::max(context.seed, 0));
    if (!filler.apply(sample.data(), selection.maskData(), nullptr, base->data(), target->data(), layerStack.getWidth(), layerStack.getHeight(),
                      1.0f, settings)) {
        std::cerr << "[Rotus] Doldurma icin cevrede ornek yok.\n";
    }
    cancel();
    return true;
}

bool RetouchPipeline::update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& adjustments,
                             const SelectionPipeline& selection) {
    bool changed = false;
    try {
        if (state.tools.lastFiredAction == Kdata::InstantAction::CONTENT_FILL) {
            state.tools.lastFiredAction = Kdata::InstantAction::NONE;
            changed = fillSelection(state, layerStack, adjustments, selection);
        }
        Kdata::CanvasStroke& input = state.stroke;
        if (input.began && isRetouchTool(input.tool)) {
            cancel();
            if (!begin(state, layerStack, adjustments, selection)) cancel();
        }
        if (strokeTool != Kdata::CanvasTool::NONE) {
            for (const Kutil::RoiPoint& point : input.points) {
                stroke.addPoint({point.x * static_cast<float>(layerStack.getWidth()), point.y * static_cast<float>(layerStack.getHeight())});
                changed = true;
            }
            if (input.ended) {
                finish(state, layerStack, selection);
                changed = true;
                cancel();
            }
        }
        if (isRetouchTool(input.tool) && (input.began || input.ended || !input.points.empty())) input.clearFrame();
    } catch (const std::exception& error) {
        std::cerr << "[Rotus] Islem basarisiz: " << error.what() << "\n";
        if (target != nullptr && base != nullptr) {
            try { target->copyFromDevice(*base); } catch (const std::exception&) {}
        }
        cancel();
        state.stroke.clearFrame();
        changed = true;
    }
    if (changed) layerStack.markContentChanged();
    if (!isRetouchTool(state.tools.activeCanvasTool) && strokeTool == Kdata::CanvasTool::NONE && !sample.empty()) {
        release();                               // araç bırakıldı: belge boyutundaki tamponlar geri verilir
        adjustments.releaseDocumentPipeline();
    }
    return changed;
}

} // namespace Kui
