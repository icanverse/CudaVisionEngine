#include "Processing/PaintPipeline.h"

#include "Processing/LayerAdjustments.h"
#include "Processing/SelectionPipeline.h"

#include <algorithm>

namespace Kui {

namespace {

constexpr float ERASER_HARDNESS = 0.8f;

} // namespace

void PaintPipeline::cancel() {
    stroke.end();
    strokeBase.reset();
    strokeTarget.reset();
    strokeLayerId = -1;
}

int PaintPipeline::resolveTarget(Kdata::WorkspaceStateData& state, LayerStack& layerStack, Kdata::CanvasTool tool) {
    Kdata::LayerData& layers = state.layers;
    if (layers.hasActiveLayer()) {
        const Kdata::Layer& active = layers.layers[layers.activeLayerIndex];
        if (active.isLocked) return -1;
        if (active.type == Kdata::LayerType::PIXEL && !active.isBackground) return active.id;
    }

    // Silgi boş bir katman açmaz; fırça seçili katmanın üstüne yeni piksel katmanı açar.
    if (tool != Kdata::CanvasTool::BRUSH) return -1;
    const int id = layerStack.addPixelLayer(layers);
    if (id >= 0) LayerAdjustments::selectLayer(state, layers.activeLayerIndex);
    return id;
}

bool PaintPipeline::update(Kdata::WorkspaceStateData& state, LayerStack& layerStack,
                           const SelectionPipeline& selection, int projectWidth) {
    Kdata::CanvasStroke& input = state.stroke;
    const int width = layerStack.getWidth();
    const int height = layerStack.getHeight();
    bool painted = false;

    if (input.began) {
        cancel();
        const int layerId = resolveTarget(state, layerStack, input.tool);
        if (layerId >= 0) {
            strokeBase = layerStack.pixelBuffer(layerId);
            LayerStack::PixelBuffer* target = layerStack.beginPixelWrite(layerId);
            strokeTarget = layerStack.pixelBuffer(layerId);   // geri alma vuruş ortasında olsa da bellek canlı kalır

            if (strokeBase && target != nullptr) {
                const bool erase = input.tool == Kdata::CanvasTool::ERASE;
                const float projectToProxy = projectWidth > 0 ? static_cast<float>(width) / projectWidth : 1.0f;

                Kutil::BrushSettings settings;
                settings.erase = erase;
                if (erase) {
                    settings.radius = state.tools.eraseCtx.radius * projectToProxy;
                    settings.opacity = state.tools.eraseCtx.opacity;
                    settings.hardness = ERASER_HARDNESS;
                } else {
                    const Kdata::BrushToolContext& brush = state.tools.brushCtx;
                    settings.radius = brush.radius * projectToProxy;
                    settings.hardness = brush.hardness;
                    settings.opacity = brush.color[3];
                    std::copy(brush.color, brush.color + 3, settings.color);
                }

                stroke.begin(width, height, strokeBase->data(), target->data(), selection.maskData(), settings);
                strokeLayerId = layerId;
            } else {
                cancel();
            }
        }
    }

    if (stroke.isActive()) {
        for (const Kutil::RoiPoint& point : input.points) {
            stroke.addPoint({point.x * static_cast<float>(width), point.y * static_cast<float>(height)});
            painted = true;
        }
        if (painted) layerStack.markContentChanged();
    }

    if (input.ended) cancel();
    input.clearFrame();
    return painted;
}

} // namespace Kui
