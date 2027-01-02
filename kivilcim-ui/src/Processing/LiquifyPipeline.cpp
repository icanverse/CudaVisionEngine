#include "Processing/LiquifyPipeline.h"

#include "Data/LayerTree.h"
#include "Processing/SelectionPipeline.h"
#include "Processing/TransformPipeline.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace Kui {

namespace {

constexpr float AMOUNT_PER_SECOND = 1.6f;   // basılı tutulan şişir / büz / döndür
constexpr float MAX_SECONDS = 0.05f;        // takılan karede sıçramasın

} // namespace

bool LiquifyPipeline::canLiquify(const Kdata::LayerData& layers) {
    if (!layers.hasActiveLayer()) return false;
    const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    if (layer.isLocked && !layer.isBackground) return false;
    return layer.isBackground || layer.type == Kdata::LayerType::PIXEL || layer.type == Kdata::LayerType::TEXT ||
           layer.type == Kdata::LayerType::SMART ||
           (layer.type == Kdata::LayerType::SHAPE && layer.shape.type != Kdata::ShapeType::GRADIENT);
}

void LiquifyPipeline::reset(Kdata::LayerData& layers) {
    if (canLiquify(layers)) layers.layers[layers.activeLayerIndex].liquify.reset();
}

bool LiquifyPipeline::update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const SelectionPipeline& selection, int projectWidth) {
    Kdata::CanvasStroke& input = state.stroke;
    if (input.tool != Kdata::CanvasTool::LIQUIFY) {
        cancel();
        return false;
    }
    Kdata::LayerData& layers = state.layers;
    const int width = layerStack.getWidth(), height = layerStack.getHeight();

    if (input.began) {
        cancel();
        if (canLiquify(layers) && !input.points.empty() && width > 0 && height > 0) {
            const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
            layerId = layer.id;
            field = layer.liquify != nullptr ? *layer.liquify : Kutil::WarpField(width, height);
            last = input.points.front();
            limit.clear();
            if (selection.maskData() != nullptr) {
                limit.resize(static_cast<std::size_t>(width) * height);
                if (cudaMemcpy(limit.data(), selection.maskData(), limit.size(), cudaMemcpyDeviceToHost) != cudaSuccess) limit.clear();
            }
        }
    }

    const int index = layerId >= 0 ? Kdata::LayerTree::indexOf(layers, layerId) : -1;
    if (index >= 0 && !input.points.empty()) {
        const Kdata::LiquifyToolContext& context = state.tools.liquifyCtx;
        const Kutil::TransformChain chain = Kdata::LayerTree::transformChain(layers, index, TransformPipeline::aspectOf(layerStack));
        const float longSide = static_cast<float>(std::max(width, height));
        const float projectToLayer = projectWidth > 0 ? static_cast<float>(width) / projectWidth : 1.0f;

        Kutil::WarpBrush brush;
        brush.mode = context.mode;
        brush.radius = context.radius * projectToLayer / longSide / std::max(chain.magnification(), 1e-3f);
        const float held = AMOUNT_PER_SECOND * std::min(input.seconds, MAX_SECONDS) / static_cast<float>(input.points.size());
        switch (context.mode) {
            case Kutil::WarpBrushMode::PUSH:    brush.strength = context.strength; break;
            case Kutil::WarpBrushMode::RESTORE: brush.strength = context.strength * held * 3.0f; break;
            case Kutil::WarpBrushMode::TWIRL:   brush.strength = context.strength * held * (input.reversed ? -1.5f : 1.5f); break;
            default:                            brush.strength = context.strength * held; break;
        }
        // Alt: şişir ve büz yer değiştirir.
        if (input.reversed && context.mode == Kutil::WarpBrushMode::BLOAT) brush.mode = Kutil::WarpBrushMode::PINCH;
        if (input.reversed && context.mode == Kutil::WarpBrushMode::PINCH) brush.mode = Kutil::WarpBrushMode::BLOAT;

        std::function<float(const Kutil::RoiPoint&)> limitAt;
        if (!limit.empty()) {
            limitAt = [&](const Kutil::RoiPoint& layerPoint) {
                const Kutil::RoiPoint point = chain.isIdentity() ? layerPoint : chain.map(layerPoint);
                const int x = static_cast<int>(point.x * width), y = height - 1 - static_cast<int>(point.y * height);
                return x < 0 || y < 0 || x >= width || y >= height ? 0.0f : limit[static_cast<std::size_t>(y) * width + x] / 255.0f;
            };
        }
        for (const Kutil::RoiPoint& point : input.points) {
            const Kutil::RoiPoint from = chain.unmap(last), to = chain.unmap(point);
            field.apply(brush, to, {to.x - from.x, to.y - from.y}, limitAt);
            last = point;
        }
        layers.layers[index].liquify = std::make_shared<const Kutil::WarpField>(field);
    }

    if (input.ended) {
        // Tamamı geri alınmış alan iz bırakmaz.
        if (index >= 0 && field.isIdentity()) layers.layers[index].liquify.reset();
        cancel();
    }
    input.clearFrame();
    return true;
}

} // namespace Kui
