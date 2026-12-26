#include "Processing/ColorSelectPipeline.h"

#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerStack.h"
#include "Tools/SelectionTool.h"

#include <algorithm>
#include <exception>
#include <iostream>

namespace Kui {

namespace {

constexpr int SAMPLE_RADIUS = 1;     // tıklanan yerin 3×3 ortalaması: gürültü rengi kaydırmasın

} // namespace

void ColorSelectPipeline::reset() {
    pixels.reset();
    width = height = 0;
    seeds.clear();
    before.clear();
    last.reset();
}

void ColorSelectPipeline::apply(Kdata::WorkspaceStateData& state) {
    used = state.tools.colorSelectCtx;
    Kutil::ColorSelectionSettings settings;
    settings.tolerance = used.tolerance / 100.0f;
    settings.contiguous = !used.range && used.contiguous;
    settings.metric = used.range ? Kutil::ColorMetric::PERCEPTUAL : Kutil::ColorMetric::CHANNEL;
    last = Kutil::ColorSelection::select(pixels.data(), width, height, seeds, settings);
    state.selection.shapes = before;
    if (last != nullptr) SelectionTool::commitShape(state, Kutil::makeRasterShape(last, operation));
}

void ColorSelectPipeline::update(Kdata::WorkspaceStateData& state, const LayerStack& layerStack, AdjustmentPipeline& adjustments) {
    Kdata::ColorSelectInput& input = state.colorSelect;
    const bool requested = input.requested;
    input.requested = false;
    if (state.tools.activeCanvasTool != Kdata::CanvasTool::SELECT_WAND) {
        if (!pixels.empty()) reset();
        return;
    }
    // Seçim bu arada başka yolla değiştiyse (geri alma, seçimi kaldırma) oturum biter.
    const bool alive = last != nullptr && !state.selection.shapes.empty() && state.selection.shapes.back().raster == last;

    try {
        if (requested) {
            const bool extend = input.addSample && alive && used.range && state.tools.colorSelectCtx.range;
            if (!extend) {
                if (!adjustments.sampleAt(state.layers, layerStack, state.tools.colorSelectCtx.scope, pixels)) return;
                width = layerStack.getWidth();
                height = layerStack.getHeight();
                seeds.clear();
                before = state.selection.shapes;
                operation = input.operation;
            }
            seeds.push_back(Kutil::ColorSelection::sample(pixels.data(), width, height, static_cast<int>(input.x * width),
                                                          static_cast<int>(input.y * height), SAMPLE_RADIUS));
            apply(state);
        } else if (alive && !(state.tools.colorSelectCtx == used)) {
            if (state.tools.colorSelectCtx.scope != used.scope &&
                !adjustments.sampleAt(state.layers, layerStack, state.tools.colorSelectCtx.scope, pixels)) return;
            apply(state);
        }
    } catch (const std::exception& error) {
        std::cerr << "[Renkle secim] " << error.what() << "\n";
        reset();
    }
}

} // namespace Kui
