#include "Processing/SelectionPipeline.h"

#include "TextureUtility/CudaDynamicTexture.cuh"

#include <algorithm>
#include <cmath>

namespace Kui {

namespace {

constexpr float ANTS_SPEED = 14.0f;      // kaplama pikseli / saniye
constexpr float DIM_OPACITY = 0.0f;      // seçilmeyen alan koyulaşmaz: seçim yürüyen çizgiyle gösterilir

} // namespace

SelectionPipeline::SelectionPipeline() = default;
SelectionPipeline::~SelectionPipeline() = default;

void SelectionPipeline::initialize(int newProxyWidth, int newProxyHeight, int newSourceWidth) {
    proxyWidth = std::max(newProxyWidth, 0);
    proxyHeight = std::max(newProxyHeight, 0);
    sourceWidth = std::max(newSourceWidth, proxyWidth);
    mask.resize(proxyWidth, proxyHeight);

    // Kaplama proxy'nin en/boy oranıyla en fazla MAX_OVERLAY_SIDE.
    const int longSide = std::max(proxyWidth, proxyHeight);
    const float factor = longSide > MAX_OVERLAY_SIDE ? static_cast<float>(MAX_OVERLAY_SIDE) / longSide : 1.0f;
    overlayWidth = std::max(1, static_cast<int>(std::lround(proxyWidth * factor)));
    overlayHeight = std::max(1, static_cast<int>(std::lround(proxyHeight * factor)));

    overlay.resizeDiscard(static_cast<std::size_t>(overlayWidth) * overlayHeight * 4);
    overlayTexture = std::make_unique<CudaDynamicTexture>(overlayWidth, overlayHeight);
    antsPhase = -1;
    antsTime = 0.0f;
}

void SelectionPipeline::release() {
    mask.release();
    overlay.reset();
    overlayTexture.reset();
    proxyWidth = 0;
    proxyHeight = 0;
    overlayWidth = 0;
    overlayHeight = 0;
    antsPhase = -1;
}

float SelectionPipeline::featherToProxy(float sourceFeather, int proxyWidth, int sourceWidth) {
    if (sourceWidth <= 0) return sourceFeather;
    return sourceFeather * static_cast<float>(proxyWidth) / static_cast<float>(sourceWidth);
}

void SelectionPipeline::update(Kdata::WorkspaceStateData& state, float deltaTime) {
    state.selection.overlayTextureId = 0;
    if (!overlayTexture) return;

    const float feather = featherToProxy(state.tools.selectionCtx.feather, proxyWidth, sourceWidth);
    const bool maskChanged = mask.update(state.selection.shapes, feather, true);
    if (mask.empty()) {
        antsPhase = -1;
        return;
    }

    antsTime += deltaTime;
    const int phase = static_cast<int>(antsTime * ANTS_SPEED) % 1024;
    if (maskChanged || phase != antsPhase) {
        antsPhase = phase;
        mask.renderOverlay(overlay.data(), overlayWidth, overlayHeight, antsPhase, DIM_OPACITY);
        overlayTexture->updateFromDeviceData(overlay.data(), 4);
    }

    state.selection.overlayTextureId = overlayTexture->getTextureID();
}

} // namespace Kui
