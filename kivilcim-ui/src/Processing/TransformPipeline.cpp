#include "Processing/TransformPipeline.h"

#include "Data/LayerTree.h"

#include <algorithm>
#include <exception>
#include <iostream>

namespace Kui {

float TransformPipeline::aspectOf(const LayerStack& layerStack) {
    return layerStack.getHeight() > 0 ? static_cast<float>(layerStack.getWidth()) / static_cast<float>(layerStack.getHeight()) : 1.0f;
}

void TransformPipeline::release() {
    resampler.release();
    measuredLayer = -1;
    measuredRevision = ~0ULL;
    measuredMembers = 0;
}

const unsigned char* TransformPipeline::maskForLayer(const unsigned char* canvasMask, const Kdata::LayerData& layers, int index,
                                                     const LayerStack& layerStack, LayerStack::PixelBuffer& scratch) {
    if (canvasMask == nullptr || index < 0) return canvasMask;
    const Kutil::TransformChain chain = Kdata::LayerTree::transformChain(layers, index, aspectOf(layerStack));
    if (chain.isIdentity()) return canvasMask;
    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    const std::size_t count = static_cast<std::size_t>(width) * height;
    if (scratch.size() != count) scratch.resizeDiscard(count);
    resampler.canvasMaskToLayer(canvasMask, width, height, scratch.data(), width, height, chain);
    return scratch.data();
}

void TransformPipeline::measure(Kdata::WorkspaceStateData& state, const LayerStack& layerStack, int index) {
    const Kdata::LayerData& layers = state.layers;
    const Kdata::Layer& layer = layers.layers[index];
    const float aspect = aspectOf(layerStack);
    Kdata::TransformEditData& edit = state.transformEdit;
    edit.hasBounds = false;
    float left = 1.0e30f, top = 1.0e30f, right = -1.0e30f, bottom = -1.0e30f;

    const int begin = layer.type == Kdata::LayerType::GROUP ? Kdata::LayerTree::subtreeBegin(layers, index) : index;
    const int end = layer.type == Kdata::LayerType::GROUP ? index : index + 1;
    for (int i = begin; i < end; ++i) {
        const Kdata::Layer& member = layers.layers[i];
        if (member.type != Kdata::LayerType::PIXEL && member.type != Kdata::LayerType::TEXT && member.type != Kdata::LayerType::SHAPE &&
            member.type != Kdata::LayerType::SMART) continue;
        const unsigned char* pixels = layerStack.getPixels(member.id);
        float l = 0.0f, t = 0.0f, r = 1.0f, b = 1.0f;
        Kutil::TransformChain chain(aspect);
        if (member.type == Kdata::LayerType::SMART) chain.add(member.smart.placement);   // kutu: görselin bütünü (tuvalden taşabilir)
        else if (pixels == nullptr || !Kutil::LayerResampler::contentBounds(pixels, layerStack.getWidth(), layerStack.getHeight(), l, t, r, b)) continue;
        // Grupta üyenin kutusu, grubun kendi uzayına (üyeden gruba kadarki dönüşümlerle) taşınır.
        for (int step = i; i != index && step >= 0 && step != index; step = Kdata::LayerTree::indexOf(layers, layers.layers[step].parentId)) {
            chain.add(layers.layers[step].transform);
        }
        constexpr int SAMPLES = 8;   // bükülmüş üyenin kenarı da izlenir
        for (int s = 0; s <= SAMPLES; ++s) {
            const float f = static_cast<float>(s) / SAMPLES;
            const Kutil::RoiPoint border[4] = {{l + (r - l) * f, t}, {l + (r - l) * f, b}, {l, t + (b - t) * f}, {r, t + (b - t) * f}};
            for (const Kutil::RoiPoint& point : border) {
                const Kutil::RoiPoint mapped = chain.map(point);
                left = std::min(left, mapped.x);
                top = std::min(top, mapped.y);
                right = std::max(right, mapped.x);
                bottom = std::max(bottom, mapped.y);
            }
        }
    }
    if (right <= left || bottom <= top) return;
    edit.hasBounds = true;
    edit.left = left;
    edit.top = top;
    edit.right = right;
    edit.bottom = bottom;
}

bool TransformPipeline::rasterize(Kdata::Layer& layer, LayerStack& layerStack) {
    if (layer.type != Kdata::LayerType::PIXEL || layer.isBackground || layer.isLocked || layer.transform.isIdentity()) return false;
    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    Kutil::TransformChain chain(aspectOf(layerStack));
    chain.add(layer.transform);

    layerStack.bakeLiquify(layer);
    const auto source = layerStack.pixelBuffer(layer.id);
    LayerStack::PixelBuffer* target = source ? layerStack.beginPixelWrite(layer.id) : nullptr;
    if (target == nullptr) return false;
    resampler.rgba8(source->data(), width, height, target->data(), width, height, chain);

    bakeMasks(layer, layerStack);
    layer.transform = {};
    layerStack.markContentChanged();
    return true;
}

void TransformPipeline::bakeMasks(Kdata::Layer& layer, LayerStack& layerStack) {
    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    Kutil::TransformChain chain(aspectOf(layerStack));
    chain.add(layer.transform);
    const auto bakeMask = [&](const Kdata::PixelMask& mask) {
        const auto maskSource = mask.exists() ? layerStack.maskBuffer(mask.id) : nullptr;
        LayerStack::PixelBuffer* maskTarget = maskSource ? layerStack.beginMaskWrite(mask.id) : nullptr;
        if (maskTarget != nullptr) resampler.mask8(maskSource->data(), width, height, maskTarget->data(), width, height, chain);
    };
    bakeMask(layer.pixelMask);
    for (Kdata::LayerAdjustment& adjustment : layer.adjustments) {
        bakeMask(adjustment.pixelMask);
        for (Kutil::SelectionShape& shape : adjustment.maskShapes) {
            for (Kutil::RoiPoint& point : shape.points) point = chain.map(point);
        }
    }
}

void TransformPipeline::update(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    Kdata::TransformEditData& edit = state.transformEdit;
    Kdata::LayerData& layers = state.layers;
    const bool usable = layers.hasActiveLayer() && Kdata::LayerTree::canTransform(layers.layers[layers.activeLayerIndex]);
    try {
        if (edit.rasterizeRequested) {
            edit.rasterizeRequested = false;
            if (usable) rasterize(layers.layers[layers.activeLayerIndex], layerStack);
        }
        if (!usable) {
            edit.layerId = -1;
            edit.hasBounds = false;
            measuredLayer = -1;
            return;
        }
        const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
        // Grupta üyelerin dönüşümü değişince kutu da değişir.
        std::uint64_t members = 0;
        if (layer.type == Kdata::LayerType::GROUP) {
            for (int i = Kdata::LayerTree::subtreeBegin(layers, layers.activeLayerIndex); i < layers.activeLayerIndex; ++i) {
                Kutil::TransformChain own(1.0f);
                own.add(layers.layers[i].transform);
                members = (members ^ own.signature() ^ static_cast<std::uint64_t>(layers.layers[i].id)) * 1099511628211ull + 1;
            }
        }
        if (layer.id != measuredLayer || layerStack.getContentRevision() != measuredRevision || members != measuredMembers) {
            measuredLayer = layer.id;
            measuredRevision = layerStack.getContentRevision();
            measuredMembers = members;
            measure(state, layerStack, layers.activeLayerIndex);
        }
        edit.layerId = layer.id;
    } catch (const std::exception& error) {
        std::cerr << "[TransformPipeline] " << error.what() << "\n";
        edit.hasBounds = false;
    }
}

} // namespace Kui
