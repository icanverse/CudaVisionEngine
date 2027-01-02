#include "Processing/SmartObjects.h"

#include "Persistence/FileDialogs.h"
#include "Platform/Locale.h"
#include "Processing/TransformPipeline.h"
#include "TextureUtility/TextureUtility.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

using Kcore::tr;

namespace Kui {

namespace {

const Kdata::Layer* activeLayer(const Kdata::LayerData& layers) {
    return layers.hasActiveLayer() ? &layers.layers[layers.activeLayerIndex] : nullptr;
}

} // namespace

std::shared_ptr<const Kdata::SmartSource> SmartObjects::make(std::string name, int width, int height, std::vector<unsigned char> rgba) {
    if (width <= 0 || height <= 0 || rgba.size() != static_cast<std::size_t>(width) * height * 4) return nullptr;
    static std::atomic<std::uint64_t> counter{0};
    auto source = std::make_shared<Kdata::SmartSource>();
    source->serial = ++counter;
    std::replace(name.begin(), name.end(), '\n', ' ');
    source->name = std::move(name);
    source->width = width;
    source->height = height;
    source->rgba = std::move(rgba);
    return source;
}

std::shared_ptr<const Kdata::SmartSource> SmartObjects::load(const std::string& pathUtf8, const std::string& name) {
    int width = 0, height = 0, originalWidth = 0, originalHeight = 0;
    unsigned char* pixels = TextureUtility::loadFittedPixels(pathUtf8, MAX_SOURCE_SIDE, 4, width, height, originalWidth, originalHeight);
    if (pixels == nullptr) return nullptr;
    std::vector<unsigned char> rgba(pixels, pixels + static_cast<std::size_t>(width) * height * 4);
    std::free(pixels);
    return make(name, width, height, std::move(rgba));
}

std::uint64_t SmartObjects::contentHash(const Kdata::SmartContent& content, int width, int height) {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mix = [&hash](std::uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
    mix(content.source->serial);
    mix(static_cast<std::uint64_t>(width));
    mix(static_cast<std::uint64_t>(height));
    const Kdata::Transform& p = content.placement;
    for (const float value : {p.posX, p.posY, p.scaleX, p.scaleY, p.rotation, p.pivotX, p.pivotY}) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        mix(bits);
    }
    return hash;
}

std::shared_ptr<LayerStack::PixelBuffer> SmartObjects::draw(const Kdata::SmartContent& content, const LayerStack& layerStack,
                                                            const Kdata::Transform* step) {
    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    LayerStack::PixelBuffer source(content.source->rgba.size());
    source.copyFromHost(content.source->rgba.data(), content.source->rgba.size());
    auto target = std::make_shared<LayerStack::PixelBuffer>(static_cast<std::size_t>(width) * height * 4);
    Kutil::TransformChain chain(TransformPipeline::aspectOf(layerStack));
    chain.add(content.placement);
    if (step != nullptr) chain.add(*step);
    resampler.rgba8(source.data(), content.source->width, content.source->height, target->data(), width, height, chain);
    return target;
}

void SmartObjects::reset() {
    renderedBuffers.clear();
}

void SmartObjects::update(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    const int width = layerStack.getWidth();
    const int height = layerStack.getHeight();
    if (width <= 0 || height <= 0) return;
    for (const Kdata::Layer& layer : state.layers.layers) {
        if (layer.type != Kdata::LayerType::SMART || layer.smart.source == nullptr) continue;
        const std::uint64_t hash = contentHash(layer.smart, width, height);
        if (const auto current = layerStack.pixelBuffer(layer.id)) {
            const auto it = renderedBuffers.find(current.get());
            if (it != renderedBuffers.end() && it->second == hash) continue;   // güncel
        }
        try {
            layerStack.replacePixels(layer.id, draw(layer.smart, layerStack, nullptr));
        } catch (const std::exception& error) {
            std::cerr << "[SmartObjects] " << error.what() << "\n";
            continue;
        }
        if (renderedBuffers.size() >= MAX_REMEMBERED_BUFFERS) renderedBuffers.clear();
        renderedBuffers[layerStack.pixelBuffer(layer.id).get()] = hash;
    }
}

bool SmartObjects::canConvert(const Kdata::LayerData& layers) {
    const Kdata::Layer* layer = activeLayer(layers);
    return layer != nullptr && layer->type == Kdata::LayerType::PIXEL && !layer->isBackground && !layer->isLocked;
}

bool SmartObjects::canReplace(const Kdata::LayerData& layers) {
    const Kdata::Layer* layer = activeLayer(layers);
    return layer != nullptr && layer->type == Kdata::LayerType::SMART && !layer->isLocked;
}

bool SmartObjects::canRasterize(const Kdata::LayerData& layers) {
    const Kdata::Layer* layer = activeLayer(layers);
    return layer != nullptr && !layer->isLocked && (layer->type == Kdata::LayerType::SMART || layer->type == Kdata::LayerType::TEXT ||
                                                    layer->type == Kdata::LayerType::SHAPE);
}

bool SmartObjects::convert(Kdata::Layer& layer, LayerStack& layerStack) {
    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    const unsigned char* pixels = layerStack.getPixels(layer.id);
    float left = 0.0f, top = 0.0f, right = 1.0f, bottom = 1.0f;
    std::vector<unsigned char> document;
    if (pixels == nullptr || !Kutil::LayerResampler::contentBounds(pixels, width, height, left, top, right, bottom) ||
        !layerStack.downloadPixels(layer.id, document)) return false;
    const int x0 = std::clamp(static_cast<int>(std::floor(left * width)), 0, width - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(top * height)), 0, height - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(right * width)), x0 + 1, width);
    const int y1 = std::clamp(static_cast<int>(std::ceil(bottom * height)), y0 + 1, height);
    const std::size_t rowBytes = static_cast<std::size_t>(x1 - x0) * 4;
    std::vector<unsigned char> rgba(rowBytes * (y1 - y0));
    for (int row = 0; row < y1 - y0; ++row) {   // satır 0 alt kenar
        const std::size_t sourceRow = static_cast<std::size_t>(height - y1 + row);
        std::memcpy(rgba.data() + row * rowBytes, document.data() + (sourceRow * width + x0) * 4, rowBytes);
    }
    layer.smart.source = make(layer.name, x1 - x0, y1 - y0, std::move(rgba));
    layer.smart.placement.posX = static_cast<float>(x0) / width;
    layer.smart.placement.posY = static_cast<float>(y0) / height;
    layer.smart.placement.scaleX = static_cast<float>(x1 - x0) / width;
    layer.smart.placement.scaleY = static_cast<float>(y1 - y0) / height;
    layer.smart.placement.rotation = 0.0f;
    layer.type = Kdata::LayerType::SMART;
    layer.isRetouch = false;
    return layer.smart.source != nullptr;
}

void SmartObjects::replaceContent(Kdata::Layer& layer, std::shared_ptr<const Kdata::SmartSource> source, int documentWidth, int documentHeight) {
    if (source == nullptr || documentWidth <= 0 || documentHeight <= 0) return;
    Kdata::Transform& placement = layer.smart.placement;
    const float aspect = static_cast<float>(documentWidth) / static_cast<float>(documentHeight);
    Kutil::TransformChain before(aspect);
    before.add(placement);
    const Kutil::RoiPoint center = before.map({0.5f, 0.5f});
    const float boxWidth = std::fabs(placement.scaleX) * documentWidth, boxHeight = std::fabs(placement.scaleY) * documentHeight;
    const float scale = std::min(boxWidth / source->width, boxHeight / source->height);
    placement.scaleX = std::copysign(source->width * scale / documentWidth, placement.scaleX);
    placement.scaleY = std::copysign(source->height * scale / documentHeight, placement.scaleY);
    Kutil::TransformChain after(aspect);
    after.add(placement);
    const Kutil::RoiPoint moved = after.map({0.5f, 0.5f});
    placement.posX += center.x - moved.x;
    placement.posY += center.y - moved.y;
    layer.smart.source = std::move(source);
}

bool SmartObjects::rasterize(Kdata::Layer& layer, LayerStack& layerStack) {
    if (layer.type == Kdata::LayerType::SMART && layer.liquify == nullptr && !layer.transform.isIdentity()) {
        // Dönüşüm özgün görselden işlenir: küçültülmüş piksellerden yeniden büyütülmez.
        layerStack.replacePixels(layer.id, draw(layer.smart, layerStack, &layer.transform));
        TransformPipeline().bakeMasks(layer, layerStack);
        layer.transform = {};
    } else if (layerStack.getPixels(layer.id) == nullptr) {
        return false;
    }
    layer.type = Kdata::LayerType::PIXEL;
    layer.smart = {};
    layer.text = {};
    layer.shape = {};
    layerStack.markContentChanged();
    return true;
}

std::string SmartObjects::handleAction(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    const Kdata::InstantAction action = state.tools.lastFiredAction;
    if (action != Kdata::InstantAction::LAYER_TO_SMART && action != Kdata::InstantAction::LAYER_REPLACE_CONTENT &&
        action != Kdata::InstantAction::LAYER_RASTERIZE) return {};
    state.tools.lastFiredAction = Kdata::InstantAction::NONE;
    if (!state.layers.hasActiveLayer()) return {};
    Kdata::Layer& layer = state.layers.layers[state.layers.activeLayerIndex];
    try {
        if (action == Kdata::InstantAction::LAYER_TO_SMART) {
            if (canConvert(state.layers) && !convert(layer, layerStack)) return tr("Boş katman akıllı nesne yapılamaz.");
        } else if (action == Kdata::InstantAction::LAYER_RASTERIZE) {
            if (state.textEdit.layerId == layer.id) state.textEdit = Kdata::TextEditData{};
            if (canRasterize(state.layers) && !rasterize(layer, layerStack)) return tr("Katman piksele çevrilemedi.");
        } else if (canReplace(state.layers)) {
            const std::string path = FileDialogs::openFile(state.project.imagePath, tr("Yeni içeriği seç"), tr("Görseller"), FileDialogs::imageExtensions());
            if (path.empty()) return {};
            auto source = load(path, FileDialogs::toUtf8(FileDialogs::fromUtf8(path).stem()));
            if (source == nullptr) return tr("Görsel okunamadı.");
            replaceContent(layer, std::move(source), layerStack.getWidth(), layerStack.getHeight());
        }
    } catch (const std::exception& error) {
        std::cerr << "[SmartObjects] " << error.what() << "\n";
        return tr("Ekran kartı belleği yetmedi.");
    }
    return {};
}

} // namespace Kui
