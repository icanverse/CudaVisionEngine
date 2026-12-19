#include "Processing/LayerStack.h"

#include <cuda_runtime.h>

#include "OperationWrapper.cuh"
#include "Processing/AdjustmentPipeline.h"
#include "stb_image_resize.h"

#include <algorithm>
#include <exception>
#include <iostream>
#include <utility>

namespace Kui {

namespace {

constexpr const char* PIXEL_LAYER_NAME = "Katman";
constexpr const char* TEXT_LAYER_NAME = "Metin";
constexpr const char* LIGHT_LAYER_NAME = "Işık";
constexpr const char* MATERIAL_LAYER_NAME = "Materyal";
constexpr const char* DEPTH_LAYER_NAME = "Fiziksel Katman";

bool isActiveLocked(const Kdata::LayerData& layers) {
    return layers.hasActiveLayer() && layers.layers[layers.activeLayerIndex].isLocked;
}

} // namespace

LayerStack::LayerStack() = default;
LayerStack::~LayerStack() = default;

void LayerStack::initialize(Kdata::LayerData& layers, int newWidth, int newHeight, unsigned int backgroundThumbnail) {
    release();
    width = newWidth;
    height = newHeight;

    Kdata::Layer background;
    background.id = 0;
    background.name = "Arka plan";
    background.isBackground = true;
    background.thumbnailTextureID = backgroundThumbnail;

    layers.layers.clear();
    layers.layers.push_back(background);
    layers.activeLayerIndex = 0;
    layers.nextLayerId = 1;
    ++contentRevision;
    ++structureRevision;
}

void LayerStack::release() {
    pixelBuffers.clear();
    depthDocuments.clear();
    width = 0;
    height = 0;
    ++contentRevision;
    ++structureRevision;
}

bool LayerStack::handleAction(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline) {
    Kdata::LayerData& layers = state.layers;

    switch (state.tools.lastFiredAction) {
        case Kdata::InstantAction::LAYER_ADD:
            addPixelLayer(layers);
            break;
        case Kdata::InstantAction::LAYER_ADD_TEXT: {
            // Metin aracının tıkladığı yerde, Metin Bar'ın ayarlarıyla; hemen düzenlemeye açılır.
            const Kdata::TextToolContext& context = state.tools.textCtx;
            Kdata::TextContent content;
            content.x = state.textEdit.pendingX;
            content.y = state.textEdit.pendingY;
            content.boxWidth = state.textEdit.pendingBoxWidth;
            state.textEdit.pendingBoxWidth = 0.0f;
            content.style = context.style;
            const int id = addTextLayer(layers, content);
            if (id >= 0) {
                state.textEdit.layerId = id;
                state.textEdit.focusRequested = true;
                state.layers.activeAdjustmentId = -1;
                state.tools.activeAdjustment = Kdata::AdjustmentTool::NONE;
            }
            break;
        }
        case Kdata::InstantAction::LAYER_DUPLICATE:
            duplicateActiveLayer(layers, pipeline);
            break;
        case Kdata::InstantAction::LAYER_DELETE:
            deleteActiveLayer(layers);
            break;
        case Kdata::InstantAction::LAYER_UP:
            moveActiveLayer(layers, +1);
            break;
        case Kdata::InstantAction::LAYER_DOWN:
            moveActiveLayer(layers, -1);
            break;
        default:
            // Görünürlük ve kilit katman verisinde doğrudan değişir; diğer eylemler başkalarına ait.
            return false;
    }

    // Yapısal işlemden sonra katmanın kendisi seçili olur (ayar seçimi bırakılır).
    layers.activeAdjustmentId = -1;
    state.tools.activeAdjustment = Kdata::AdjustmentTool::NONE;
    state.tools.lastFiredAction = Kdata::InstantAction::NONE;
    return true;
}

int LayerStack::insertLayer(Kdata::LayerData& layers, Kdata::Layer layer) {
    layer.id = layers.nextLayerId++;

    // Aktif katmanın hemen üstüne eklenir ve aktif olur.
    const int insertIndex = layers.hasActiveLayer() ? layers.activeLayerIndex + 1
                                                    : static_cast<int>(layers.layers.size());
    layers.layers.insert(layers.layers.begin() + insertIndex, layer);
    layers.activeLayerIndex = insertIndex;
    ++contentRevision;
    ++structureRevision;
    return layer.id;
}

int LayerStack::addPixelLayer(Kdata::LayerData& layers) {
    if (width <= 0 || height <= 0) return -1;

    try {
        auto pixels = std::make_shared<PixelBuffer>(static_cast<std::size_t>(width) * height * 4);
        pixels->zero();   // tamamen saydam

        Kdata::Layer layer;
        layer.type = Kdata::LayerType::PIXEL;
        layer.name = makeUniqueName(layers, PIXEL_LAYER_NAME);

        const int id = insertLayer(layers, layer);
        pixelBuffers[id] = std::move(pixels);
        return id;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Katman eklenemedi: " << error.what() << "\n";
        return -1;
    }
}

int LayerStack::addTextLayer(Kdata::LayerData& layers, const Kdata::TextContent& content) {
    if (width <= 0 || height <= 0) return -1;

    try {
        auto pixels = std::make_shared<PixelBuffer>(static_cast<std::size_t>(width) * height * 4);
        pixels->zero();

        Kdata::Layer layer;
        layer.type = Kdata::LayerType::TEXT;
        layer.name = makeUniqueName(layers, TEXT_LAYER_NAME);
        layer.text = content;

        const int id = insertLayer(layers, layer);
        pixelBuffers[id] = std::move(pixels);
        return id;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Metin katmani eklenemedi: " << error.what() << "\n";
        return -1;
    }
}

int LayerStack::addLightLayer(Kdata::LayerData& layers, int depthLayerId, const Klight::LightingSettings& settings) {
    Kdata::Layer layer;
    layer.type = Kdata::LayerType::LIGHT;
    layer.name = makeUniqueName(layers, LIGHT_LAYER_NAME);
    layer.lighting = settings;
    layer.lightDepthLayerId = depthLayerId;
    return insertLayer(layers, layer);
}

int LayerStack::addMaterialLayer(Kdata::LayerData& layers, const Kdata::MaterialLayerSettings& settings, const std::string& name) {
    Kdata::Layer layer;
    layer.type = Kdata::LayerType::MATERIAL;
    layer.name = makeUniqueName(layers, name.empty() ? MATERIAL_LAYER_NAME : name);
    layer.material = settings;
    return insertLayer(layers, layer);
}

int LayerStack::addDepthLayer(Kdata::LayerData& layers, std::unique_ptr<Kdepth::DepthLayerDocument> document) {
    if (!document) return -1;

    Kdata::Layer layer;
    layer.type = Kdata::LayerType::DEPTH;
    layer.name = makeUniqueName(layers, DEPTH_LAYER_NAME);

    const int id = insertLayer(layers, layer);
    depthDocuments[id] = std::shared_ptr<Kdepth::DepthLayerDocument>(std::move(document));
    return id;
}

bool LayerStack::attachPixelLayer(int layerId, const unsigned char* hostRgba, int sourceWidth, int sourceHeight) {
    if (hostRgba == nullptr || width <= 0 || height <= 0 || sourceWidth <= 0 || sourceHeight <= 0) return false;

    try {
        const std::size_t byteCount = static_cast<std::size_t>(width) * height * 4;
        auto pixels = std::make_shared<PixelBuffer>(byteCount);

        if (sourceWidth == width && sourceHeight == height) {
            pixels->copyFromHost(hostRgba, byteCount);
        } else {
            // Proxy boyutu değiştiyse (ör. görsel güncellendi) katman yeni boyuta ölçeklenir.
            std::vector<unsigned char> resized(byteCount);
            stbir_resize_uint8(hostRgba, sourceWidth, sourceHeight, 0, resized.data(), width, height, 0, 4);
            pixels->copyFromHost(resized.data(), byteCount);
        }

        pixelBuffers[layerId] = std::move(pixels);
        ++contentRevision;
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Katman icerigi yuklenemedi: " << error.what() << "\n";
        return false;
    }
}

void LayerStack::attachDepthLayer(int layerId, std::unique_ptr<Kdepth::DepthLayerDocument> document) {
    if (!document) return;
    depthDocuments[layerId] = std::shared_ptr<Kdepth::DepthLayerDocument>(std::move(document));
    ++contentRevision;
}

bool LayerStack::canDelete(const Kdata::LayerData& layers) {
    return layers.hasActiveLayer() && !layers.layers[layers.activeLayerIndex].isBackground && !isActiveLocked(layers);
}

bool LayerStack::canDuplicate(const Kdata::LayerData& layers) {
    // Fiziksel katman kopyası henüz desteklenmiyor (derinlik belgesinin derin kopyası gerekir).
    if (!layers.hasActiveLayer()) return false;
    const Kdata::LayerType type = layers.layers[layers.activeLayerIndex].type;
    return type != Kdata::LayerType::DEPTH && type != Kdata::LayerType::LIGHT && type != Kdata::LayerType::MATERIAL;
}

bool LayerStack::canMove(const Kdata::LayerData& layers, int direction) {
    if (!layers.hasActiveLayer() || isActiveLocked(layers)) return false;
    const int index = layers.activeLayerIndex;
    if (layers.layers[index].isBackground) return false;

    const int target = index + direction;
    // Arka planın altına inilemez.
    return target >= 1 && target < static_cast<int>(layers.layers.size());
}

bool LayerStack::deleteActiveLayer(Kdata::LayerData& layers) {
    if (!canDelete(layers)) return false;

    const int index = layers.activeLayerIndex;
    const int id = layers.layers[index].id;

    // İçerik paylaşımlıdır: geçmiş adımları tutuyorsa bellekte kalır, geri alınabilir.
    pixelBuffers.erase(id);
    depthDocuments.erase(id);
    layers.layers.erase(layers.layers.begin() + index);
    layers.activeLayerIndex = std::max(0, index - 1);   // silinenin altındaki seçilir
    ++contentRevision;
    ++structureRevision;
    return true;
}

int LayerStack::duplicateActiveLayer(Kdata::LayerData& layers, const AdjustmentPipeline& pipeline) {
    if (!canDuplicate(layers) || width <= 0 || height <= 0) return -1;

    const Kdata::Layer source = layers.layers[layers.activeLayerIndex];

    try {
        auto pixels = std::make_shared<PixelBuffer>(static_cast<std::size_t>(width) * height * 4);

        if (source.isBackground) {
            // Arka planın ayarlanmış hali opak bir piksel katmanına dönüştürülür.
            const float* adjusted = pipeline.getAdjustedRgb();
            if (adjusted == nullptr) return -1;
            OperationWrapper::convertRgbToRgba8(adjusted, pixels->data(), width, height, 3);
        } else {
            const auto it = pixelBuffers.find(source.id);
            if (it == pixelBuffers.end() || !it->second) return -1;
            pixels->copyFromDevice(it->second->data(), it->second->size());
        }

        Kdata::Layer copy = source;
        copy.isBackground = false;
        copy.isLocked = false;
        copy.type = source.type == Kdata::LayerType::TEXT ? Kdata::LayerType::TEXT : Kdata::LayerType::PIXEL;
        copy.thumbnailTextureID = 0;
        copy.name = makeUniqueName(layers, source.name + " kopya");

        if (source.isBackground) {
            // Kopya arka planın ayarlanmış halidir; ayarlar ikinci kez uygulanmasın.
            copy.adjustments.clear();
        } else {
            for (Kdata::LayerAdjustment& adjustment : copy.adjustments) adjustment.id = layers.nextAdjustmentId++;
        }

        const int id = insertLayer(layers, copy);
        pixelBuffers[id] = std::move(pixels);
        return id;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Katman cogaltilamadi: " << error.what() << "\n";
        return -1;
    }
}

bool LayerStack::moveActiveLayer(Kdata::LayerData& layers, int direction) {
    if (!canMove(layers, direction)) return false;

    const int index = layers.activeLayerIndex;
    std::swap(layers.layers[index], layers.layers[index + direction]);
    layers.activeLayerIndex = index + direction;
    ++contentRevision;
    ++structureRevision;
    return true;
}

const unsigned char* LayerStack::getPixels(int layerId) const {
    const auto it = pixelBuffers.find(layerId);
    return (it != pixelBuffers.end() && it->second) ? it->second->data() : nullptr;
}

bool LayerStack::downloadPixels(int layerId, std::vector<unsigned char>& outRgba) const {
    const auto it = pixelBuffers.find(layerId);
    if (it == pixelBuffers.end() || !it->second) return false;

    outRgba.resize(it->second->size());
    it->second->copyToHost(outRgba.data(), outRgba.size());
    return true;
}

Kdepth::DepthLayerDocument* LayerStack::getDepthDocument(int layerId) {
    const auto it = depthDocuments.find(layerId);
    return it != depthDocuments.end() ? it->second.get() : nullptr;
}

const Kdepth::DepthLayerDocument* LayerStack::getDepthDocument(int layerId) const {
    const auto it = depthDocuments.find(layerId);
    return it != depthDocuments.end() ? it->second.get() : nullptr;
}

LayerStack::ContentSnapshot LayerStack::captureContent() const {
    ContentSnapshot snapshot;
    snapshot.pixels = pixelBuffers;
    for (const auto& [id, document] : depthDocuments) {
        if (document) snapshot.depth[id] = {document, document->captureState()};
    }
    return snapshot;
}

void LayerStack::restoreContent(const ContentSnapshot& snapshot) {
    pixelBuffers = snapshot.pixels;

    depthDocuments.clear();
    for (const auto& [id, entry] : snapshot.depth) {
        if (!entry.document) continue;
        // Belge o adımdan bu yana değiştiyse o adımdaki durumuna döndürülür.
        if (entry.document->getRevision() != entry.state.revision) {
            entry.document->restoreState(entry.state);
        }
        depthDocuments[id] = entry.document;
    }

    ++contentRevision;
    ++structureRevision;
}

std::shared_ptr<const LayerStack::PixelBuffer> LayerStack::pixelBuffer(int layerId) const {
    const auto it = pixelBuffers.find(layerId);
    return it != pixelBuffers.end() ? it->second : nullptr;
}

LayerStack::PixelBuffer* LayerStack::beginPixelWrite(int layerId) {
    const auto it = pixelBuffers.find(layerId);
    if (it == pixelBuffers.end() || !it->second) return nullptr;

    try {
        auto copy = std::make_shared<PixelBuffer>(it->second->size());
        copy->copyFromDevice(*it->second);
        it->second = copy;
        ++contentRevision;
        return copy.get();
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Katman yazmaya acilamadi: " << error.what() << "\n";
        return nullptr;
    }
}

bool LayerStack::replacePixels(int layerId, const unsigned char* hostRgba) {
    if (hostRgba == nullptr || width <= 0 || height <= 0) return false;
    try {
        const std::size_t count = static_cast<std::size_t>(width) * height * 4;
        auto pixels = std::make_shared<PixelBuffer>(count);
        pixels->copyFromHost(hostRgba, count);
        pixelBuffers[layerId] = std::move(pixels);
        ++contentRevision;
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Katman icerigi yuklenemedi: " << error.what() << "\n";
        return false;
    }
}

std::uint64_t LayerStack::contentSignature() const {
    // Yapı revizyonu + her derinlik belgesinin revizyonu + piksel tamponlarının kimliği
    // (fırça yazmadan önce kopyaladığı için tampon değişince imza da değişir).
    std::uint64_t signature = structureRevision * 0x9E3779B97F4A7C15ull;
    for (const auto& [id, pixels] : pixelBuffers) {
        std::uint64_t value = reinterpret_cast<std::uintptr_t>(pixels.get()) ^ (static_cast<std::uint64_t>(id) << 40);
        value ^= value >> 29;
        value *= 0xBF58476D1CE4E5B9ull;
        signature ^= value;
    }
    for (const auto& [id, document] : depthDocuments) {
        if (!document) continue;
        std::uint64_t value = document->getRevision() ^ (static_cast<std::uint64_t>(id) << 48);
        value ^= value >> 33;
        value *= 0xFF51AFD7ED558CCDull;
        signature ^= value;
    }
    return signature;
}

std::string LayerStack::makeUniqueName(const Kdata::LayerData& layers, const std::string& baseName) {
    auto taken = [&](const std::string& name) {
        return std::any_of(layers.layers.begin(), layers.layers.end(),
                           [&](const Kdata::Layer& layer) { return layer.name == name; });
    };

    if (!taken(baseName)) return baseName;
    for (int number = 2;; ++number) {
        const std::string candidate = baseName + " " + std::to_string(number);
        if (!taken(candidate)) return candidate;
    }
}

} // namespace Kui
