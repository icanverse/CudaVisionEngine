#include "Processing/LayerStack.h"

#include "Transform/WarpSampler.h"
#include "Platform/Locale.h"

#include <cuda_runtime.h>

#include "OperationWrapper.cuh"
#include "Processing/AdjustmentPipeline.h"
#include "stb_image_resize.h"

#include <algorithm>
#include <exception>
#include <iostream>
#include <unordered_map>
#include <utility>

using Kcore::tr;

namespace Kui {

namespace {

constexpr const char* PIXEL_LAYER_NAME = "Katman";
constexpr const char* RETOUCH_LAYER_NAME = "Rötuş";
constexpr const char* TEXT_LAYER_NAME = "Metin";
constexpr const char* LIGHT_LAYER_NAME = "Işık";
constexpr const char* MATERIAL_LAYER_NAME = "Materyal";
constexpr const char* DEPTH_LAYER_NAME = "Fiziksel Katman";
constexpr const char* GROUP_LAYER_NAME = "Grup";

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
    background.name = tr("Arka plan");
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
    maskBuffers.clear();
    maskRevisions.clear();
    width = 0;
    height = 0;
    ++contentRevision;
    ++structureRevision;
}

bool LayerStack::handleAction(Kdata::WorkspaceStateData& state, AdjustmentPipeline& pipeline) {
    Kdata::LayerData& layers = state.layers;

    switch (state.tools.lastFiredAction) {
        case Kdata::InstantAction::LAYER_ADD_ADJUSTMENT:
            addAdjustmentLayer(state.layers);
            break;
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
            content.text = std::move(state.textEdit.pendingText);
            state.textEdit.pendingBoxWidth = 0.0f;
            state.textEdit.pendingText.clear();
            content.style = context.style;
            const int id = addTextLayer(layers, content);
            if (id >= 0) {
                // Dönüştürülmüş grubun içinde tıklanan yer grubun uzayına çevrilir.
                const int index = Kdata::LayerTree::indexOf(layers, id);
                const Kutil::TransformChain chain = Kdata::LayerTree::transformChain(layers, index, static_cast<float>(width) / height);
                const Kutil::RoiPoint anchor = chain.unmap({content.x, content.y});
                layers.layers[index].text.x = anchor.x;
                layers.layers[index].text.y = anchor.y;
                state.textEdit.layerId = id;
                state.textEdit.created = true;
                state.layers.activeAdjustmentId = -1;
                state.tools.activeAdjustment.clear();
            }
            break;
        }
        case Kdata::InstantAction::LAYER_ADD_SHAPE: {
            Kdata::ShapeContent content = std::move(state.shapeEdit.pending);
            state.shapeEdit.pending = {};
            const int id = addShapeLayer(layers, content);
            if (id >= 0) {
                const int index = Kdata::LayerTree::indexOf(layers, id);
                const Kutil::TransformChain chain = Kdata::LayerTree::transformChain(layers, index, static_cast<float>(width) / height);
                for (Kutil::RoiPoint& point : layers.layers[index].shape.points) point = chain.unmap(point);
                // Seçim varken çizilen degrade yalnızca seçimde görünür (sonradan değiştirilebilen maskeyle).
                if (content.type == Kdata::ShapeType::GRADIENT && state.selection.hasSelection()) layers.maskRequest = Kdata::MaskRequest::ADD;
                state.layers.activeAdjustmentId = -1;
                state.tools.activeAdjustment.clear();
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
        case Kdata::InstantAction::LAYER_GROUP:
            groupActiveLayer(layers);
            break;
        case Kdata::InstantAction::LAYER_UNGROUP:
            ungroupActiveLayer(layers);
            break;
        default:
            // Görünürlük ve kilit katman verisinde doğrudan değişir; diğer eylemler başkalarına ait.
            return false;
    }

    // Yapısal işlemden sonra katmanın kendisi seçili olur (ayar seçimi bırakılır).
    layers.activeAdjustmentId = -1;
    state.tools.activeAdjustment.clear();
    state.tools.lastFiredAction = Kdata::InstantAction::NONE;
    return true;
}

int LayerStack::insertLayer(Kdata::LayerData& layers, Kdata::Layer layer) {
    layer.id = layers.nextLayerId++;

    // Aktif katmanın hemen üstüne eklenir ve aktif olur; açık bir grup seçiliyse grubun içine, en üste.
    int insertIndex = static_cast<int>(layers.layers.size());
    layer.parentId = -1;
    if (layers.hasActiveLayer()) {
        const Kdata::Layer& active = layers.layers[layers.activeLayerIndex];
        const bool enter = active.type == Kdata::LayerType::GROUP && active.isExpanded && !active.isLocked;
        insertIndex = layers.activeLayerIndex + (enter ? 0 : 1);
        layer.parentId = enter ? active.id : active.parentId;
        // Kırpılmış katmanların arasına giren katman da kırpılır; üsttekilerin tabanı değişmez.
        if (!enter && insertIndex < static_cast<int>(layers.layers.size())) {
            const int above = Kdata::LayerTree::ancestorUnder(layers, insertIndex, layer.parentId);
            if (above >= 0 && layers.layers[above].isClipped) layer.isClipped = true;
        }
    }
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
        layer.name = makeUniqueName(layers, tr(PIXEL_LAYER_NAME));

        const int id = insertLayer(layers, layer);
        pixelBuffers[id] = std::move(pixels);
        return id;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Katman eklenemedi: " << error.what() << "\n";
        return -1;
    }
}

int LayerStack::addRetouchLayer(Kdata::LayerData& layers) {
    const int id = addPixelLayer(layers);
    if (id < 0) return -1;
    Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    layer.name.clear();
    layer.name = makeUniqueName(layers, tr(RETOUCH_LAYER_NAME));
    layer.isRetouch = true;
    return id;
}

int LayerStack::addTextLayer(Kdata::LayerData& layers, const Kdata::TextContent& content) {
    if (width <= 0 || height <= 0) return -1;

    try {
        auto pixels = std::make_shared<PixelBuffer>(static_cast<std::size_t>(width) * height * 4);
        pixels->zero();

        Kdata::Layer layer;
        layer.type = Kdata::LayerType::TEXT;
        layer.name = makeUniqueName(layers, tr(TEXT_LAYER_NAME));
        layer.text = content;

        const int id = insertLayer(layers, layer);
        pixelBuffers[id] = std::move(pixels);
        return id;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Metin katmani eklenemedi: " << error.what() << "\n";
        return -1;
    }
}

int LayerStack::addShapeLayer(Kdata::LayerData& layers, const Kdata::ShapeContent& content) {
    if (width <= 0 || height <= 0 || content.points.empty()) return -1;

    try {
        auto pixels = std::make_shared<PixelBuffer>(static_cast<std::size_t>(width) * height * 4);
        pixels->zero();

        Kdata::Layer layer;
        layer.type = Kdata::LayerType::SHAPE;
        const char* name = content.type == Kdata::ShapeType::CIRCLE ? tr("Daire")
                         : content.type == Kdata::ShapeType::LINE   ? tr("Çizgi")
                         : content.type == Kdata::ShapeType::SQUARE ? tr("Dikdörtgen")
                         : content.type == Kdata::ShapeType::GRADIENT ? tr("Degrade") : tr("Vektör yolu");
        layer.name = makeUniqueName(layers, name);
        layer.shape = content;

        const int id = insertLayer(layers, layer);
        pixelBuffers[id] = std::move(pixels);
        return id;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Sekil katmani eklenemedi: " << error.what() << "\n";
        return -1;
    }
}

int LayerStack::addSmartLayer(Kdata::LayerData& layers, const Kdata::SmartContent& content) {
    if (width <= 0 || height <= 0 || content.source == nullptr) return -1;

    try {
        auto pixels = std::make_shared<PixelBuffer>(static_cast<std::size_t>(width) * height * 4);
        pixels->zero();

        Kdata::Layer layer;
        layer.type = Kdata::LayerType::SMART;
        layer.name = makeUniqueName(layers, content.source->name.empty() ? tr("Akıllı nesne") : content.source->name);
        layer.smart = content;

        const int id = insertLayer(layers, layer);
        pixelBuffers[id] = std::move(pixels);
        return id;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Akilli nesne eklenemedi: " << error.what() << "\n";
        return -1;
    }
}

int LayerStack::addLightLayer(Kdata::LayerData& layers, int depthLayerId, const Klight::LightingSettings& settings) {
    Kdata::Layer layer;
    layer.type = Kdata::LayerType::LIGHT;
    layer.name = makeUniqueName(layers, tr(LIGHT_LAYER_NAME));
    layer.lighting = settings;
    layer.lightDepthLayerId = depthLayerId;
    return insertLayer(layers, layer);
}

int LayerStack::addMaterialLayer(Kdata::LayerData& layers, const Kdata::MaterialLayerSettings& settings, const std::string& name) {
    Kdata::Layer layer;
    layer.type = Kdata::LayerType::MATERIAL;
    layer.name = makeUniqueName(layers, name.empty() ? tr(MATERIAL_LAYER_NAME) : name);
    layer.material = settings;
    return insertLayer(layers, layer);
}

int LayerStack::addAdjustmentLayer(Kdata::LayerData& layers, const std::string& name) {
    Kdata::Layer layer;
    layer.type = Kdata::LayerType::ADJUSTMENT;
    layer.name = makeUniqueName(layers, name.empty() ? tr("Ayar katmanı") : name);
    return insertLayer(layers, layer);
}

int LayerStack::addGroup(Kdata::LayerData& layers, int index, int parentId, Kdata::Layer group, std::vector<Kdata::Layer> members) {
    try {
        group.type = Kdata::LayerType::GROUP;
        group.id = layers.nextLayerId++;
        group.parentId = parentId;
        group.name = makeUniqueName(layers, group.name);
        for (Kdata::Layer& member : members) {
            member.id = layers.nextLayerId++;
            member.parentId = group.id;
            for (Kdata::LayerAdjustment& adjustment : member.adjustments) adjustment.id = layers.nextAdjustmentId++;
            if (member.type != Kdata::LayerType::SHAPE) continue;
            auto pixels = std::make_shared<PixelBuffer>(static_cast<std::size_t>(width) * height * 4);
            pixels->zero();
            pixelBuffers[member.id] = std::move(pixels);
        }
        const int count = static_cast<int>(members.size());
        const auto at = layers.layers.insert(layers.layers.begin() + index, members.begin(), members.end());
        layers.layers.insert(at + count, group);
        layers.activeLayerIndex = index + count;
        ++contentRevision;
        ++structureRevision;
        return group.id;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Grup eklenemedi: " << error.what() << "\n";
        return -1;
    }
}

int LayerStack::addDepthLayer(Kdata::LayerData& layers, std::unique_ptr<Kdepth::DepthLayerDocument> document) {
    if (!document) return -1;

    Kdata::Layer layer;
    layer.type = Kdata::LayerType::DEPTH;
    layer.name = makeUniqueName(layers, tr(DEPTH_LAYER_NAME));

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
    const auto supported = [](Kdata::LayerType type) {
        return type != Kdata::LayerType::DEPTH && type != Kdata::LayerType::LIGHT && type != Kdata::LayerType::MATERIAL;
    };
    const int index = layers.activeLayerIndex;
    for (int i = Kdata::LayerTree::subtreeBegin(layers, index); i <= index; ++i) {
        if (!supported(layers.layers[i].type)) return false;
    }
    return true;
}

bool LayerStack::canMove(const Kdata::LayerData& layers, int direction) {
    if (!layers.hasActiveLayer()) return false;
    return Kdata::LayerTree::step(layers, layers.activeLayerIndex, direction).valid();
}

bool LayerStack::deleteActiveLayer(Kdata::LayerData& layers) {
    if (!canDelete(layers)) return false;

    // Grup, üyeleriyle birlikte silinir.
    const int index = layers.activeLayerIndex;
    const int begin = Kdata::LayerTree::subtreeBegin(layers, index);

    // İçerik paylaşımlıdır: geçmiş adımları tutuyorsa bellekte kalır, geri alınabilir.
    for (int i = begin; i <= index; ++i) {
        pixelBuffers.erase(layers.layers[i].id);
        depthDocuments.erase(layers.layers[i].id);
    }
    layers.layers.erase(layers.layers.begin() + begin, layers.layers.begin() + index + 1);
    layers.activeLayerIndex = std::max(0, begin - 1);   // silinenin altındaki seçilir
    pruneMasks(layers);
    ++contentRevision;
    ++structureRevision;
    return true;
}

int LayerStack::duplicateActiveLayer(Kdata::LayerData& layers, AdjustmentPipeline& pipeline) {
    if (!canDuplicate(layers) || width <= 0 || height <= 0) return -1;

    const int index = layers.activeLayerIndex;
    const Kdata::Layer source = layers.layers[index];

    // Tamponlar yazmadan önce kopyalandığı için kopya katman aynı tamponu paylaşabilir.
    const auto copyMask = [&](Kdata::PixelMask& mask) {
        const auto it = maskBuffers.find(mask.id);
        if (!mask.exists() || it == maskBuffers.end()) {
            mask = {};
            return;
        }
        const std::shared_ptr<PixelBuffer> buffer = it->second;
        mask.id = layers.nextMaskId++;
        maskBuffers[mask.id] = buffer;
        markMaskChanged(mask.id);
    };

    try {
        if (source.isBackground) {
            // Arka planın ayarlanmış hali (belge çözünürlüğünde) opak bir piksel katmanına dönüştürülür;
            // ayarlar kopyaya ikinci kez uygulanmaz.
            const float* adjusted = pipeline.adjustedBackgroundAt(layers, width, height);
            if (adjusted == nullptr) return -1;
            auto pixels = std::make_shared<PixelBuffer>(static_cast<std::size_t>(width) * height * 4);
            OperationWrapper::convertRgbToRgba8(adjusted, pixels->data(), width, height, 3);

            Kdata::Layer copy = source;
            copy.isBackground = false;
            copy.isLocked = false;
            copy.type = Kdata::LayerType::PIXEL;
            copy.thumbnailTextureID = 0;
            copy.name = makeUniqueName(layers, source.name + tr(" kopya"));
            copy.adjustments.clear();
            copy.liquify.reset();   // piksellere işlendi
            copyMask(copy.pixelMask);
            const int id = insertLayer(layers, copy);
            pixelBuffers[id] = std::move(pixels);
            return id;
        }

        // Katman ya da grup: alt ağacın tamamı yeni kimliklerle hemen üstüne eklenir.
        const int begin = Kdata::LayerTree::subtreeBegin(layers, index);
        std::vector<Kdata::Layer> block(layers.layers.begin() + begin, layers.layers.begin() + index + 1);
        std::unordered_map<int, int> newIds;
        for (const Kdata::Layer& layer : block) {
            const bool needsPixels = layer.type == Kdata::LayerType::PIXEL || layer.type == Kdata::LayerType::TEXT ||
                                     layer.type == Kdata::LayerType::SHAPE || layer.type == Kdata::LayerType::SMART;
            if (needsPixels && getPixels(layer.id) == nullptr) return -1;
        }
        for (Kdata::Layer& copy : block) {
            const int oldId = copy.id;
            copy.id = layers.nextLayerId++;
            newIds[oldId] = copy.id;
            if (const auto it = pixelBuffers.find(oldId); it != pixelBuffers.end()) {
                const std::shared_ptr<PixelBuffer> buffer = it->second;
                pixelBuffers[copy.id] = buffer;
            }
            copy.isLocked = false;
            copy.thumbnailTextureID = 0;
            copyMask(copy.pixelMask);
            for (Kdata::LayerAdjustment& adjustment : copy.adjustments) {
                adjustment.id = layers.nextAdjustmentId++;
                copyMask(adjustment.pixelMask);
            }
        }
        for (Kdata::Layer& copy : block) {
            if (const auto it = newIds.find(copy.parentId); it != newIds.end()) copy.parentId = it->second;
        }
        block.back().name = makeUniqueName(layers, source.name + tr(" kopya"));
        const int id = block.back().id;
        const int count = static_cast<int>(block.size());
        layers.layers.insert(layers.layers.begin() + index + 1, block.begin(), block.end());
        layers.activeLayerIndex = index + count;
        ++contentRevision;
        ++structureRevision;
        return id;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Katman cogaltilamadi: " << error.what() << "\n";
        return -1;
    }
}

bool LayerStack::moveLayer(Kdata::LayerData& layers, int layerId, const Kdata::LayerTree::Target& target) {
    if (!Kdata::LayerTree::moveTo(layers, layerId, target)) return false;
    ++contentRevision;
    ++structureRevision;
    return true;
}

bool LayerStack::moveActiveLayer(Kdata::LayerData& layers, int direction) {
    if (!layers.hasActiveLayer()) return false;
    const int id = layers.layers[layers.activeLayerIndex].id;
    return moveLayer(layers, id, Kdata::LayerTree::step(layers, layers.activeLayerIndex, direction));
}

int LayerStack::groupActiveLayer(Kdata::LayerData& layers) {
    if (!layers.hasActiveLayer()) return -1;
    const Kdata::Layer active = layers.layers[layers.activeLayerIndex];
    if (active.isLocked && !active.isBackground) return -1;

    Kdata::Layer group;
    group.type = Kdata::LayerType::GROUP;
    group.name = makeUniqueName(layers, tr(GROUP_LAYER_NAME));
    group.blendMode = Kdata::BlendMode::PASS_THROUGH;
    group.id = layers.nextLayerId++;
    group.parentId = active.isBackground ? -1 : active.parentId;
    // Kırpılmış katman gruplanınca kırpma gruba geçer: görünüm değişmez.
    group.isClipped = active.isClipped;

    const int index = layers.activeLayerIndex;
    if (!active.isBackground) {
        layers.layers[index].parentId = group.id;
        layers.layers[index].isClipped = false;
    }
    layers.layers.insert(layers.layers.begin() + index + 1, group);
    layers.activeLayerIndex = index + 1;
    ++contentRevision;
    ++structureRevision;
    return group.id;
}

bool LayerStack::ungroupActiveLayer(Kdata::LayerData& layers) {
    if (!layers.hasActiveLayer()) return false;
    const int index = layers.activeLayerIndex;
    const Kdata::Layer group = layers.layers[index];
    if (group.type != Kdata::LayerType::GROUP || group.isLocked) return false;

    const int begin = Kdata::LayerTree::subtreeBegin(layers, index);
    for (int i = begin; i < index; ++i) {
        if (layers.layers[i].parentId == group.id) layers.layers[i].parentId = group.parentId;
    }
    layers.layers.erase(layers.layers.begin() + index);
    layers.activeLayerIndex = std::max(0, index - 1);
    pruneMasks(layers);
    ++contentRevision;
    ++structureRevision;
    return true;
}

bool LayerStack::bakeLiquify(Kdata::Layer& layer) {
    if (layer.liquify == nullptr || layer.type != Kdata::LayerType::PIXEL || layer.isBackground) return false;
    const auto source = pixelBuffer(layer.id);
    PixelBuffer* target = source ? beginPixelWrite(layer.id) : nullptr;
    if (target == nullptr) return false;
    Kutil::WarpSampler().rgba8(source->data(), target->data(), width, height, *layer.liquify);
    layer.liquify.reset();
    markContentChanged();
    return true;
}

int LayerStack::createMask(Kdata::LayerData& layers, const unsigned char* source, unsigned char fill) {
    if (width <= 0 || height <= 0) return 0;
    try {
        const std::size_t count = static_cast<std::size_t>(width) * height;
        auto buffer = std::make_shared<PixelBuffer>(count);
        const cudaError_t status = source != nullptr ? cudaMemcpy(buffer->data(), source, count, cudaMemcpyDeviceToDevice)
                                                     : cudaMemset(buffer->data(), fill, count);
        if (status != cudaSuccess) {
            std::cerr << "[LayerStack] Maske doldurulamadi: " << cudaGetErrorString(status) << "\n";
            return 0;
        }
        const int id = layers.nextMaskId++;
        maskBuffers[id] = std::move(buffer);
        markMaskChanged(id);
        return id;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Maske eklenemedi: " << error.what() << "\n";
        return 0;
    }
}

bool LayerStack::attachMask(int maskId, const unsigned char* host, int sourceWidth, int sourceHeight) {
    if (maskId == 0 || host == nullptr || width <= 0 || height <= 0 || sourceWidth <= 0 || sourceHeight <= 0) return false;
    try {
        const std::size_t count = static_cast<std::size_t>(width) * height;
        std::vector<unsigned char> resized;
        if (sourceWidth != width || sourceHeight != height) {
            resized.resize(count);
            stbir_resize_uint8(host, sourceWidth, sourceHeight, 0, resized.data(), width, height, 0, 1);
            host = resized.data();
        }
        auto buffer = std::make_shared<PixelBuffer>(count);
        buffer->copyFromHost(host, count);
        maskBuffers[maskId] = std::move(buffer);
        markMaskChanged(maskId);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Maske yuklenemedi: " << error.what() << "\n";
        return false;
    }
}

bool LayerStack::downloadMask(int maskId, std::vector<unsigned char>& out) const {
    const auto it = maskBuffers.find(maskId);
    if (it == maskBuffers.end() || !it->second) return false;
    out.resize(it->second->size());
    it->second->copyToHost(out.data(), out.size());
    return true;
}

std::shared_ptr<const LayerStack::PixelBuffer> LayerStack::maskBuffer(int maskId) const {
    const auto it = maskBuffers.find(maskId);
    return it != maskBuffers.end() ? it->second : nullptr;
}

LayerStack::PixelBuffer* LayerStack::beginMaskWrite(int maskId) {
    const auto it = maskBuffers.find(maskId);
    if (it == maskBuffers.end() || !it->second) return nullptr;
    try {
        auto copy = std::make_shared<PixelBuffer>(it->second->size());
        copy->copyFromDevice(*it->second);
        it->second = copy;
        markMaskChanged(maskId);
        return copy.get();
    } catch (const std::exception& error) {
        std::cerr << "[LayerStack] Maske yazmaya acilamadi: " << error.what() << "\n";
        return nullptr;
    }
}

unsigned long long LayerStack::maskRevision(int maskId) const {
    const auto it = maskRevisions.find(maskId);
    return it != maskRevisions.end() ? it->second : 0;
}

void LayerStack::pruneMasks(const Kdata::LayerData& layers) {
    const auto used = [&](int id) {
        return std::any_of(layers.layers.begin(), layers.layers.end(), [&](const Kdata::Layer& layer) {
            return layer.pixelMask.id == id ||
                   std::any_of(layer.adjustments.begin(), layer.adjustments.end(),
                               [&](const Kdata::LayerAdjustment& adjustment) { return adjustment.pixelMask.id == id; });
        });
    };
    for (auto it = maskBuffers.begin(); it != maskBuffers.end();) {
        if (used(it->first)) {
            ++it;
        } else {
            maskRevisions.erase(it->first);
            it = maskBuffers.erase(it);
        }
    }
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
    snapshot.masks = maskBuffers;
    for (const auto& [id, document] : depthDocuments) {
        if (document) snapshot.depth[id] = {document, document->captureState()};
    }
    return snapshot;
}

void LayerStack::restoreContent(const ContentSnapshot& snapshot) {
    pixelBuffers = snapshot.pixels;
    maskBuffers = snapshot.masks;
    maskRevisions.clear();
    for (const auto& [id, buffer] : maskBuffers) markMaskChanged(id);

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

void LayerStack::replacePixels(int layerId, std::shared_ptr<PixelBuffer> pixels) {
    if (!pixels) return;
    pixelBuffers[layerId] = std::move(pixels);
    ++contentRevision;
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
    for (const auto& [id, mask] : maskBuffers) {
        std::uint64_t value = reinterpret_cast<std::uintptr_t>(mask.get()) ^ (static_cast<std::uint64_t>(id) << 44);
        value ^= value >> 31;
        value *= 0x94D049BB133111EBull;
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
