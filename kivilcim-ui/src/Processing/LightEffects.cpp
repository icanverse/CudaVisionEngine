#include "Processing/LightEffects.h"

#include "Data/LayerTree.h"
#include "Dialogs/SubjectDialog.h"
#include "Import/ImageReader.h"
#include "Inference/ModelStore.h"
#include "Layers/LayerStylePanel.h"
#include "Platform/Locale.h"
#include "Plugin/ContentRegistry.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/SelectionPipeline.h"
#include "Processing/ShapePipeline.h"
#include "Style/LayerStyleRenderer.h"
#include "TextureUtility/TextureUtility.h"
#include "Tools/SelectionTool.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <utility>

using Kcore::tr;
using Kdata::LayerType;
using Kdata::LightEffectRequest;

namespace Kui {

namespace {

constexpr int THUMBNAIL_SIDE = 224;
constexpr float FOCUS_SOFTNESS = 0.012f;        // Odak vurgusu: kenar yumuşaklığı (belge genişliğinin payı)
constexpr float FOCUS_DARKENING = 0.55f;
constexpr float FOCUS_FADING = 0.3f;
constexpr float RIM_WIDTH = 0.04f;

bool isLine(const Kdata::Layer& layer) {
    return layer.type == LayerType::SHAPE && (layer.shape.type == Kdata::ShapeType::LINE || layer.shape.type == Kdata::ShapeType::VECTOR);
}

} // namespace

// Belgenin küçük kopyası: paketler bunun üstüne kurulup çizilir.
struct LightEffects::Thumbnails {
    AdjustmentPipeline pipeline{true};
    LayerStack stack;
    Kdata::LayerData base;
    LayerStack::PixelBuffer mask;
    bool hasMask = false;
    float projectWidth = 1.0f;
    std::size_t next = 0;
};

LightEffects::LightEffects() = default;
LightEffects::~LightEffects() = default;

void LightEffects::release() {
    for (Package& package : packages) TextureUtility::deleteTexture(package.texture);
    packages.clear();
    thumbnails.reset();
    subject.reset();
    subjectKey = 0;
    shelvedSelection.clear();
    waiting = LightEffectRequest::NONE;
    wasOpen = searched = false;
    lineLayerId = -1;
}

Kdata::Layer* LightEffects::activeGroup(Kdata::LayerData& layers) {
    if (!layers.hasActiveLayer()) return nullptr;
    Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    return layer.type == LayerType::GROUP && !layer.lightEffect.package.empty() ? &layer : nullptr;
}

void LightEffects::open(Kdata::WorkspaceStateData& state) {
    state.tools.activeCanvasTool = Kdata::CanvasTool::NONE;
    state.tools.activeAdjustment.clear();
    state.tools.activePluginPanel.clear();
    state.tools.layerStylePanel = false;
    state.tools.lightEffectsPanel = true;
    state.layers.activeAdjustmentId = -1;
    state.layers.maskEditing = false;
}

void LightEffects::loadPackages(Kdata::LightEffectsContext& context) {
    for (Package& package : packages) TextureUtility::deleteTexture(package.texture);
    packages.clear();
    context.entries.clear();
    for (const Kplugin::ContentItem& item : Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::LIGHT_EFFECT)) {
        Package package;
        std::string error;
        package.id = item.id;
        if (!LightEffectPackage::load(item.file, package.content, error)) {
            std::cerr << "[LightEffects] " << item.id << ": " << error << "\n";
            continue;
        }
        context.entries.push_back({item.id, item.displayName(), 0, package.content.secondColor, package.content.needsSubject()});
        std::copy(std::begin(package.content.color), std::end(package.content.color), context.entries.back().color);
        std::copy(std::begin(package.content.color2), std::end(package.content.color2), context.entries.back().color2);
        packages.push_back(std::move(package));
    }
}

const LightEffects::Package* LightEffects::find(const std::string& id) const {
    const auto it = std::find_if(packages.begin(), packages.end(), [&](const Package& package) { return package.id == id; });
    return it != packages.end() ? &*it : nullptr;
}

// Kullanıcının seçimini özne olarak saklar. Yeni bir özne ise true.
bool LightEffects::captureSubject(Kdata::WorkspaceStateData& state, const LayerStack& layerStack, const SelectionPipeline& selection) {
    if (!selection.hasSelection() || selection.maskData() == nullptr || state.selection.shapes.empty()) return false;
    const std::uint64_t key = Kutil::selectionSignature(state.selection.shapes, state.tools.selectionCtx.feather);
    if (key == subjectKey && !subject.empty()) return false;
    const std::size_t count = static_cast<std::size_t>(layerStack.getWidth()) * layerStack.getHeight();
    if (subject.size() != count) subject.resizeDiscard(count);
    subject.copyFromDevice(selection.maskData(), count);
    subjectKey = key;
    return true;
}

// Var olan efektin öznesi: özne alanlı üyesinin maskesi.
bool LightEffects::subjectFromGroup(const Kdata::LayerData& layers, const LayerStack& layerStack, int groupIndex) {
    const Package* package = find(layers.layers[groupIndex].lightEffect.package);
    if (package == nullptr) return false;
    const int begin = Kdata::LayerTree::subtreeBegin(layers, groupIndex);
    if (groupIndex - begin != static_cast<int>(package->content.members.size())) return false;
    for (std::size_t i = 0; i < package->content.members.size(); ++i) {
        const LightEffectPackage::Area area = package->content.members[i].area;
        const Kdata::Layer& layer = layers.layers[begin + static_cast<int>(i)];
        if ((area != LightEffectPackage::Area::SUBJECT && area != LightEffectPackage::Area::LINE) || layer.type != LayerType::ADJUSTMENT) continue;
        const auto mask = layerStack.maskBuffer(layer.pixelMask.id);
        if (mask == nullptr) continue;
        if (subject.size() != mask->size()) subject.resizeDiscard(mask->size());
        subject.copyFromDevice(*mask);
        subjectKey = 0;
        return true;
    }
    return false;
}

int LightEffects::build(Kdata::LayerData& layers, LayerStack& layerStack, const Package& package, const Kdata::LightEffectTag& tag, float projectWidth,
                        const unsigned char* mask, const Kdata::Layer* line, int index, int parentId) {
    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    Kutil::LayerStyleRenderer softener;
    std::vector<Kdata::Layer> members;
    for (const LightEffectPackage::Member& member : package.content.members) {
        Kdata::Layer layer;
        layer.type = LayerType::ADJUSTMENT;
        layer.name = Kcore::Locale::english() ? member.nameEn : member.nameTr;
        const bool useLine = member.area == LightEffectPackage::Area::LINE && line != nullptr;
        if (useLine) {
            layer.type = LayerType::SHAPE;
            layer.shape = line->shape;
            layer.transform = line->transform;
        } else if (member.area != LightEffectPackage::Area::ALL) {
            if (mask == nullptr) continue;      // özne bilinmiyorsa (küçük resim) yalnızca genel ayarlar
            LayerStack::PixelBuffer soft(static_cast<std::size_t>(width) * height);
            softener.softenMask(mask, soft.data(), width, height, member.softness * static_cast<float>(width),
                                member.area == LightEffectPackage::Area::OUTSIDE);
            const int id = layerStack.createMask(layers, soft.data());
            if (id == 0) return -1;
            layer.pixelMask = {id, true};
        }
        LightEffectPackage::apply(member, tag, projectWidth, layer);
        if (member.area == LightEffectPackage::Area::LINE) {
            layer.styles.at(Kutil::StyleKind::NEON).mode = static_cast<int>(useLine ? Kutil::NeonMode::LAYER : Kutil::NeonMode::CONTOUR);
        }
        members.push_back(std::move(layer));
    }
    Kdata::Layer group;
    const auto items = Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::LIGHT_EFFECT);
    const auto item = std::find_if(items.begin(), items.end(), [&](const Kplugin::ContentItem& candidate) { return candidate.id == package.id; });
    group.name = item != items.end() ? item->displayName() : tr("Işık efekti");
    group.blendMode = Kdata::BlendMode::PASS_THROUGH;
    group.isExpanded = false;
    group.lightEffect = tag;
    group.lightEffect.package = package.id;
    return layerStack.addGroup(layers, index, parentId, std::move(group), std::move(members));
}

// Kurulu grubun değerlerini yerinde günceller. Kullanıcı katman eklediyse / sildiyse false.
bool LightEffects::configure(Kdata::LayerData& layers, const Package& package, const Kdata::LightEffectTag& tag, int groupIndex, float projectWidth) {
    Kdata::Layer& group = layers.layers[groupIndex];
    const int begin = Kdata::LayerTree::subtreeBegin(layers, groupIndex);
    const auto& members = package.content.members;
    if (group.lightEffect.package != package.id || groupIndex - begin != static_cast<int>(members.size())) return false;
    for (std::size_t i = 0; i < members.size(); ++i) {
        Kdata::Layer& layer = layers.layers[begin + static_cast<int>(i)];
        const int mode = layer.styles.at(Kutil::StyleKind::NEON).mode;
        const std::size_t before = layer.adjustments.size();
        LightEffectPackage::apply(members[i], tag, projectWidth, layer);
        for (std::size_t k = before; k < layer.adjustments.size(); ++k) layer.adjustments[k].id = layers.nextAdjustmentId++;   // silinmiş ayar geri geldi
        layer.styles.at(Kutil::StyleKind::NEON).mode = mode;
    }
    group.lightEffect = tag;
    group.lightEffect.package = package.id;
    return true;
}

void LightEffects::remove(Kdata::WorkspaceStateData& state, LayerStack& layerStack, int groupId) {
    const int index = Kdata::LayerTree::indexOf(state.layers, groupId);
    if (index < 0) return;
    LayerAdjustments::selectLayer(state, index);
    state.layers.layers[index].isLocked = false;
    layerStack.deleteActiveLayer(state.layers);
}

void LightEffects::choose(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    Kdata::LightEffectsContext& context = state.editors.lightEffects;
    const Package* package = find(context.wanted.package);
    if (package == nullptr) return;
    Kdata::LayerData& layers = state.layers;
    const float projectWidth = static_cast<float>(state.project.projectWidth);
    int index = static_cast<int>(layers.layers.size()), parentId = -1;
    const int existing = Kdata::LayerTree::indexOf(layers, context.groupId);
    Kdata::Layer line;
    bool hasLine = false;
    if (existing >= 0) {
        // Aynı yere kurulur; çizgi üyesi ve öznesi taşınır.
        if (subject.empty()) subjectFromGroup(layers, layerStack, existing);
        for (int i = Kdata::LayerTree::subtreeBegin(layers, existing); i < existing && !hasLine; ++i) {
            if (isLine(layers.layers[i])) {
                line = layers.layers[i];
                hasLine = true;
            }
        }
    }
    if (const int i = Kdata::LayerTree::indexOf(layers, lineLayerId); !hasLine && i >= 0 && isLine(layers.layers[i])) {
        line = layers.layers[i];
        hasLine = true;
    }
    const bool needsMask = std::any_of(package->content.members.begin(), package->content.members.end(), [&](const LightEffectPackage::Member& member) {
        return member.area != LightEffectPackage::Area::ALL && !(member.area == LightEffectPackage::Area::LINE && hasLine);
    });
    if (needsMask && subject.empty()) {         // özne bulununca sürer
        waiting = LightEffectRequest::CHOOSE;
        waitingTag = context.wanted;
        SubjectDialog::request(state, Kdata::SubjectAction::SELECT);
        return;
    }
    const bool fresh = existing < 0;
    if (!fresh) {
        parentId = layers.layers[existing].parentId;
        index = Kdata::LayerTree::subtreeBegin(layers, existing);
        remove(state, layerStack, context.groupId);
    } else {
        shelvedActive = layers.hasActiveLayer() ? layers.layers[layers.activeLayerIndex].id : -1;
        shelvedSelection = state.selection.shapes;
        context.previewing = true;
    }
    state.selection.clear();
    context.groupId = build(layers, layerStack, *package, context.wanted, projectWidth, subject.empty() ? nullptr : subject.data(),
                            hasLine ? &line : nullptr, index, parentId);
    LayerAdjustments::selectLayer(state, std::max(Kdata::LayerTree::indexOf(layers, context.groupId), 0));
    layerStack.pruneMasks(layers);
    if (context.groupId < 0) context.previewing = false;
}

void LightEffects::finish(Kdata::WorkspaceStateData& state, bool keep, LayerStack& layerStack) {
    Kdata::LightEffectsContext& context = state.editors.lightEffects;
    if (!keep && context.previewing) {
        remove(state, layerStack, context.groupId);
        state.selection.shapes = shelvedSelection;
        if (const int index = Kdata::LayerTree::indexOf(state.layers, shelvedActive); index >= 0) LayerAdjustments::selectLayer(state, index);
    }
    shelvedSelection.clear();
    context.previewing = false;
    context.groupId = -1;
    state.tools.lightEffectsPanel = false;
}

void LightEffects::addFromSelection(Kdata::WorkspaceStateData& state, LayerStack& layerStack, bool rim) {
    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    LayerStack::PixelBuffer soft(static_cast<std::size_t>(width) * height);
    Kutil::LayerStyleRenderer().softenMask(subject.data(), soft.data(), width, height, rim ? 0.0f : FOCUS_SOFTNESS * static_cast<float>(width), !rim);
    Kdata::LayerData& layers = state.layers;
    const int maskId = layerStack.createMask(layers, soft.data());
    if (maskId == 0 || layerStack.addAdjustmentLayer(layers, rim ? tr("Kenar ışığı") : tr("Odak vurgusu")) < 0) return;
    Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    layer.pixelMask = {maskId, true};
    state.selection.clear();
    if (rim) {
        layer.styles.at(Kutil::StyleKind::RIM).size = RIM_WIDTH * static_cast<float>(state.project.projectWidth);
        LayerStylePanel::open(state, Kutil::StyleKind::RIM);
        return;
    }
    if (!LayerAdjustments::selectOrAdd(state, Krender::AdjustmentIds::FOCUS_ACCENT)) return;
    if (Kdata::LayerAdjustment* adjustment = LayerAdjustments::findActive(layers)) {
        adjustment->setValue("karartma", FOCUS_DARKENING);
        adjustment->setValue("solma", FOCUS_FADING);
    }
}

void LightEffects::updateThumbnails(Kdata::WorkspaceStateData& state, const LayerStack& layerStack, AdjustmentPipeline& pipeline) {
    Kdata::LightEffectsContext& context = state.editors.lightEffects;
    if (thumbnails == nullptr) {
        // Belge, düzenlenen efekt gizlenerek küçük boyda çizilir.
        Kdata::LayerData plain = state.layers;
        if (const int index = Kdata::LayerTree::indexOf(plain, context.groupId); index >= 0) plain.layers[index].isVisible = false;
        pipeline.render(plain, layerStack);
        std::vector<float> rgba;
        if (!pipeline.readComposite(rgba)) return;
        const int fromWidth = pipeline.getProxyWidth(), fromHeight = pipeline.getProxyHeight();
        const float scale = std::min(1.0f, static_cast<float>(THUMBNAIL_SIDE) / static_cast<float>(std::max(fromWidth, fromHeight)));
        AdjustmentPipeline::DecodedImage image;
        image.image.width = std::max(1, static_cast<int>(std::lround(static_cast<float>(fromWidth) * scale)));
        image.image.height = std::max(1, static_cast<int>(std::lround(static_cast<float>(fromHeight) * scale)));
        image.image.channels = 3;
        image.image.pixels.assign(static_cast<std::size_t>(image.image.width) * image.image.height * 3, 0.0f);
        image.sourceWidth = state.project.projectWidth;
        image.sourceHeight = state.project.projectHeight;
        const int width = image.image.width, height = image.image.height;
        std::vector<unsigned char> full, mask(static_cast<std::size_t>(width) * height);
        const int maskWidth = layerStack.getWidth(), maskHeight = layerStack.getHeight();
        if (!subject.empty()) {
            full.resize(subject.size());
            subject.copyToHost(full.data(), full.size());
        }
        // Alan ortalaması: hedef pikselin kapladığı kaynak pikselleri.
        const auto average = [&](int x, int y, int sourceWidth, int sourceHeight, auto&& add) {
            const int x0 = x * sourceWidth / width, x1 = std::max(x0 + 1, (x + 1) * sourceWidth / width);
            const int y0 = y * sourceHeight / height, y1 = std::max(y0 + 1, (y + 1) * sourceHeight / height);
            for (int sy = y0; sy < y1; ++sy) {
                for (int sx = x0; sx < x1; ++sx) add(static_cast<std::size_t>(sy) * sourceWidth + sx);
            }
            return static_cast<float>((x1 - x0) * (y1 - y0));
        };
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t target = static_cast<std::size_t>(y) * width + x;
                float sum[3] = {};
                const float count = average(x, y, fromWidth, fromHeight, [&](std::size_t i) {
                    for (int c = 0; c < 3; ++c) sum[c] += rgba[i * 4 + c] * rgba[i * 4 + 3];
                });
                for (int c = 0; c < 3; ++c) image.image.pixels[target * 3 + c] = sum[c] / count;
                if (full.empty()) continue;
                float cover = 0.0f;
                const float pixels = average(x, y, maskWidth, maskHeight, [&](std::size_t i) { cover += full[i]; });
                mask[target] = static_cast<unsigned char>(cover / pixels + 0.5f);
            }
        }
        auto made = std::make_unique<Thumbnails>();
        if (!made->pipeline.loadDecoded(image)) return;
        made->stack.initialize(made->base, width, height, 0);
        made->projectWidth = static_cast<float>(state.project.projectWidth);
        if (!full.empty()) {
            made->mask.resizeDiscard(mask.size());
            made->mask.copyFromHost(mask.data(), mask.size());
            made->hasMask = true;
        }
        context.aspect = static_cast<float>(width) / static_cast<float>(height);
        thumbnails = std::move(made);
        return;
    }
    if (thumbnails->next >= packages.size()) return;
    Package& package = packages[thumbnails->next++];
    Kdata::LayerData layers = thumbnails->base;
    Kdata::LightEffectTag tag;
    std::copy(std::begin(package.content.color), std::end(package.content.color), tag.color);
    std::copy(std::begin(package.content.color2), std::end(package.content.color2), tag.color2);
    if (build(layers, thumbnails->stack, package, tag, thumbnails->projectWidth, thumbnails->hasMask ? thumbnails->mask.data() : nullptr, nullptr, 1, -1) < 0) return;
    thumbnails->pipeline.render(layers, thumbnails->stack);
    thumbnails->stack.pruneMasks(thumbnails->base);
    std::vector<float> rgba;
    if (!thumbnails->pipeline.readComposite(rgba)) return;
    std::vector<unsigned char> bytes(rgba.size());
    for (std::size_t i = 0; i < rgba.size(); ++i) bytes[i] = static_cast<unsigned char>(std::clamp(rgba[i], 0.0f, 1.0f) * 255.0f + 0.5f);
    TextureUtility::deleteTexture(package.texture);
    package.texture = TextureUtility::createTextureFromPixels(bytes.data(), thumbnails->pipeline.getProxyWidth(), thumbnails->pipeline.getProxyHeight());
}

void LightEffects::update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline, const SelectionPipeline& selection) {
    Kdata::LightEffectsContext& context = state.editors.lightEffects;
    Kdata::LayerData& layers = state.layers;
    try {
        // Grup başka yoldan kalktıysa (geri alma, sayfa değişimi) düzenleme biter.
        if (const int index = Kdata::LayerTree::indexOf(layers, context.groupId); context.groupId >= 0 && (index < 0 || layers.layers[index].lightEffect.package.empty())) {
            context.groupId = -1;
            context.previewing = false;
            state.tools.lightEffectsPanel = false;
        }
        const bool searching = state.editors.activeEditor == Kdata::ExclusiveEditor::SUBJECT;

        // Seçili efekt grubu panel açık olmasa da düzenlenir.
        Kdata::Layer* group = activeGroup(layers);
        if (!context.previewing) {
            context.groupId = group != nullptr ? group->id : -1;
        } else if (!state.tools.lightEffectsPanel || group == nullptr || group->id != context.groupId) {
            // Başka araca ya da katmana geçildi: görünen sonuç kalır (Ctrl+Z geri alır).
            context.previewing = false;
            state.tools.lightEffectsPanel = false;
            shelvedSelection.clear();
        }
        const bool open = state.tools.lightEffectsPanel || group != nullptr;
        if (open && !wasOpen) {
            loadPackages(context);
            thumbnails.reset();
            subject.reset();
            subjectKey = 0;
            searched = false;
            if (group != nullptr) subjectFromGroup(layers, layerStack, layers.activeLayerIndex);
            lineLayerId = layers.hasActiveLayer() && isLine(layers.layers[layers.activeLayerIndex]) ? layers.layers[layers.activeLayerIndex].id : -1;
        } else if (!open && wasOpen) {
            thumbnails.reset();     // ekran kartı belleği bırakılır
            if (waiting == LightEffectRequest::NONE) subject.reset();
        }
        wasOpen = open;

        const LightEffectRequest request = std::exchange(context.request, LightEffectRequest::NONE);
        const bool wantsSubject = open || waiting != LightEffectRequest::NONE || request == LightEffectRequest::FOCUS || request == LightEffectRequest::RIM;
        if (wantsSubject && captureSubject(state, layerStack, selection)) thumbnails.reset();
        context.hasSubject = !subject.empty();

        if (state.tools.lightEffectsPanel && !context.hasSubject && !searched && !searching && state.selection.shapes.empty()) {
            searched = true;
            if (Kinfer::ModelStore::installed(SubjectDialog::modelFor(Kdata::SubjectAction::SELECT))) {
                SubjectDialog::request(state, Kdata::SubjectAction::SELECT);
                return;
            }
        }

        switch (request) {
            case LightEffectRequest::CHOOSE:
                choose(state, layerStack);
                break;
            case LightEffectRequest::CONFIGURE: {
                const int index = Kdata::LayerTree::indexOf(layers, context.groupId);
                const Package* package = find(context.wanted.package);
                if (index >= 0 && package != nullptr && !layers.layers[index].isLocked &&
                    !configure(layers, *package, context.wanted, index, static_cast<float>(state.project.projectWidth))) choose(state, layerStack);
                break;
            }
            case LightEffectRequest::ACCEPT:
            case LightEffectRequest::CANCEL:
                finish(state, request == LightEffectRequest::ACCEPT, layerStack);
                break;
            case LightEffectRequest::FOCUS:
            case LightEffectRequest::RIM:
                if (!subject.empty() && !state.selection.shapes.empty()) {
                    addFromSelection(state, layerStack, request == LightEffectRequest::RIM);
                    subject.reset();
                } else {
                    subject.reset();
                    subjectKey = 0;
                    waiting = request;
                    SubjectDialog::request(state, Kdata::SubjectAction::SELECT);
                }
                return;
            case LightEffectRequest::INVERT_SELECTION: {
                if (!selection.hasSelection() || selection.maskData() == nullptr) break;
                const int width = layerStack.getWidth(), height = layerStack.getHeight();
                LayerStack::PixelBuffer inverse(static_cast<std::size_t>(width) * height);
                Kutil::LayerStyleRenderer().softenMask(selection.maskData(), inverse.data(), width, height, 0.0f, true);
                std::vector<unsigned char> host(inverse.size()), flipped(inverse.size());
                inverse.copyToHost(host.data(), host.size());
                for (int y = 0; y < height; ++y) {      // seçim parçasında satır 0 üst kenardır
                    std::copy_n(host.data() + static_cast<std::size_t>(height - 1 - y) * width, width, flipped.data() + static_cast<std::size_t>(y) * width);
                }
                auto raster = Kutil::SelectionRaster::fromImage(flipped, width, height);
                state.selection.clear();
                if (raster != nullptr) SelectionTool::commitShape(state, Kutil::makeRasterShape(std::move(raster), Kutil::SelectionOperation::REPLACE));
                break;
            }
            case LightEffectRequest::NONE:
                break;
        }

        // Özne aranırken bekleyen iş: bulunduysa yapılır, pencere kapatıldıysa düşer.
        if (waiting != LightEffectRequest::NONE && !searching && request == LightEffectRequest::NONE) {
            const LightEffectRequest pending = waiting;
            if (!subject.empty()) {
                waiting = LightEffectRequest::NONE;
                if (pending == LightEffectRequest::CHOOSE) {
                    context.wanted = waitingTag;
                    choose(state, layerStack);
                } else {
                    addFromSelection(state, layerStack, pending == LightEffectRequest::RIM);
                    subject.reset();
                }
            } else if (state.selection.shapes.empty() && !state.editors.modelDownloading) {
                waiting = LightEffectRequest::NONE;
            }
        }

        if (open && !searching) updateThumbnails(state, layerStack, pipeline);
        for (std::size_t i = 0; i < context.entries.size() && i < packages.size(); ++i) context.entries[i].thumbnail = packages[i].texture;
    } catch (const std::exception& error) {
        std::cerr << "[LightEffects] " << error.what() << "\n";
        waiting = LightEffectRequest::NONE;
    }
}

} // namespace Kui
