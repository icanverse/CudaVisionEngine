#include "Presentation/PageMotionPlayer.h"
#include "Layers/MenuCommands.h"

#include "Data/WorkspaceStateData.h"
#include "Platform/Locale.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "TextureUtility/CudaDynamicTexture.cuh"
#include "Theme/SircaWidgets.h"
#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <iterator>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float MAX_SHIFT = 0.075f;     // güç 1: uzun kenarın oranı
constexpr float MAX_ZOOM = 0.30f;
constexpr double TWO_PI = 6.283185307179586;

struct KindInfo {
    Kdata::PageMotionKind kind;
    const char* keyword;
    const char* name;
};

constexpr KindInfo KINDS[] = {
    {Kdata::PageMotionKind::NONE, "yok", "Yok"},
    {Kdata::PageMotionKind::ZOOM_IN, "yaklas", "Yaklaş"},
    {Kdata::PageMotionKind::ZOOM_OUT, "uzaklas", "Uzaklaş"},
    {Kdata::PageMotionKind::SLIDE_LEFT, "sola", "Sola kay"},
    {Kdata::PageMotionKind::SLIDE_RIGHT, "saga", "Sağa kay"},
    {Kdata::PageMotionKind::FLOAT, "suzul", "Süzül (durmadan)"},
};

// En üstteki yazı ve şekiller: fotoğrafın üstünde sabit durabilecek katmanlar.
std::vector<int> floatingLayers(const Kdata::LayerData& layers) {
    std::vector<int> result;
    for (int i = static_cast<int>(layers.layers.size()) - 1; i >= 0; --i) {
        const Kdata::Layer& layer = layers.layers[i];
        if (!layer.isVisible) continue;
        const bool flat = (layer.type == Kdata::LayerType::TEXT || layer.type == Kdata::LayerType::SHAPE) && layer.parentId < 0 &&
                          !layer.isClipped && layer.blendMode == Kdata::BlendMode::NORMAL;
        if (!flat) break;
        result.push_back(i);
    }
    return result;
}

} // namespace

PageMotionPlayer::PageMotionPlayer() = default;
PageMotionPlayer::~PageMotionPlayer() = default;

void PageMotionPlayer::release() {
    photo.release();
    target.reset();
}

const char* PageMotionPlayer::keyword(Kdata::PageMotionKind kind) {
    for (const KindInfo& info : KINDS) {
        if (info.kind == kind) return info.keyword;
    }
    return KINDS[0].keyword;
}

bool PageMotionPlayer::parse(const std::string& word, Kdata::PageMotionKind& kind) {
    const auto found = std::find_if(std::begin(KINDS), std::end(KINDS), [&](const KindInfo& info) { return word == info.keyword; });
    if (found == std::end(KINDS)) return false;
    kind = found->kind;
    return true;
}

Kdepth::ParallaxCamera PageMotionPlayer::cameraAt(const Kdata::PageMotion& motion, double seconds) {
    const double turns = std::max(seconds, 0.0) / std::max(motion.duration, 0.5f);
    const float strength = std::clamp(motion.strength, 0.0f, 1.0f);
    const auto t = static_cast<float>(0.5 - 0.5 * std::cos(std::min(turns, 1.0) * TWO_PI * 0.5));      // yumuşak başlar, yumuşak durur
    const float shift = MAX_SHIFT * strength;
    Kdepth::ParallaxCamera camera;
    switch (motion.kind) {
        case Kdata::PageMotionKind::ZOOM_IN:     camera.zoom = MAX_ZOOM * strength * t; break;
        case Kdata::PageMotionKind::ZOOM_OUT:    camera.zoom = MAX_ZOOM * strength * (1.0f - t); break;
        case Kdata::PageMotionKind::SLIDE_LEFT:  camera.x = shift * (1.0f - 2.0f * t); camera.margin = shift; break;
        case Kdata::PageMotionKind::SLIDE_RIGHT: camera.x = shift * (2.0f * t - 1.0f); camera.margin = shift; break;
        case Kdata::PageMotionKind::FLOAT:
            camera.x = shift * 0.7f * static_cast<float>(std::sin(turns * TWO_PI));
            camera.y = shift * 0.3f * static_cast<float>(1.0 - std::cos(turns * TWO_PI)) - shift * 0.3f;
            camera.zoom = MAX_ZOOM * 0.25f * strength * static_cast<float>(0.5 - 0.5 * std::cos(turns * TWO_PI));
            camera.margin = shift * 0.7f;
            break;
        default: break;
    }
    return camera;
}

bool PageMotionPlayer::prepare(const Kdata::WorkspaceStateData& state, AdjustmentPipeline& pipeline, const LayerStack& layerStack) {
    try {
        std::vector<float> image, overlay;
        const std::vector<int> floating = floatingLayers(state.layers);
        if (!floating.empty()) {
            Kdata::LayerData below = state.layers, above = state.layers;
            for (Kdata::Layer& layer : above.layers) layer.isVisible = false;
            for (const int i : floating) {
                below.layers[i].isVisible = false;
                above.layers[i].isVisible = true;
            }
            pipeline.render(above, layerStack);
            pipeline.readComposite(overlay);
            pipeline.render(below, layerStack);
        }
        const bool read = pipeline.readComposite(image);
        const Kdepth::DepthMap* depth = pipeline.sceneDepth();
        const int width = pipeline.getProxyWidth(), height = pipeline.getProxyHeight();
        if (read && depth != nullptr) photo.prepare(image, width, height, *depth, overlay);
        if (!floating.empty()) pipeline.render(state.layers, layerStack);
        return read && depth != nullptr;
    } catch (const std::exception& error) {
        std::cerr << "[Hareketli fotograf] " << error.what() << "\n";
        photo.release();
        return false;
    }
}

unsigned int PageMotionPlayer::render(const Kdata::PageMotion& motion, double seconds) {
    if (!photo.isReady()) return 0;
    try {
        if (!target || target->getWidth() != photo.getWidth() || target->getHeight() != photo.getHeight()) {
            target.reset();
            target = std::make_unique<CudaDynamicTexture>(photo.getWidth(), photo.getHeight(), true);
        }
        const float* frame = photo.render(cameraAt(motion, seconds));
        return target->updateFromDeviceData(frame, 4, 1.0f) ? target->getTextureID() : 0;
    } catch (const std::exception& error) {
        std::cerr << "[Hareketli fotograf] " << error.what() << "\n";
        photo.release();
        return 0;
    }
}

void PageMotionPlayer::menuItems(Kdata::WorkspaceStateData& state, int pageIndex) {
    Kdata::PagesData& pages = state.pages;
    if (!pages.valid(pageIndex)) return;
    Kdata::PageMotion& motion = pages.pages[pageIndex].motion;
    bool changed = false;
    ImGui::PushItemFlag(ImGuiItemFlags_AutoClosePopups, false);
    for (const KindInfo& info : KINDS) {
        if (Menu::item(tr(info.name), nullptr, motion.kind == info.kind) && motion.kind != info.kind) {
            // Açık sayfanın ilk hareketi: model kuruluysa derinlik yapay zekâyla çıkarılır.
            if (motion.kind == Kdata::PageMotionKind::NONE && pageIndex == pages.activeIndex && !LayerAdjustments::usesDepth(state.layers)) state.editors.depthWanted = true;
            motion.kind = info.kind;
            changed = true;
        }
    }
    ImGui::PopItemFlag();
    if (motion.kind == Kdata::PageMotionKind::NONE) {
        Menu::separator();
        if (Menu::drawing()) ImGui::TextDisabled("%s", tr("Fotoğraf, derinliğine göre kamera\noynuyormuş gibi canlanır."));
    } else {
        if (Menu::drawing()) {
            Menu::separator();
            ImGui::Dummy(ImVec2(290.0f, 0.0f));     // kaydırıcılara yer açar
            float strength = motion.strength * 100.0f;
            if (SircaWidgets::propertySlider(tr("Güç"), "##MotionStrength", &strength, 5.0f, 100.0f, "%.0f%%")) {
                motion.strength = strength / 100.0f;
                changed = true;
            }
            changed = SircaWidgets::propertySlider(tr("Süre"), "##MotionDuration", &motion.duration, 2.0f, 60.0f, tr("%.0f sn")) || changed;
        }
        Menu::separator();
        if (Menu::item(tr("Bu sayfadan oynat"))) {
            pages.showRequested = true;
            pages.showFromCurrent = false;
            pages.showFromIndex = pageIndex;
        }
    }
    if (changed) pages.structureModified = true;
}

} // namespace Kui
