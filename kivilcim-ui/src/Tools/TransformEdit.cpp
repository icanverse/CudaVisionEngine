#include "Tools/TransformEdit.h"
#include "Platform/Locale.h"

#include "Data/LayerTree.h"

#include <algorithm>
#include <cmath>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DEGREES = 3.14159265358979f / 180.0f;
constexpr int BORDER_SAMPLES = 16;

} // namespace

Kdata::Layer* TransformEdit::target(Kdata::WorkspaceStateData& state) {
    if (unavailableReason(state) != nullptr) return nullptr;
    return &state.layers.layers[state.layers.activeLayerIndex];
}

const char* TransformEdit::unavailableReason(const Kdata::WorkspaceStateData& state) {
    const Kdata::LayerData& layers = state.layers;
    if (!layers.hasActiveLayer()) return tr("Dönüştürmek için bir katman seçin.");
    const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    if (layer.isBackground) return tr("Arka plan dönüştürülemez. Önce kopyasını yeni katmana alın (Ctrl+J).");
    if (!Kdata::LayerTree::canTransform(layer)) return tr("Bu katman türü dönüştürülemez; piksel, metin ya da grup seçin.");
    if (layer.isLocked) return tr("Katman kilitli.");
    if (state.transformEdit.layerId == layer.id && !state.transformEdit.hasBounds) return tr("Katman boş.");
    return state.transformEdit.layerId == layer.id ? nullptr : tr("Katman ölçülüyor...");
}

float TransformEdit::aspect(const Kdata::WorkspaceStateData& state) {
    return static_cast<float>(std::max(state.project.projectWidth, 1)) / static_cast<float>(std::max(state.project.projectHeight, 1));
}

TransformEdit::Box TransformEdit::contentBox(const Kdata::WorkspaceStateData& state) {
    const Kdata::TransformEditData& edit = state.transformEdit;
    if (!edit.hasBounds) return {};
    return {edit.left, edit.top, edit.right, edit.bottom};
}

TransformEdit::Box TransformEdit::shapeBox(const Kdata::WorkspaceStateData& state, const Kdata::Transform& transform) {
    const Box content = contentBox(state);
    if (!transform.isWarped()) return content;
    Kdata::Transform warpOnly;
    warpOnly.warp = transform.warp;
    Kutil::TransformChain chain(aspect(state));
    chain.add(warpOnly);
    Box box{1.0e30f, 1.0e30f, -1.0e30f, -1.0e30f};
    for (int row = 0; row <= BORDER_SAMPLES; ++row) {
        for (int column = 0; column <= BORDER_SAMPLES; ++column) {
            const Kutil::RoiPoint point = chain.map({content.left + content.width() * column / BORDER_SAMPLES,
                                                     content.top + content.height() * row / BORDER_SAMPLES});
            box.left = std::min(box.left, point.x);
            box.top = std::min(box.top, point.y);
            box.right = std::max(box.right, point.x);
            box.bottom = std::max(box.bottom, point.y);
        }
    }
    return box;
}

Kutil::RoiPoint TransformEdit::affineMap(const Kdata::Transform& t, const Kutil::RoiPoint& point, float aspect) {
    const float c = std::cos(t.rotation * DEGREES), s = std::sin(t.rotation * DEGREES);
    const float x = (point.x - t.pivotX) * aspect * t.scaleX, y = (point.y - t.pivotY) * t.scaleY;
    return {t.pivotX + t.posX + (c * x - s * y) / aspect, t.pivotY + t.posY + s * x + c * y};
}

Kutil::RoiPoint TransformEdit::affineUnmap(const Kdata::Transform& t, const Kutil::RoiPoint& point, float aspect) {
    const float c = std::cos(t.rotation * DEGREES), s = std::sin(t.rotation * DEGREES);
    const float x = (point.x - t.pivotX - t.posX) * aspect, y = point.y - t.pivotY - t.posY;
    const auto safe = [](float scale) { return std::fabs(scale) > 1.0e-4f ? scale : 1.0e-4f; };
    return {t.pivotX + (c * x + s * y) / safe(t.scaleX) / aspect, t.pivotY + (-s * x + c * y) / safe(t.scaleY)};
}

bool TransformEdit::isAffineIdentity(const Kdata::Transform& t) {
    return t.scaleX == 1.0f && t.scaleY == 1.0f && t.rotation == 0.0f;
}

void TransformEdit::centerPivot(const Kdata::WorkspaceStateData& state, Kdata::Transform& transform) {
    if (!isAffineIdentity(transform)) return;
    const Kutil::RoiPoint center = shapeBox(state, transform).center();
    transform.pivotX = center.x;
    transform.pivotY = center.y;
}

void TransformEdit::setAround(Kdata::Transform& transform, const Kutil::RoiPoint& local, float scaleX, float scaleY,
                              float rotation, float aspect) {
    const Kutil::RoiPoint before = affineMap(transform, local, aspect);
    transform.scaleX = scaleX;
    transform.scaleY = scaleY;
    transform.rotation = std::remainder(rotation, 360.0f);
    const Kutil::RoiPoint after = affineMap(transform, local, aspect);
    transform.posX += before.x - after.x;
    transform.posY += before.y - after.y;
}

void TransformEdit::flip(Kdata::WorkspaceStateData& state, bool horizontal) {
    Kdata::Layer* layer = target(state);
    if (layer == nullptr) return;
    Kdata::Transform& t = layer->transform;
    centerPivot(state, t);
    // Tuvalin eksenine göre: döndürülmüş katmanda açı da ters döner.
    setAround(t, shapeBox(state, t).center(), horizontal ? -t.scaleX : t.scaleX, horizontal ? t.scaleY : -t.scaleY, -t.rotation, aspect(state));
}

void TransformEdit::rotateBy(Kdata::WorkspaceStateData& state, float degrees) {
    Kdata::Layer* layer = target(state);
    if (layer == nullptr) return;
    Kdata::Transform& t = layer->transform;
    centerPivot(state, t);
    setAround(t, shapeBox(state, t).center(), t.scaleX, t.scaleY, t.rotation + degrees, aspect(state));
}

void TransformEdit::reset(Kdata::WorkspaceStateData& state) {
    if (Kdata::Layer* layer = target(state)) layer->transform = {};
}

void TransformEdit::ensureWarp(const Kdata::WorkspaceStateData& state, Kdata::Transform& transform) {
    if (transform.warp.active) return;
    const Box box = contentBox(state);
    transform.warp.reset(box.left, box.top, box.right, box.bottom);
    transform.warp.active = true;
}

void TransformEdit::applyWarpPreset(Kdata::WorkspaceStateData& state, int index, float amount) {
    Kdata::Layer* layer = target(state);
    if (layer == nullptr) return;
    const Box box = contentBox(state);
    layer->transform.warp.reset(box.left, box.top, box.right, box.bottom);
    Kdata::Transform::applyPreset(layer->transform.warp, preset(index).preset, amount, aspect(state));
}

void TransformEdit::removeWarp(Kdata::WorkspaceStateData& state) {
    if (Kdata::Layer* layer = target(state)) layer->transform.warp = {};
}

const TransformEdit::PresetInfo& TransformEdit::preset(int index) {
    static const PresetInfo presets[PRESET_COUNT] = {
        {"Yay", Kutil::WarpPreset::ARC}, {"Kemer", Kutil::WarpPreset::ARCH}, {"Dalga", Kutil::WarpPreset::WAVE},
        {"Şişkin", Kutil::WarpPreset::BULGE}, {"Büzük", Kutil::WarpPreset::PINCH}, {"Bayrak", Kutil::WarpPreset::FLAG},
        {"Burgu", Kutil::WarpPreset::TWIST}};
    return presets[std::clamp(index, 0, PRESET_COUNT - 1)];
}

} // namespace Kui
