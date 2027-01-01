#include "Tools/GradientTool.h"

#include "Processing/MaskOperations.h"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cmath>

namespace Kui {

namespace {

constexpr float HANDLE_RADIUS = 12.0f;
constexpr float LINE_GRAB = 7.0f;
constexpr float DRAG_THRESHOLD = 4.0f;
constexpr int ON_LINE = 2;

ImVec2 screenOf(const Kutil::CanvasTransform& transform, const Kutil::RoiPoint& point) {
    const Kutil::RoiPoint screen = transform.normalizedToScreen(point);
    return {screen.x, screen.y};
}

// Shift: 45 derecenin katları (piksel uzayında).
Kutil::RoiPoint straightened(const Kutil::RoiPoint& from, const Kutil::RoiPoint& to, const Kutil::CanvasTransform& transform) {
    const float width = std::max(transform.imageWidth(), 1.0f), height = std::max(transform.imageHeight(), 1.0f);
    const float dx = (to.x - from.x) * width, dy = (to.y - from.y) * height;
    constexpr float STEP = 0.785398163f;
    const float angle = std::round(std::atan2(dy, dx) / STEP) * STEP;
    const float length = dx * std::cos(angle) + dy * std::sin(angle);
    return {from.x + length * std::cos(angle) / width, from.y + length * std::sin(angle) / height};
}

} // namespace

bool GradientTool::paintsMask(const Kdata::WorkspaceStateData& state) {
    return MaskOperations::editing(state.layers);
}

Kdata::Layer* GradientTool::selected(Kdata::WorkspaceStateData& state) {
    if (!state.layers.hasActiveLayer()) return nullptr;
    Kdata::Layer& layer = state.layers.layers[state.layers.activeLayerIndex];
    const bool gradient = layer.type == Kdata::LayerType::SHAPE && layer.shape.type == Kdata::ShapeType::GRADIENT &&
                          layer.shape.points.size() >= 2;
    return gradient ? &layer : nullptr;
}

Kdata::GradientStyle& GradientTool::style(Kdata::WorkspaceStateData& state) {
    Kdata::Layer* layer = state.gradientEdit.newLayer ? nullptr : selected(state);
    return layer != nullptr ? layer->shape.gradient : state.tools.gradientCtx.style;
}

void GradientTool::changed(Kdata::WorkspaceStateData& state) {
    state.tools.gradientCtx.style = style(state);
    state.shapeEdit.historyHoldFrame = ImGui::GetFrameCount();
}

int GradientTool::hitHandle(const Kdata::Layer& layer, const Kutil::CanvasTransform& transform, const ImVec2& mouse) {
    const ImVec2 a = screenOf(transform, layer.shape.points[0]), b = screenOf(transform, layer.shape.points[1]);
    const float toEnd = std::hypot(mouse.x - b.x, mouse.y - b.y), toStart = std::hypot(mouse.x - a.x, mouse.y - a.y);
    if (std::min(toStart, toEnd) <= HANDLE_RADIUS) return toEnd <= toStart ? 1 : 0;
    const float dx = b.x - a.x, dy = b.y - a.y;
    const float t = std::clamp(((mouse.x - a.x) * dx + (mouse.y - a.y) * dy) / std::max(dx * dx + dy * dy, 1e-3f), 0.0f, 1.0f);
    return std::hypot(mouse.x - a.x - dx * t, mouse.y - a.y - dy * t) <= LINE_GRAB ? ON_LINE : -1;
}

void GradientTool::update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                          bool hovered, bool activated, bool active, bool released) {
    if (state.tools.activeCanvasTool != Kdata::CanvasTool::GRADIENT) {
        drag = Drag::NONE;
        state.gradientEdit.newLayer = false;
        return;
    }
    const ImGuiIO& io = ImGui::GetIO();
    const bool mask = paintsMask(state);
    Kdata::Layer* layer = mask || state.gradientEdit.newLayer ? nullptr : selected(state);
    const int under = layer != nullptr && !layer->isLocked ? hitHandle(*layer, transform, io.MousePos) : -1;
    const Kutil::RoiPoint point = transform.screenToNormalized({io.MousePos.x, io.MousePos.y});

    if (activated && !(layer != nullptr && layer->isLocked)) {
        drag = under == 0 ? Drag::START : under == 1 ? Drag::END : under == ON_LINE ? Drag::LINE : Drag::CREATE;
        moved = false;
        pressed = io.MousePos;
        from = point;
        line[0] = line[1] = point;
        if (layer != nullptr) {
            origin[0] = layer->shape.points[0];
            origin[1] = layer->shape.points[1];
        }
    }
    if (drag != Drag::NONE && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        if (layer != nullptr) {
            layer->shape.points[0] = origin[0];
            layer->shape.points[1] = origin[1];
        }
        drag = Drag::NONE;
    }

    if (drag != Drag::NONE) {
        if (std::hypot(io.MousePos.x - pressed.x, io.MousePos.y - pressed.y) > DRAG_THRESHOLD) moved = true;
        if (active && moved) {
            const Kutil::RoiPoint shift{point.x - from.x, point.y - from.y};
            line[1] = io.KeyShift ? straightened(from, point, transform) : point;
            if (layer != nullptr) {
                std::vector<Kutil::RoiPoint>& points = layer->shape.points;
                if (drag == Drag::CREATE) {
                    points[0] = line[0];
                    points[1] = line[1];
                } else if (drag == Drag::LINE) {
                    for (int i = 0; i < 2; ++i) points[i] = {origin[i].x + shift.x, origin[i].y + shift.y};
                } else {
                    const int end = drag == Drag::END ? 1 : 0;
                    const Kutil::RoiPoint target{origin[end].x + shift.x, origin[end].y + shift.y};
                    points[end] = io.KeyShift ? straightened(origin[1 - end], target, transform) : target;
                }
            }
        }
        if (released || !active) {
            if (drag == Drag::CREATE && moved && mask) {
                state.gradientEdit.maskRequested = true;
                state.gradientEdit.maskStart = line[0];
                state.gradientEdit.maskEnd = line[1];
            } else if (drag == Drag::CREATE && moved && layer == nullptr && state.tools.lastFiredAction == Kdata::InstantAction::NONE) {
                Kdata::ShapeContent content;
                content.type = Kdata::ShapeType::GRADIENT;
                content.points = {line[0], line[1]};
                content.gradient = state.tools.gradientCtx.style;
                state.shapeEdit.pending = std::move(content);
                state.tools.lastFiredAction = Kdata::InstantAction::LAYER_ADD_SHAPE;
                state.gradientEdit.newLayer = false;
            }
            drag = Drag::NONE;
        }
    }
    if (hovered) ImGui::SetMouseCursor(drag == Drag::LINE || (drag == Drag::NONE && under == ON_LINE) ? ImGuiMouseCursor_ResizeAll
                                       : under >= 0 ? ImGuiMouseCursor_Hand : ImGuiMouseCursor_Arrow);
}

void GradientTool::draw(ImDrawList* drawList, const Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) const {
    if (state.tools.activeCanvasTool != Kdata::CanvasTool::GRADIENT) return;
    auto& editable = const_cast<Kdata::WorkspaceStateData&>(state);
    const bool mask = paintsMask(state);
    const Kdata::Layer* layer = mask || state.gradientEdit.newLayer ? nullptr : selected(editable);
    const bool drawing = drag == Drag::CREATE && moved && layer == nullptr;
    if (layer == nullptr && !drawing) return;

    const Kutil::RoiPoint start = drawing ? line[0] : layer->shape.points[0], end = drawing ? line[1] : layer->shape.points[1];
    const ImVec2 a = screenOf(transform, start), b = screenOf(transform, end);
    const Kutil::GradientKind kind = mask ? state.tools.gradientCtx.maskKind : layer != nullptr ? layer->shape.gradient.kind : state.tools.gradientCtx.style.kind;
    const ThemePalette& palette = SircaTheme::palette();
    if (kind == Kutil::GradientKind::RADIAL) {
        const float radius = std::hypot(b.x - a.x, b.y - a.y);
        drawList->AddCircle(a, radius, IM_COL32(0, 0, 0, 90), 0, 3.0f);
        drawList->AddCircle(a, radius, IM_COL32(255, 255, 255, 170), 0, 1.2f);
    }
    drawList->AddLine(a, b, IM_COL32(0, 0, 0, 120), 4.0f);
    drawList->AddLine(a, b, SircaTheme::u32(palette.accent), 2.0f);
    const auto handle = [&](const ImVec2& at, float t) {
        float color[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (mask) {
            const float value = (t < 0.5f) != state.tools.gradientCtx.maskReversed ? 1.0f : 0.0f;
            color[0] = color[1] = color[2] = value;
        } else {
            (layer != nullptr ? layer->shape.gradient : state.tools.gradientCtx.style).sample(t, color);
        }
        drawList->AddCircleFilled(at, 8.0f, IM_COL32(0, 0, 0, 120));
        drawList->AddCircleFilled(at, 7.0f, IM_COL32_WHITE);
        drawList->AddCircleFilled(at, 5.0f, ImGui::ColorConvertFloat4ToU32(ImVec4(color[0], color[1], color[2], 1.0f)));
    };
    handle(a, 0.0f);
    handle(b, 1.0f);
}

} // namespace Kui
