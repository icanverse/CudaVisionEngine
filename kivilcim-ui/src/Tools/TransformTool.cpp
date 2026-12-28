#include "Tools/TransformTool.h"

#include "Data/LayerTree.h"
#include "Platform/Locale.h"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace Kui {

namespace {

constexpr float HANDLE_HIT_PIXELS = 10.0f;
constexpr float HANDLE_SIZE = 9.0f;
constexpr float MIN_EDGE_PIXELS = 34.0f;      // kenar bundan kısaysa orta tutamağı gizlenir (köşelerle çakışmasın)
constexpr float MIN_SCALE = 0.005f;
constexpr float ROTATION_SNAP = 15.0f;
constexpr float RADIANS_TO_DEGREES = 180.0f / 3.14159265358979f;
constexpr int CURVE_SAMPLES = 24;

ImVec2 toImVec(const Kutil::RoiPoint& point) { return {point.x, point.y}; }

float limitScale(float value) {
    return std::fabs(value) >= MIN_SCALE ? value : std::copysign(MIN_SCALE, value);
}

// Nokta (dışbükey ya da değil) çokgenin içinde mi: çift-tek kuralı.
bool insidePolygon(const std::vector<ImVec2>& points, const ImVec2& p) {
    bool inside = false;
    for (std::size_t i = 0, j = points.size() - 1; i < points.size(); j = i++) {
        if ((points[i].y > p.y) == (points[j].y > p.y)) continue;
        if (p.x < (points[j].x - points[i].x) * (p.y - points[i].y) / (points[j].y - points[i].y) + points[i].x) inside = !inside;
    }
    return inside;
}

// Orta tutamak (tek numara) yalnızca kendi kenarı yeterince uzunsa kullanılır.
template <typename Screen>
bool showsHandle(const Screen& screenHandle, int handle) {
    if (handle % 2 == 0) return true;
    const ImVec2 a = screenHandle(handle - 1), b = screenHandle((handle + 1) % 8);
    return std::hypot(b.x - a.x, b.y - a.y) >= MIN_EDGE_PIXELS;
}

void bernstein(float t, float w[4]) {
    const float s = 1.0f - t;
    w[0] = s * s * s;
    w[1] = 3.0f * s * s * t;
    w[2] = 3.0f * s * t * t;
    w[3] = t * t * t;
}

} // namespace

Kutil::TransformChain TransformTool::parentChain(const Kdata::WorkspaceStateData& state) {
    return Kdata::LayerTree::transformChain(state.layers, state.layers.activeLayerIndex, TransformEdit::aspect(state), false);
}

Kutil::RoiPoint TransformTool::handlePoint(const TransformEdit::Box& box, int handle) {
    static constexpr float POSITIONS[8][2] = {{0, 0}, {0.5f, 0}, {1, 0}, {1, 0.5f}, {1, 1}, {0.5f, 1}, {0, 1}, {0, 0.5f}};
    return {box.left + box.width() * POSITIONS[handle][0], box.top + box.height() * POSITIONS[handle][1]};
}

TransformTool::Hit TransformTool::hitTest(const Kdata::WorkspaceStateData& state, const Kdata::Transform& t,
                                          const Kutil::CanvasTransform& transform, const ImVec2& mouse) const {
    const float aspect = TransformEdit::aspect(state);
    const Kutil::TransformChain parents = parentChain(state);
    const auto screen = [&](const Kutil::RoiPoint& local) {
        return toImVec(transform.normalizedToScreen(parents.map(TransformEdit::affineMap(t, local, aspect))));
    };
    int best = -1;
    float bestDistance = HANDLE_HIT_PIXELS;
    const auto consider = [&](int handle, const ImVec2& point) {
        const float distance = std::hypot(mouse.x - point.x, mouse.y - point.y);
        if (distance <= bestDistance) {
            bestDistance = distance;
            best = handle;
        }
    };

    if (state.transformEdit.warpMode) {
        Kdata::Transform warped = t;
        TransformEdit::ensureWarp(state, warped);
        for (int i = 0; i < 16; ++i) consider(i, screen(warped.warp.points[i]));
        if (best >= 0) return {Drag::WARP_POINT, best};
        const Kutil::RoiPoint local = [&] {
            Kutil::TransformChain chain = Kdata::LayerTree::transformChain(state.layers, state.layers.activeLayerIndex, aspect);
            return chain.unmap(transform.screenToNormalized({mouse.x, mouse.y}));
        }();
        const Kutil::WarpMesh& warp = warped.warp;
        const bool inside = local.x >= warp.left && local.x <= warp.right && local.y >= warp.top && local.y <= warp.bottom;
        return {inside ? Drag::WARP_SURFACE : Drag::NONE, -1};
    }

    const TransformEdit::Box box = TransformEdit::shapeBox(state, t);
    // Köşeler kenarlardan önce gelir (küçük kutuda da oranlı ölçek yakalansın).
    const auto screenHandle = [&](int handle) { return screen(handlePoint(box, handle)); };
    for (int handle = 1; handle < 8; handle += 2) {
        if (showsHandle(screenHandle, handle)) consider(handle, screenHandle(handle));
    }
    for (int handle = 0; handle < 8; handle += 2) consider(handle, screenHandle(handle));
    std::vector<ImVec2> outline;
    for (int side = 0; side < 4; ++side) {
        const Kutil::RoiPoint a = handlePoint(box, side * 2), b = handlePoint(box, (side * 2 + 2) % 8);
        for (int i = 0; i < CURVE_SAMPLES; ++i) {
            const float f = static_cast<float>(i) / CURVE_SAMPLES;
            outline.push_back(screen({a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f}));
        }
    }
    const bool inside = insidePolygon(outline, mouse);
    if (best >= 0) {
        // Çok küçük kutuda iç bölge tutamakların altında kalmasın.
        const ImVec2 a = screen(handlePoint(box, 0)), b = screen(handlePoint(box, 4));
        if (!(inside && std::hypot(b.x - a.x, b.y - a.y) < 4.0f * HANDLE_HIT_PIXELS)) return {Drag::SCALE, best};
    }
    return {inside ? Drag::MOVE : Drag::ROTATE, -1};
}

void TransformTool::applyDrag(Kdata::WorkspaceStateData& state, Kdata::Transform& t, const Kutil::RoiPoint& point) const {
    const float aspect = TransformEdit::aspect(state);
    const ImGuiIO& io = ImGui::GetIO();
    t = dragStart;
    float dx = point.x - dragPoint.x, dy = point.y - dragPoint.y;   // grup uzayında

    switch (drag) {
        case Drag::MOVE: {
            if (io.KeyShift) {
                if (std::fabs(dx * aspect) >= std::fabs(dy)) dy = 0.0f;
                else dx = 0.0f;
            }
            // Tam proje pikseline oturur: ölçeklenmemiş katman bulanıklaşmaz.
            const float width = static_cast<float>(std::max(state.project.projectWidth, 1));
            const float height = static_cast<float>(std::max(state.project.projectHeight, 1));
            t.posX = std::round((dragStart.posX + dx) * width) / width;
            t.posY = std::round((dragStart.posY + dy) * height) / height;
            break;
        }

        case Drag::SCALE: {
            const Kutil::RoiPoint handle = handlePoint(dragBox, dragHandle);
            const Kutil::RoiPoint anchor = io.KeyAlt ? dragBox.center() : handlePoint(dragBox, (dragHandle + 4) % 8);
            // Farenin katmanın döndürülmüş eksenlerindeki yeri; tutamak fareyle aynı mesafeyi korur.
            const Kutil::RoiPoint start = TransformEdit::affineMap(dragStart, handle, aspect);
            const Kutil::RoiPoint fixed = TransformEdit::affineMap(dragStart, anchor, aspect);
            const float angle = dragStart.rotation / RADIANS_TO_DEGREES;
            const float c = std::cos(angle), s = std::sin(angle);
            const auto toAxes = [&](float x, float y) { return Kutil::RoiPoint{c * x * aspect + s * y, -s * x * aspect + c * y}; };
            const Kutil::RoiPoint before = toAxes(start.x - fixed.x, start.y - fixed.y);
            const Kutil::RoiPoint after = toAxes(start.x + dx - fixed.x, start.y + dy - fixed.y);
            const bool corner = dragHandle % 2 == 0;
            float factorX = 1.0f, factorY = 1.0f;
            if (corner && state.transformEdit.keepAspect != io.KeyShift) {
                const float length = before.x * before.x + before.y * before.y;
                factorX = factorY = length > 1.0e-12f ? (before.x * after.x + before.y * after.y) / length : 1.0f;
            } else {
                if (std::fabs(before.x) > 1.0e-6f) factorX = after.x / before.x;
                if (std::fabs(before.y) > 1.0e-6f) factorY = after.y / before.y;
                if (dragHandle == 1 || dragHandle == 5) factorX = 1.0f;
                if (dragHandle == 3 || dragHandle == 7) factorY = 1.0f;
            }
            TransformEdit::setAround(t, anchor, limitScale(dragStart.scaleX * factorX), limitScale(dragStart.scaleY * factorY),
                                     dragStart.rotation, aspect);
            break;
        }

        case Drag::ROTATE: {
            const Kutil::RoiPoint center = TransformEdit::affineMap(dragStart, dragBox.center(), aspect);
            const float from = std::atan2(dragPoint.y - center.y, (dragPoint.x - center.x) * aspect);
            const float to = std::atan2(point.y - center.y, (point.x - center.x) * aspect);
            float rotation = dragStart.rotation + (to - from) * RADIANS_TO_DEGREES;
            rotation = io.KeyShift ? std::round(rotation / ROTATION_SNAP) * ROTATION_SNAP : std::round(rotation * 10.0f) / 10.0f;
            TransformEdit::setAround(t, dragBox.center(), dragStart.scaleX, dragStart.scaleY, rotation, aspect);
            break;
        }

        case Drag::WARP_POINT:
        case Drag::WARP_SURFACE: {
            TransformEdit::ensureWarp(state, t);
            const Kutil::RoiPoint from = TransformEdit::affineUnmap(dragStart, dragPoint, aspect);
            const Kutil::RoiPoint to = TransformEdit::affineUnmap(dragStart, point, aspect);
            const float moveX = to.x - from.x, moveY = to.y - from.y;
            if (drag == Drag::WARP_POINT) {
                const int column = dragHandle % 4, row = dragHandle / 4;
                const bool corner = (column == 0 || column == 3) && (row == 0 || row == 3);
                for (int i = 0; i < 16; ++i) {
                    // Köşe, kendi çeyreğindeki teğet noktalarını da taşır.
                    const bool same = corner && !io.KeyAlt && (i % 4 < 2) == (column < 2) && (i / 4 < 2) == (row < 2);
                    if (i != dragHandle && !same) continue;
                    t.warp.points[i].x += moveX;
                    t.warp.points[i].y += moveY;
                }
            } else {
                // Tutulan yüzey noktası tam fareyi izler: ağırlıklar kareleri toplamına bölünür.
                float wu[4], wv[4], total = 0.0f;
                bernstein(dragWarpUv.x, wu);
                bernstein(dragWarpUv.y, wv);
                for (int i = 0; i < 16; ++i) total += wu[i % 4] * wv[i / 4] * wu[i % 4] * wv[i / 4];
                for (int i = 0; i < 16; ++i) {
                    const float weight = wu[i % 4] * wv[i / 4] / std::max(total, 1.0e-6f);
                    t.warp.points[i].x += moveX * weight;
                    t.warp.points[i].y += moveY * weight;
                }
            }
            state.transformEdit.warpPreset = -1;
            break;
        }

        default:
            break;
    }
}

void TransformTool::finish(Kdata::WorkspaceStateData& state) {
    layerId = -1;
    drag = Drag::NONE;
    state.transformEdit.warpMode = false;
    state.tools.activeCanvasTool = Kdata::CanvasTool::NONE;
}

void TransformTool::update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                           bool canvasHovered, bool canvasActivated, bool canvasActive) {
    if (state.tools.activeCanvasTool != Kdata::CanvasTool::TRANSFORM) {
        layerId = -1;
        drag = Drag::NONE;
        return;
    }

    Kdata::Layer* layer = TransformEdit::target(state);
    if (layer != nullptr && layer->id != layerId) {
        layerId = layer->id;
        original = layer->transform;
        drag = Drag::NONE;
        state.transformEdit.warpPreset = -1;
    }

    const bool typing = ImGui::GetIO().WantTextInput;
    if (state.tools.lastFiredAction == Kdata::InstantAction::ACCEPT_ACTION ||
        (!typing && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)))) {
        state.tools.lastFiredAction = Kdata::InstantAction::NONE;
        finish(state);
        return;
    }
    if (state.tools.lastFiredAction == Kdata::InstantAction::CANCEL_ACTION || (!typing && ImGui::IsKeyPressed(ImGuiKey_Escape, false))) {
        state.tools.lastFiredAction = Kdata::InstantAction::NONE;
        const int index = Kdata::LayerTree::indexOf(state.layers, layerId);
        if (index >= 0) state.layers.layers[index].transform = original;
        finish(state);
        return;
    }
    if (layer == nullptr) {
        drag = Drag::NONE;
        return;
    }

    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const Kutil::TransformChain parents = parentChain(state);
    const Kutil::RoiPoint point = parents.unmap(transform.screenToNormalized({mouse.x, mouse.y}));

    if (canvasActivated) {
        const Hit hit = hitTest(state, layer->transform, transform, mouse);
        drag = hit.drag;
        dragHandle = hit.handle;
        dragStart = layer->transform;
        TransformEdit::centerPivot(state, dragStart);
        dragBox = TransformEdit::shapeBox(state, dragStart);
        dragPoint = point;
        if (drag == Drag::WARP_SURFACE) {
            Kdata::Transform warped = dragStart;
            TransformEdit::ensureWarp(state, warped);
            const Kutil::RoiPoint local = Kdata::LayerTree::transformChain(state.layers, state.layers.activeLayerIndex, TransformEdit::aspect(state))
                                              .unmap(transform.screenToNormalized({mouse.x, mouse.y}));
            dragWarpUv = {std::clamp((local.x - warped.warp.left) / (warped.warp.right - warped.warp.left), 0.0f, 1.0f),
                          std::clamp((local.y - warped.warp.top) / (warped.warp.bottom - warped.warp.top), 0.0f, 1.0f)};
        }
    }
    if (!canvasActive) {
        drag = Drag::NONE;
    } else if (drag != Drag::NONE && (point.x != dragPoint.x || point.y != dragPoint.y)) {
        applyDrag(state, layer->transform, point);
    }

    if (!canvasHovered && drag == Drag::NONE) return;
    const Hit hit = drag != Drag::NONE ? Hit{drag, dragHandle} : hitTest(state, layer->transform, transform, mouse);
    ImGuiMouseCursor cursor = ImGuiMouseCursor_Arrow;
    if (hit.drag == Drag::MOVE) cursor = ImGuiMouseCursor_ResizeAll;
    if (hit.drag == Drag::ROTATE || hit.drag == Drag::WARP_POINT || hit.drag == Drag::WARP_SURFACE) cursor = ImGuiMouseCursor_Hand;
    if (hit.drag == Drag::SCALE) {
        // Tutamağın ekrandaki yönüne göre (katman ve görünüm döndürülmüş olabilir)
        const float aspect = TransformEdit::aspect(state);
        const TransformEdit::Box box = TransformEdit::shapeBox(state, layer->transform);
        const auto screen = [&](const Kutil::RoiPoint& local) {
            return transform.normalizedToScreen(parents.map(TransformEdit::affineMap(layer->transform, local, aspect)));
        };
        const Kutil::RoiPoint a = screen(handlePoint(box, hit.handle)), b = screen(handlePoint(box, (hit.handle + 4) % 8));
        const float angle = std::atan2(a.y - b.y, a.x - b.x) * RADIANS_TO_DEGREES;
        const int sector = (static_cast<int>(std::lround(angle / 45.0f)) + 8) % 4;
        static constexpr ImGuiMouseCursor CURSORS[4] = {ImGuiMouseCursor_ResizeEW, ImGuiMouseCursor_ResizeNWSE, ImGuiMouseCursor_ResizeNS,
                                                        ImGuiMouseCursor_ResizeNESW};
        cursor = CURSORS[sector];
    }
    ImGui::SetMouseCursor(cursor);
}

void TransformTool::draw(ImDrawList* drawList, Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) const {
    if (drawList == nullptr || state.tools.activeCanvasTool != Kdata::CanvasTool::TRANSFORM) return;
    const Kdata::Layer* layer = TransformEdit::target(state);
    if (layer == nullptr) return;

    const ThemePalette& palette = SircaTheme::palette();
    const ImU32 accent = SircaTheme::u32(palette.accent);
    const ImU32 white = IM_COL32(255, 255, 255, 255);
    const float aspect = TransformEdit::aspect(state);
    const Kutil::TransformChain parents = parentChain(state);
    const Kdata::Transform& t = layer->transform;
    const auto screen = [&](const Kutil::RoiPoint& local) {
        return toImVec(transform.normalizedToScreen(parents.map(TransformEdit::affineMap(t, local, aspect))));
    };
    const auto stroke = [&](const std::vector<ImVec2>& points, ImU32 color, float thickness, bool closed) {
        drawList->AddPolyline(points.data(), static_cast<int>(points.size()), IM_COL32(0, 0, 0, 120), closed ? ImDrawFlags_Closed : 0, thickness + 1.6f);
        drawList->AddPolyline(points.data(), static_cast<int>(points.size()), color, closed ? ImDrawFlags_Closed : 0, thickness);
    };

    if (state.transformEdit.warpMode) {
        Kdata::Transform warped = t;
        TransformEdit::ensureWarp(state, warped);
        const Kutil::WarpMesh& warp = warped.warp;
        // Yüzeyin üçte birlik eğrileri
        for (int line = 0; line < 4; ++line) {
            for (int axis = 0; axis < 2; ++axis) {
                std::vector<ImVec2> points;
                for (int i = 0; i <= CURVE_SAMPLES; ++i) {
                    const float along = static_cast<float>(i) / CURVE_SAMPLES, fixed = line / 3.0f;
                    float wu[4], wv[4];
                    bernstein(axis == 0 ? along : fixed, wu);
                    bernstein(axis == 0 ? fixed : along, wv);
                    Kutil::RoiPoint p;
                    for (int k = 0; k < 16; ++k) {
                        p.x += warp.points[k].x * wu[k % 4] * wv[k / 4];
                        p.y += warp.points[k].y * wu[k % 4] * wv[k / 4];
                    }
                    points.push_back(screen(p));
                }
                const bool border = line == 0 || line == 3;
                stroke(points, border ? accent : SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.55f)), border ? 1.5f : 1.0f, false);
            }
        }
        // Köşelerin teğet kolları
        static constexpr int ARMS[8][2] = {{0, 1}, {0, 4}, {3, 2}, {3, 7}, {12, 13}, {12, 8}, {15, 14}, {15, 11}};
        for (const auto& arm : ARMS) {
            drawList->AddLine(screen(warp.points[arm[0]]), screen(warp.points[arm[1]]), IM_COL32(255, 255, 255, 130), 1.0f);
        }
        for (int i = 0; i < 16; ++i) {
            const ImVec2 p = screen(warp.points[i]);
            const bool corner = (i % 4 == 0 || i % 4 == 3) && (i / 4 == 0 || i / 4 == 3);
            const bool lit = drag == Drag::WARP_POINT && dragHandle == i;
            drawList->AddCircleFilled(p, corner ? 5.5f : 4.0f, lit ? accent : white);
            drawList->AddCircle(p, corner ? 5.5f : 4.0f, accent, 0, 1.5f);
        }
        return;
    }

    const TransformEdit::Box box = TransformEdit::shapeBox(state, t);
    std::vector<ImVec2> outline;
    for (int side = 0; side < 4; ++side) {
        const Kutil::RoiPoint a = handlePoint(box, side * 2), b = handlePoint(box, (side * 2 + 2) % 8);
        const int samples = parents.isAffine() ? 1 : CURVE_SAMPLES;
        for (int i = 0; i < samples; ++i) {
            const float f = static_cast<float>(i) / samples;
            outline.push_back(screen({a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f}));
        }
    }
    stroke(outline, white, 1.4f, true);
    const float half = HANDLE_SIZE * 0.5f;
    const auto screenHandle = [&](int handle) { return screen(handlePoint(box, handle)); };
    for (int handle = 0; handle < 8; ++handle) {
        if (!showsHandle(screenHandle, handle)) continue;
        const ImVec2 p = screenHandle(handle);
        const bool lit = drag == Drag::SCALE && dragHandle == handle;
        drawList->AddRectFilled(ImVec2(p.x - half, p.y - half), ImVec2(p.x + half, p.y + half), lit ? accent : white, 2.0f);
        drawList->AddRect(ImVec2(p.x - half, p.y - half), ImVec2(p.x + half, p.y + half), accent, 2.0f, 0, 1.5f);
    }
    if (showsHandle(screenHandle, 1) && showsHandle(screenHandle, 3)) {
        const ImVec2 center = screen(box.center());
        drawList->AddCircle(center, 4.0f, IM_COL32(0, 0, 0, 140), 0, 3.0f);
        drawList->AddCircle(center, 4.0f, white, 0, 1.4f);
    }

    // Sürüklerken değerler farenin yanında
    if (drag == Drag::NONE) return;
    char label[64];
    if (drag == Drag::ROTATE) std::snprintf(label, sizeof(label), "%.1f°", t.rotation);
    else if (drag == Drag::SCALE) std::snprintf(label, sizeof(label), Kcore::tr("%%%.1f × %%%.1f"), t.scaleX * 100.0f, t.scaleY * 100.0f);
    else std::snprintf(label, sizeof(label), "%+d, %+d px", static_cast<int>(std::lround((t.posX - original.posX) * transform.imageWidth())),
                       static_cast<int>(std::lround((t.posY - original.posY) * transform.imageHeight())));
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const ImVec2 size = ImGui::CalcTextSize(label);
    const ImVec2 min(mouse.x + 16.0f, mouse.y + 18.0f);
    drawList->AddRectFilled(min, ImVec2(min.x + size.x + 16.0f, min.y + size.y + 6.0f), IM_COL32(0, 0, 0, 170), 6.0f);
    drawList->AddText(ImVec2(min.x + 8.0f, min.y + 3.0f), IM_COL32(255, 255, 255, 240), label);
}

} // namespace Kui
