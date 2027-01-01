#include "Tools/ShapeTool.h"

#include "Data/LayerTree.h"
#include "Processing/LayerAdjustments.h"
#include "Shape/ShapeRasterizer.h"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

namespace Kui {

namespace {

constexpr float DRAG_THRESHOLD_PIXELS = 3.0f;
constexpr float HANDLE_HIT_RADIUS = 9.0f;
constexpr float BODY_GRAB = 6.0f;               // ince çizgi de tutulabilsin (ekran pikseli)
constexpr float CLOSE_RADIUS = 11.0f;           // yolun başlangıcına bu kadar yakın tıklamak kapatır
constexpr std::size_t MAX_PATH_POINTS = 2000;

using Kutil::RoiPoint;
using Kutil::ShapeContent;
using Kutil::ShapeType;

Kutil::TransformChain chainOf(const Kdata::WorkspaceStateData& state, int layerId) {
    const float aspect = static_cast<float>(std::max(state.project.projectWidth, 1)) / static_cast<float>(std::max(state.project.projectHeight, 1));
    return Kdata::LayerTree::transformChain(state.layers, Kdata::LayerTree::indexOf(state.layers, layerId), aspect);
}

bool isBox(const ShapeContent& shape) {
    return (shape.type == ShapeType::CIRCLE || shape.type == ShapeType::SQUARE) && shape.points.size() >= 2;
}

float screenDistance(const ImVec2& mouse, const RoiPoint& point) {
    return std::hypot(mouse.x - point.x, mouse.y - point.y);
}

// Çizgi ucunu en yakın 45 derecelik yöne oturtur (piksel uzayında).
RoiPoint snapped(const RoiPoint& from, const RoiPoint& to, float width, float height) {
    const float dx = (to.x - from.x) * width, dy = (to.y - from.y) * height;
    constexpr float STEP = 3.14159265f / 4.0f;
    const float angle = std::round(std::atan2(dy, dx) / STEP) * STEP;
    const float length = dx * std::cos(angle) + dy * std::sin(angle);
    return {from.x + length * std::cos(angle) / width, from.y + length * std::sin(angle) / height};
}

// anchor'dan point'e kutu. ratio > 0: genişlik / yükseklik (piksel) korunur; centered: anchor ortadadır.
void boxFrom(const RoiPoint& anchor, RoiPoint point, float width, float height, float ratio, bool centered, ShapeContent& shape) {
    if (ratio > 0.0f) {
        const float dx = (point.x - anchor.x) * width, dy = (point.y - anchor.y) * height;
        const float side = std::max(std::fabs(dx), std::fabs(dy) * ratio);
        point = {anchor.x + std::copysign(side, dx) / width, anchor.y + std::copysign(side / ratio, dy) / height};
    }
    const RoiPoint start = centered ? RoiPoint{2.0f * anchor.x - point.x, 2.0f * anchor.y - point.y} : anchor;
    shape.points = {{std::min(start.x, point.x), std::min(start.y, point.y)}, {std::max(start.x, point.x), std::max(start.y, point.y)}};
}

// Yeni şeklin çizgi kalınlığı görüntüye göre (1080 pikselde 4).
float suggestedThickness(int shortSide) {
    return std::clamp(std::round(shortSide / 270.0f), 2.0f, 60.0f);
}

} // namespace

// ------------------------------------------------------------------ yardımcılar
Kdata::Layer* ShapeTool::findLayer(Kdata::WorkspaceStateData& state, int layerId) {
    if (layerId < 0) return nullptr;
    for (Kdata::Layer& layer : state.layers.layers) {
        if (layer.id == layerId && layer.type == Kdata::LayerType::SHAPE && layer.shape.type != ShapeType::GRADIENT) return &layer;
    }
    return nullptr;
}

int ShapeTool::hitTest(const Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, const RoiPoint& canvasPoint) {
    const float tolerance = BODY_GRAB / std::max(transform.pixelScale(), 1e-4f);
    const auto& layers = state.layers.layers;
    for (int i = static_cast<int>(layers.size()) - 1; i >= 0; --i) {   // en üstteki önce
        const Kdata::Layer& layer = layers[i];
        if (layer.type != Kdata::LayerType::SHAPE || layer.shape.type == ShapeType::GRADIENT || layer.isLocked || !Kdata::LayerTree::isShown(state.layers, i)) continue;
        if (Kutil::ShapeRasterizer::hit(layer.shape, transform.imageWidth(), transform.imageHeight(),
                                        chainOf(state, layer.id).unmap(canvasPoint), tolerance)) return i;
    }
    return -1;
}

int ShapeTool::handleCount(const ShapeContent& shape) {
    return isBox(shape) ? 8 : static_cast<int>(shape.points.size());
}

// Kutuda 0-3 köşeler (sol üst, sağ üst, sağ alt, sol alt), 4-7 kenar ortaları (üst, sağ, alt, sol); ötekilerde noktalar.
RoiPoint ShapeTool::handlePoint(const ShapeContent& shape, int handle) {
    if (!isBox(shape)) return shape.points[handle];
    const float left = std::min(shape.points[0].x, shape.points[1].x), right = std::max(shape.points[0].x, shape.points[1].x);
    const float top = std::min(shape.points[0].y, shape.points[1].y), bottom = std::max(shape.points[0].y, shape.points[1].y);
    const float centerX = (left + right) * 0.5f, centerY = (top + bottom) * 0.5f;
    switch (handle) {
        case 0: return {left, top};
        case 1: return {right, top};
        case 2: return {right, bottom};
        case 3: return {left, bottom};
        case 4: return {centerX, top};
        case 5: return {right, centerY};
        case 6: return {centerX, bottom};
        default: return {left, centerY};
    }
}

int ShapeTool::hitHandle(const ShapeContent& shape, const Kutil::TransformChain& chain, const Kutil::CanvasTransform& transform) {
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    int best = -1;
    float bestDistance = HANDLE_HIT_RADIUS;
    for (int handle = 0; handle < handleCount(shape); ++handle) {
        const float distance = screenDistance(mouse, transform.normalizedToScreen(chain.map(handlePoint(shape, handle))));
        if (distance < bestDistance) {
            bestDistance = distance;
            best = handle;
        }
    }
    return best;
}

void ShapeTool::cancel(Kdata::WorkspaceStateData& state) {
    dragMode = DragMode::NONE;
    creating = {};
    state.shapeEdit.draft.clear();
}

void ShapeTool::requestLayer(Kdata::WorkspaceStateData& state, ShapeContent content) {
    if (state.tools.lastFiredAction != Kdata::InstantAction::NONE) return;
    state.shapeEdit.pending = std::move(content);
    state.tools.lastFiredAction = Kdata::InstantAction::LAYER_ADD_SHAPE;
}

void ShapeTool::finishDraft(Kdata::WorkspaceStateData& state, bool closed) {
    std::vector<RoiPoint>& draft = state.shapeEdit.draft;
    if (draft.size() >= 2) {
        ShapeContent content;
        content.type = ShapeType::VECTOR;
        content.points = draft;
        content.closed = closed && draft.size() >= 3;
        content.style = state.tools.shapeCtx.style;
        requestLayer(state, std::move(content));
    }
    draft.clear();
}

// ------------------------------------------------------------------ seçim ve ayarlar
void ShapeTool::followSelection(Kdata::WorkspaceStateData& state) {
    Kdata::ShapeEditData& edit = state.shapeEdit;
    const Kdata::Layer* active = state.layers.hasActiveLayer() ? &state.layers.layers[state.layers.activeLayerIndex] : nullptr;
    const int activeId = active != nullptr ? active->id : -1;
    if (activeId != knownActive) {
        knownActive = activeId;
        edit.layerId = active != nullptr && active->type == Kdata::LayerType::SHAPE ? activeId : -1;
    }
    if (findLayer(state, edit.layerId) == nullptr) edit.layerId = -1;
}

void ShapeTool::syncStyle(Kdata::WorkspaceStateData& state) {
    Kdata::ShapeToolContext& context = state.tools.shapeCtx;
    Kdata::Layer* layer = findLayer(state, state.shapeEdit.layerId);
    if (layer == nullptr) {
        sessionLayerId = -1;
        return;
    }
    if (sessionLayerId != layer->id) {
        sessionLayerId = layer->id;
        context.currentShape = layer->shape.type;
        context.style = knownStyle = layer->shape.style;
        return;
    }
    if (context.currentShape != layer->shape.type) {   // başka bir şekil türü seçildi: sıradaki çizim için
        state.shapeEdit.layerId = sessionLayerId = -1;
        return;
    }
    if (!(layer->shape.style == knownStyle)) {
        context.style = layer->shape.style;            // geri al / yinele
    } else if (!(context.style == knownStyle)) {
        if (layer->isLocked) {
            context.style = knownStyle;
        } else {
            layer->shape.style = context.style;
            state.shapeEdit.historyHoldFrame = ImGui::GetFrameCount();
        }
    }
    knownStyle = layer->shape.style;
}

void ShapeTool::handleKeyboard(Kdata::WorkspaceStateData& state, bool canvasActive) {
    if (ImGui::GetIO().WantTextInput || ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) return;
    Kdata::ShapeEditData& edit = state.shapeEdit;
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        if (dragMode == DragMode::MOVE || dragMode == DragMode::HANDLE) {
            if (Kdata::Layer* layer = findLayer(state, edit.layerId)) layer->shape.points = origin.points;
        } else if (dragMode == DragMode::NONE && edit.draft.empty()) {
            edit.layerId = -1;
        }
        cancel(state);
    }
    if (!edit.draft.empty()) {
        if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)) finishDraft(state, false);
        else if (ImGui::IsKeyPressed(ImGuiKey_Backspace)) edit.draft.pop_back();
    } else if (ImGui::IsKeyPressed(ImGuiKey_Delete, false) && !canvasActive && edit.layerId >= 0 && !state.selection.hasSelection() &&
               state.tools.lastFiredAction == Kdata::InstantAction::NONE) {
        const Kdata::Layer* layer = findLayer(state, edit.layerId);
        if (layer != nullptr && !layer->isLocked) state.tools.lastFiredAction = Kdata::InstantAction::LAYER_DELETE;
    }
}

// ------------------------------------------------------------------ sürükleme
void ShapeTool::beginDrag(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, const RoiPoint& point) {
    dragMode = DragMode::NONE;
    dragMoved = false;
    dragStartScreen = ImGui::GetIO().MousePos;

    if (Kdata::Layer* layer = findLayer(state, state.shapeEdit.layerId); layer != nullptr && !layer->isLocked) {
        const Kutil::TransformChain chain = chainOf(state, layer->id);
        const RoiPoint local = chain.unmap(point);
        dragHandle = hitHandle(layer->shape, chain, transform);
        const float tolerance = BODY_GRAB / std::max(transform.pixelScale(), 1e-4f);
        if (dragHandle >= 0 || Kutil::ShapeRasterizer::hit(layer->shape, transform.imageWidth(), transform.imageHeight(), local, tolerance)) {
            dragMode = dragHandle >= 0 ? DragMode::HANDLE : DragMode::MOVE;
            dragStart = local;
            origin = layer->shape;
            return;
        }
        if (state.tools.shapeCtx.currentShape == ShapeType::VECTOR) state.shapeEdit.layerId = -1;   // yeni yol başlar
    }

    if (state.tools.shapeCtx.currentShape == ShapeType::VECTOR) {
        addDraftPoint(state, transform, point);
        return;
    }
    dragMode = DragMode::CREATE;
    dragStart = point;
    creating = {};
    creating.type = state.tools.shapeCtx.currentShape;
    creating.style = state.tools.shapeCtx.style;
}

void ShapeTool::addDraftPoint(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, const RoiPoint& point) {
    std::vector<RoiPoint>& draft = state.shapeEdit.draft;
    const ImGuiIO& io = ImGui::GetIO();
    if (draft.size() >= 3 && screenDistance(io.MousePos, transform.normalizedToScreen(draft.front())) <= CLOSE_RADIUS) {
        finishDraft(state, true);
        return;
    }
    if (io.MouseClickedCount[ImGuiMouseButton_Left] >= 2 && draft.size() >= 2) {   // ikinci tık nokta eklemez
        finishDraft(state, false);
        return;
    }
    if (draft.size() >= MAX_PATH_POINTS) return;
    const bool straight = io.KeyShift && !draft.empty();
    draft.push_back(straight ? snapped(draft.back(), point, transform.imageWidth(), transform.imageHeight()) : point);
}

void ShapeTool::applyDrag(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, const RoiPoint& point) {
    const ImGuiIO& io = ImGui::GetIO();
    const float width = std::max(transform.imageWidth(), 1.0f), height = std::max(transform.imageHeight(), 1.0f);

    if (dragMode == DragMode::CREATE) {
        if (creating.type == ShapeType::LINE) {
            const RoiPoint end = io.KeyShift ? snapped(dragStart, point, width, height) : point;
            const RoiPoint begin = io.KeyAlt ? RoiPoint{2.0f * dragStart.x - end.x, 2.0f * dragStart.y - end.y} : dragStart;
            creating.points = {begin, end};
        } else {
            boxFrom(dragStart, point, width, height, io.KeyShift ? 1.0f : 0.0f, io.KeyAlt, creating);
        }
        return;
    }

    Kdata::Layer* layer = findLayer(state, state.shapeEdit.layerId);
    if (layer == nullptr) {
        dragMode = DragMode::NONE;
        return;
    }
    ShapeContent& shape = layer->shape;
    const RoiPoint local = chainOf(state, layer->id).unmap(point);
    const RoiPoint shift{local.x - dragStart.x, local.y - dragStart.y};

    if (dragMode == DragMode::MOVE) {
        for (std::size_t i = 0; i < shape.points.size() && i < origin.points.size(); ++i) {
            shape.points[i] = {origin.points[i].x + shift.x, origin.points[i].y + shift.y};
        }
        return;
    }
    const RoiPoint handle = handlePoint(origin, dragHandle);
    const RoiPoint target{handle.x + shift.x, handle.y + shift.y};   // tutamak tutulduğu yerden kaymaz
    if (!isBox(origin)) {
        const int count = static_cast<int>(origin.points.size());
        const bool straight = io.KeyShift && count >= 2;
        const RoiPoint& neighbor = origin.points[dragHandle > 0 ? dragHandle - 1 : 1 % count];
        shape.points[dragHandle] = straight ? snapped(neighbor, target, width, height) : target;
        return;
    }
    const RoiPoint low = handlePoint(origin, 0), high = handlePoint(origin, 2);
    const RoiPoint center{(low.x + high.x) * 0.5f, (low.y + high.y) * 0.5f};
    if (dragHandle < 4) {
        // Köşe: karşı köşe (Alt: orta) sabit; Shift oranı korur.
        const float ratio = (high.y - low.y) > 1e-6f ? (high.x - low.x) * width / ((high.y - low.y) * height) : 0.0f;
        boxFrom(io.KeyAlt ? center : handlePoint(origin, (dragHandle + 2) % 4), target, width, height, io.KeyShift ? ratio : 0.0f, io.KeyAlt, shape);
        return;
    }
    RoiPoint a = low, b = high;
    switch (dragHandle) {
        case 4: a.y = target.y; if (io.KeyAlt) b.y = 2.0f * center.y - a.y; break;
        case 5: b.x = target.x; if (io.KeyAlt) a.x = 2.0f * center.x - b.x; break;
        case 6: b.y = target.y; if (io.KeyAlt) a.y = 2.0f * center.y - b.y; break;
        default: a.x = target.x; if (io.KeyAlt) b.x = 2.0f * center.x - a.x; break;
    }
    shape.points = {{std::min(a.x, b.x), std::min(a.y, b.y)}, {std::max(a.x, b.x), std::max(a.y, b.y)}};
}

// ------------------------------------------------------------------ kare
bool ShapeTool::openAtMouse(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) {
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const int hit = hitTest(state, transform, transform.screenToNormalized({mouse.x, mouse.y}));
    if (hit < 0) return false;
    LayerAdjustments::selectLayer(state, hit);
    state.tools.activeCanvasTool = Kdata::CanvasTool::SHAPES;
    knownActive = -1;
    return true;
}

void ShapeTool::update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                       bool canvasHovered, bool canvasActivated, bool canvasActive, bool canvasReleased) {
    if (state.tools.activeCanvasTool != Kdata::CanvasTool::SHAPES) {
        cancel(state);
        state.shapeEdit.layerId = -1;
        knownActive = sessionLayerId = -1;
        return;
    }

    Kdata::ShapeToolContext& context = state.tools.shapeCtx;
    const int shortSide = std::max(1, static_cast<int>(std::min(transform.imageWidth(), transform.imageHeight())));
    followSelection(state);
    if (context.suggestedSide != shortSide) {   // kullanıcı değiştirirse bu belgede onunki kalır
        if (state.shapeEdit.layerId < 0) context.style.thickness = suggestedThickness(shortSide);
        context.suggestedSide = shortSide;
    }
    syncStyle(state);
    if (context.currentShape != ShapeType::VECTOR) state.shapeEdit.draft.clear();
    handleKeyboard(state, canvasActive);

    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const RoiPoint point = transform.screenToNormalized({mouse.x, mouse.y});
    if (canvasActivated) beginDrag(state, transform, point);

    if (dragMode != DragMode::NONE) {
        if (std::hypot(mouse.x - dragStartScreen.x, mouse.y - dragStartScreen.y) > DRAG_THRESHOLD_PIXELS) dragMoved = true;
        if (canvasActive && dragMoved) applyDrag(state, transform, point);
        if (canvasReleased || !canvasActive) {
            if (dragMode == DragMode::CREATE) {
                if (dragMoved && creating.points.size() >= 2) {
                    requestLayer(state, creating);
                } else if (const int hit = hitTest(state, transform, point); hit >= 0) {
                    LayerAdjustments::selectLayer(state, hit);
                    knownActive = -1;   // aynı katman yeniden seçilebilsin
                } else {
                    state.shapeEdit.layerId = -1;
                }
            }
            dragMode = DragMode::NONE;
        }
    }

    if (canvasHovered) {
        ImGuiMouseCursor shape = ImGuiMouseCursor_Arrow;
        const Kdata::Layer* layer = findLayer(state, state.shapeEdit.layerId);
        if (dragMode == DragMode::MOVE) {
            shape = ImGuiMouseCursor_ResizeAll;
        } else if (layer != nullptr && !layer->isLocked && dragMode != DragMode::CREATE) {
            const Kutil::TransformChain chain = chainOf(state, layer->id);
            if (dragMode == DragMode::HANDLE || hitHandle(layer->shape, chain, transform) >= 0) {
                shape = ImGuiMouseCursor_Hand;
            } else if (Kutil::ShapeRasterizer::hit(layer->shape, transform.imageWidth(), transform.imageHeight(), chain.unmap(point),
                                                   BODY_GRAB / std::max(transform.pixelScale(), 1e-4f))) {
                shape = ImGuiMouseCursor_ResizeAll;
            }
        }
        ImGui::SetMouseCursor(shape);
    }
}

void ShapeTool::draw(ImDrawList* drawList, const Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) const {
    if (drawList == nullptr || state.tools.activeCanvasTool != Kdata::CanvasTool::SHAPES) return;
    const ThemePalette& palette = SircaTheme::palette();
    const ImU32 accent = SircaTheme::u32(palette.accent);
    const float width = transform.imageWidth(), height = transform.imageHeight();
    const ImVec2 mouse = ImGui::GetIO().MousePos;

    // Şeklin ekrandaki çizgisi (chain: katman uzayından tuvale)
    const auto screenLine = [&](const ShapeContent& shape, const Kutil::TransformChain* chain, bool& closed) {
        std::vector<ImVec2> line;
        for (const RoiPoint& p : Kutil::ShapeRasterizer::outline(shape, width, height, 1.0f, closed)) {
            RoiPoint n{p.x / width, p.y / height};
            if (chain != nullptr) n = chain->map(n);
            const RoiPoint s = transform.normalizedToScreen(n);
            line.emplace_back(s.x, s.y);
        }
        return line;
    };
    // İnce konturun üstüne vurgu çizgisi gelirse şeklin kendisi görünmez; orada tutamaklar yeter.
    const auto coversStroke = [&](const ShapeContent& shape) {
        return shape.style.drawMode == Kutil::ShapeDrawMode::STROKE && shape.style.thickness * transform.pixelScale() < 8.0f;
    };
    const auto preview = [&](const ShapeContent& shape) {   // bırakılınca oluşacak şekil
        bool closed = false;
        const std::vector<ImVec2> line = screenLine(shape, nullptr, closed);
        if (line.size() < 2) return;
        const float* c = shape.style.color;
        const ImU32 color = ImGui::ColorConvertFloat4ToU32(ImVec4(c[0], c[1], c[2], c[3]));
        const bool filled = shape.style.drawMode == Kutil::ShapeDrawMode::FILL && shape.type != ShapeType::LINE && line.size() >= 3;
        if (filled) drawList->AddConcavePolyFilled(line.data(), static_cast<int>(line.size()), color);
        else drawList->AddPolyline(line.data(), static_cast<int>(line.size()), color, closed ? ImDrawFlags_Closed : 0,
                                   std::max(shape.style.thickness * transform.pixelScale(), 1.0f));
        if (filled || !coversStroke(shape)) {
            drawList->AddPolyline(line.data(), static_cast<int>(line.size()), accent, closed ? ImDrawFlags_Closed : 0, 1.0f);
        }
    };
    const auto handleMark = [&](const ImVec2& p, bool lit, bool round) {
        const float half = lit ? 5.5f : 4.5f;
        if (round) {
            drawList->AddCircleFilled(p, half, SircaTheme::u32(palette.text));
            drawList->AddCircle(p, half, accent, 0, 1.5f);
        } else {
            drawList->AddRectFilled(ImVec2(p.x - half, p.y - half), ImVec2(p.x + half, p.y + half), SircaTheme::u32(palette.text), 2.0f);
            drawList->AddRect(ImVec2(p.x - half, p.y - half), ImVec2(p.x + half, p.y + half), accent, 2.0f, 0, 1.5f);
        }
    };

    for (const Kdata::Layer& layer : state.layers.layers) {
        if (layer.id != state.shapeEdit.layerId || layer.type != Kdata::LayerType::SHAPE) continue;
        const Kutil::TransformChain chain = chainOf(state, layer.id);
        bool closed = false;
        const std::vector<ImVec2> line = screenLine(layer.shape, &chain, closed);
        if (line.size() >= 2 && !coversStroke(layer.shape)) {
            drawList->AddPolyline(line.data(), static_cast<int>(line.size()), IM_COL32(0, 0, 0, 90), closed ? ImDrawFlags_Closed : 0, 3.0f);
            drawList->AddPolyline(line.data(), static_cast<int>(line.size()), accent, closed ? ImDrawFlags_Closed : 0, 1.4f);
        }
        if (layer.isLocked || dragMode == DragMode::CREATE) break;
        const int lit = dragMode == DragMode::HANDLE ? dragHandle : hitHandle(layer.shape, chain, transform);
        const bool box = isBox(layer.shape);
        for (int handle = 0; handle < handleCount(layer.shape); ++handle) {
            const RoiPoint p = transform.normalizedToScreen(chain.map(handlePoint(layer.shape, handle)));
            handleMark(ImVec2(p.x, p.y), handle == lit, !box);
        }
        break;
    }

    if (dragMode == DragMode::CREATE && dragMoved && creating.points.size() >= 2) {
        preview(creating);
        char label[48];
        const float w = std::fabs(creating.points[1].x - creating.points[0].x) * width;
        const float h = std::fabs(creating.points[1].y - creating.points[0].y) * height;
        if (creating.type == ShapeType::LINE) std::snprintf(label, sizeof(label), "%.0f px", std::hypot(w, h));
        else std::snprintf(label, sizeof(label), "%.0f × %.0f px", w, h);
        const ImVec2 at(mouse.x + 14.0f, mouse.y + 14.0f);
        const ImVec2 size = ImGui::CalcTextSize(label);
        drawList->AddRectFilled(ImVec2(at.x - 6.0f, at.y - 3.0f), ImVec2(at.x + size.x + 6.0f, at.y + size.y + 3.0f), IM_COL32(15, 15, 20, 200), 5.0f);
        drawList->AddText(at, IM_COL32(255, 255, 255, 235), label);
    }

    const std::vector<RoiPoint>& draft = state.shapeEdit.draft;
    if (!draft.empty()) {
        // Taslak yol, imlece uzanan son parçasıyla
        ShapeContent shape;
        shape.type = ShapeType::VECTOR;
        shape.points = draft;
        shape.style = state.tools.shapeCtx.style;
        const bool closing = draft.size() >= 3 && screenDistance(mouse, transform.normalizedToScreen(draft.front())) <= CLOSE_RADIUS;
        if (closing) {
            shape.closed = true;
        } else {
            const RoiPoint point = transform.screenToNormalized({mouse.x, mouse.y});
            shape.points.push_back(ImGui::GetIO().KeyShift ? snapped(draft.back(), point, width, height) : point);
        }
        preview(shape);
        for (std::size_t i = 0; i < draft.size(); ++i) {
            const RoiPoint p = transform.normalizedToScreen(draft[i]);
            handleMark(ImVec2(p.x, p.y), i == 0 && closing, true);
        }
    }
}

} // namespace Kui
