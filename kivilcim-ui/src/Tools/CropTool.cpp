#include "Tools/CropTool.h"

#include "Theme/SircaTheme.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace Kui {

namespace {

constexpr float HANDLE_HIT_PIXELS = 9.0f;     // kenar / köşe yakalama mesafesi (ekran)
constexpr float HANDLE_SIZE = 9.0f;
constexpr float MIN_CROP_PIXELS = 8.0f;       // görüntü pikseli
constexpr float DIM_ALPHA = 0.55f;

float distanceToSegment(const Kutil::RoiPoint& p, const Kutil::RoiPoint& a, const Kutil::RoiPoint& b) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float lengthSquared = dx * dx + dy * dy;
    float t = lengthSquared > 0.0f ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / lengthSquared : 0.0f;
    t = std::clamp(t, 0.0f, 1.0f);
    return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

} // namespace

void CropTool::begin(const Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) {
    const float width = transform.imageWidth();
    const float height = transform.imageHeight();
    rect = {state.crop.left * width, state.crop.top * height, state.crop.right * width, state.crop.bottom * height};
    dragMode = 0;
    editing = true;
}

void CropTool::commit(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) {
    const float width = transform.imageWidth();
    const float height = transform.imageHeight();

    Kdata::CropData crop;
    crop.left = std::clamp(rect.left / width, 0.0f, 1.0f);
    crop.top = std::clamp(rect.top / height, 0.0f, 1.0f);
    crop.right = std::clamp(rect.right / width, 0.0f, 1.0f);
    crop.bottom = std::clamp(rect.bottom / height, 0.0f, 1.0f);
    if (crop.right - crop.left > 0.0f && crop.bottom - crop.top > 0.0f) {
        state.crop = crop.isCropped() ? crop : Kdata::CropData{};
    }

    // Kırpılmış görünüm tuvale yeniden sığdırılır.
    state.viewport.zoomLevel = 1.0f;
    state.viewport.cameraPosX = 0.0f;
    state.viewport.cameraPosY = 0.0f;
    finish(state);
}

void CropTool::finish(Kdata::WorkspaceStateData& state) {
    editing = false;
    dragMode = 0;
    state.tools.activeCanvasTool = Kdata::CanvasTool::NONE;
}

int CropTool::hitTest(const Kutil::CanvasTransform& transform, const Kutil::RoiPoint& screen) const {
    const Kutil::RoiPoint topLeft = transform.imageToScreen({rect.left, rect.top});
    const Kutil::RoiPoint topRight = transform.imageToScreen({rect.right, rect.top});
    const Kutil::RoiPoint bottomRight = transform.imageToScreen({rect.right, rect.bottom});
    const Kutil::RoiPoint bottomLeft = transform.imageToScreen({rect.left, rect.bottom});

    int mode = 0;
    if (distanceToSegment(screen, topLeft, bottomLeft) <= HANDLE_HIT_PIXELS) mode |= EDGE_LEFT;
    if (distanceToSegment(screen, topLeft, topRight) <= HANDLE_HIT_PIXELS) mode |= EDGE_TOP;
    if (distanceToSegment(screen, topRight, bottomRight) <= HANDLE_HIT_PIXELS) mode |= EDGE_RIGHT;
    if (distanceToSegment(screen, bottomLeft, bottomRight) <= HANDLE_HIT_PIXELS) mode |= EDGE_BOTTOM;
    if (mode != 0) return mode;

    const Kutil::RoiPoint image = transform.screenToImage(screen);
    const bool inside = image.x >= rect.left && image.x <= rect.right && image.y >= rect.top && image.y <= rect.bottom;
    return inside ? DRAG_MOVE : DRAG_NEW;
}

void CropTool::applyDrag(const Kdata::CropToolContext& context, const Kutil::CanvasTransform& transform,
                         const Kutil::RoiPoint& imagePoint) {
    const float width = transform.imageWidth();
    const float height = transform.imageHeight();
    const Kutil::RoiPoint point{std::clamp(imagePoint.x, 0.0f, width), std::clamp(imagePoint.y, 0.0f, height)};
    const bool lockAspect = context.keepAspectRatio && context.aspectRatioX > 0.0f && context.aspectRatioY > 0.0f;
    const float ratio = lockAspect ? context.aspectRatioX / context.aspectRatioY : 0.0f;

    if (dragMode == DRAG_MOVE) {
        const float boxWidth = dragStartRect.right - dragStartRect.left;
        const float boxHeight = dragStartRect.bottom - dragStartRect.top;
        const float left = std::clamp(dragStartRect.left + point.x - dragStartPoint.x, 0.0f, width - boxWidth);
        const float top = std::clamp(dragStartRect.top + point.y - dragStartPoint.y, 0.0f, height - boxHeight);
        rect = {left, top, left + boxWidth, top + boxHeight};
        return;
    }

    PixelRect next = dragStartRect;
    if (dragMode == DRAG_NEW) {
        float dx = point.x - dragStartPoint.x;
        float dy = point.y - dragStartPoint.y;
        if (lockAspect) {
            // Oran korunur; kutu görüntünün içinde kalacak kadar küçülür.
            float boxWidth = std::max(std::fabs(dx), std::fabs(dy) * ratio);
            const float maxWidth = dx >= 0.0f ? width - dragStartPoint.x : dragStartPoint.x;
            const float maxHeight = dy >= 0.0f ? height - dragStartPoint.y : dragStartPoint.y;
            boxWidth = std::min({boxWidth, maxWidth, maxHeight * ratio});
            dx = std::copysign(boxWidth, dx);
            dy = std::copysign(boxWidth / ratio, dy);
        }
        next = {dragStartPoint.x, dragStartPoint.y, dragStartPoint.x + dx, dragStartPoint.y + dy};
    } else {
        if (dragMode & EDGE_LEFT) next.left = point.x;
        if (dragMode & EDGE_RIGHT) next.right = point.x;
        if (dragMode & EDGE_TOP) next.top = point.y;
        if (dragMode & EDGE_BOTTOM) next.bottom = point.y;

        if (lockAspect) {
            const bool horizontal = (dragMode & (EDGE_LEFT | EDGE_RIGHT)) != 0;
            if (horizontal) {
                const float boxHeight = std::fabs(next.right - next.left) / ratio;
                if (dragMode & EDGE_TOP) next.top = next.bottom - boxHeight;
                else next.bottom = next.top + boxHeight;
            } else {
                const float boxWidth = std::fabs(next.bottom - next.top) * ratio;
                next.right = next.left + boxWidth;
            }
        }
    }

    if (next.left > next.right) std::swap(next.left, next.right);
    if (next.top > next.bottom) std::swap(next.top, next.bottom);

    // Görüntü içinde kalır; oran kilidinde taşan kutu orantılı küçülür.
    if (lockAspect) {
        float scale = 1.0f;
        if (next.left < 0.0f) scale = std::min(scale, (next.right) / std::max(next.right - next.left, 1e-3f));
        if (next.top < 0.0f) scale = std::min(scale, (next.bottom) / std::max(next.bottom - next.top, 1e-3f));
        if (next.right > width) scale = std::min(scale, (width - next.left) / std::max(next.right - next.left, 1e-3f));
        if (next.bottom > height) scale = std::min(scale, (height - next.top) / std::max(next.bottom - next.top, 1e-3f));
        if (scale < 1.0f) {
            const float boxWidth = (next.right - next.left) * scale;
            const float boxHeight = (next.bottom - next.top) * scale;
            next.left = std::clamp(next.left, 0.0f, width - boxWidth);
            next.top = std::clamp(next.top, 0.0f, height - boxHeight);
            next.right = next.left + boxWidth;
            next.bottom = next.top + boxHeight;
        }
    }
    next.left = std::clamp(next.left, 0.0f, width);
    next.right = std::clamp(next.right, 0.0f, width);
    next.top = std::clamp(next.top, 0.0f, height);
    next.bottom = std::clamp(next.bottom, 0.0f, height);

    if (next.right - next.left >= MIN_CROP_PIXELS && next.bottom - next.top >= MIN_CROP_PIXELS) {
        rect = next;
    }
}

void CropTool::update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                      bool canvasHovered, bool canvasActivated, bool canvasActive) {
    if (state.tools.activeCanvasTool != Kdata::CanvasTool::CROP) {
        editing = false;      // araç değişti: düzenleme bırakılır (kırpma değişmez)
        dragMode = 0;
        return;
    }
    if (!editing) begin(state, transform);

    // Onay / vazgeç: Kırpma Bar butonları veya Enter / Esc
    const bool typing = ImGui::GetIO().WantTextInput;
    if (state.tools.lastFiredAction == Kdata::InstantAction::ACCEPT_ACTION ||
        (!typing && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)))) {
        state.tools.lastFiredAction = Kdata::InstantAction::NONE;
        commit(state, transform);
        return;
    }
    if (state.tools.lastFiredAction == Kdata::InstantAction::CANCEL_ACTION ||
        (!typing && ImGui::IsKeyPressed(ImGuiKey_Escape, false))) {
        state.tools.lastFiredAction = Kdata::InstantAction::NONE;
        finish(state);
        return;
    }

    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const Kutil::RoiPoint mouseScreen{mouse.x, mouse.y};

    if (canvasActivated) {
        dragMode = hitTest(transform, mouseScreen);
        dragStartRect = rect;
        dragStartPoint = transform.screenToImage(mouseScreen);
        dragStartPoint.x = std::clamp(dragStartPoint.x, 0.0f, transform.imageWidth());
        dragStartPoint.y = std::clamp(dragStartPoint.y, 0.0f, transform.imageHeight());
    }

    if (canvasActive && dragMode != 0) {
        applyDrag(state.tools.cropCtx, transform, transform.screenToImage(mouseScreen));
    } else {
        dragMode = 0;
    }

    // İmleç: sürüklenen ya da üzerinde durulan tutamağa göre
    const int cursorMode = dragMode != 0 ? dragMode : (canvasHovered ? hitTest(transform, mouseScreen) : 0);
    if (cursorMode == DRAG_MOVE || cursorMode == DRAG_NEW) {
        ImGui::SetMouseCursor(cursorMode == DRAG_MOVE ? ImGuiMouseCursor_ResizeAll : ImGuiMouseCursor_Arrow);
    } else if (cursorMode != 0) {
        const bool corner = (cursorMode & (EDGE_LEFT | EDGE_RIGHT)) && (cursorMode & (EDGE_TOP | EDGE_BOTTOM));
        if (corner) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        } else {
            // Kenarın ekrandaki yönü (görünüm döndürülmüş olabilir)
            const bool verticalEdge = (cursorMode & (EDGE_LEFT | EDGE_RIGHT)) != 0;
            const Kutil::RoiPoint a = transform.imageToScreen({rect.left, rect.top});
            const Kutil::RoiPoint b = verticalEdge ? transform.imageToScreen({rect.left, rect.bottom})
                                                   : transform.imageToScreen({rect.right, rect.top});
            const bool screenVertical = std::fabs(b.y - a.y) > std::fabs(b.x - a.x);
            ImGui::SetMouseCursor(screenVertical ? ImGuiMouseCursor_ResizeEW : ImGuiMouseCursor_ResizeNS);
        }
    }
}

void CropTool::draw(ImDrawList* drawList, const Kutil::CanvasTransform& transform,
                    const ImVec2& canvasMin, const ImVec2& canvasMax) const {
    if (!editing || drawList == nullptr) return;

    const ThemePalette& palette = SircaTheme::palette();
    const std::array<Kutil::RoiPoint, 4> corners = {
        transform.imageToScreen({rect.left, rect.top}),
        transform.imageToScreen({rect.right, rect.top}),
        transform.imageToScreen({rect.right, rect.bottom}),
        transform.imageToScreen({rect.left, rect.bottom})
    };

    // Görünüm 90°'nin katlarıyla döndüğü için çerçeve ekranda da eksen hizalıdır.
    ImVec2 boxMin(corners[0].x, corners[0].y);
    ImVec2 boxMax = boxMin;
    for (const Kutil::RoiPoint& corner : corners) {
        boxMin.x = std::min(boxMin.x, corner.x);
        boxMin.y = std::min(boxMin.y, corner.y);
        boxMax.x = std::max(boxMax.x, corner.x);
        boxMax.y = std::max(boxMax.y, corner.y);
    }

    // Çerçeve dışı koyulaşır
    const ImU32 dim = IM_COL32(0, 0, 0, static_cast<int>(DIM_ALPHA * 255.0f));
    drawList->AddRectFilled(canvasMin, ImVec2(canvasMax.x, boxMin.y), dim);
    drawList->AddRectFilled(ImVec2(canvasMin.x, boxMax.y), canvasMax, dim);
    drawList->AddRectFilled(ImVec2(canvasMin.x, boxMin.y), ImVec2(boxMin.x, boxMax.y), dim);
    drawList->AddRectFilled(ImVec2(boxMax.x, boxMin.y), ImVec2(canvasMax.x, boxMax.y), dim);

    // Üçler kuralı
    const ImU32 guide = IM_COL32(255, 255, 255, 80);
    for (int i = 1; i < 3; ++i) {
        const float x = boxMin.x + (boxMax.x - boxMin.x) * i / 3.0f;
        const float y = boxMin.y + (boxMax.y - boxMin.y) * i / 3.0f;
        drawList->AddLine(ImVec2(x, boxMin.y), ImVec2(x, boxMax.y), guide, 1.0f);
        drawList->AddLine(ImVec2(boxMin.x, y), ImVec2(boxMax.x, y), guide, 1.0f);
    }

    drawList->AddRect(boxMin, boxMax, IM_COL32(0, 0, 0, 140), 0.0f, 0, 3.0f);
    drawList->AddRect(boxMin, boxMax, IM_COL32(255, 255, 255, 240), 0.0f, 0, 1.4f);

    // Tutamaklar: köşeler ve kenar ortaları
    const ImVec2 center((boxMin.x + boxMax.x) * 0.5f, (boxMin.y + boxMax.y) * 0.5f);
    const std::array<ImVec2, 8> handles = {
        boxMin, ImVec2(center.x, boxMin.y), ImVec2(boxMax.x, boxMin.y), ImVec2(boxMax.x, center.y),
        boxMax, ImVec2(center.x, boxMax.y), ImVec2(boxMin.x, boxMax.y), ImVec2(boxMin.x, center.y)
    };
    const float half = HANDLE_SIZE * 0.5f;
    for (const ImVec2& handle : handles) {
        drawList->AddRectFilled(ImVec2(handle.x - half, handle.y - half), ImVec2(handle.x + half, handle.y + half),
                                IM_COL32(255, 255, 255, 255), 2.0f);
        drawList->AddRect(ImVec2(handle.x - half, handle.y - half), ImVec2(handle.x + half, handle.y + half),
                          SircaTheme::u32(palette.accent), 2.0f, 0, 1.5f);
    }

    // Boyut etiketi (kaynak pikseli)
    char label[48];
    std::snprintf(label, sizeof(label), "%d × %d",
                  static_cast<int>(std::lround(rect.right - rect.left)),
                  static_cast<int>(std::lround(rect.bottom - rect.top)));
    const ImVec2 textSize = ImGui::CalcTextSize(label);
    const ImVec2 labelMin(center.x - textSize.x * 0.5f - 8.0f, boxMax.y + 10.0f);
    const ImVec2 labelMax(center.x + textSize.x * 0.5f + 8.0f, labelMin.y + textSize.y + 6.0f);
    drawList->AddRectFilled(labelMin, labelMax, IM_COL32(0, 0, 0, 170), 6.0f);
    drawList->AddText(ImVec2(labelMin.x + 8.0f, labelMin.y + 3.0f), IM_COL32(255, 255, 255, 240), label);
}

} // namespace Kui
