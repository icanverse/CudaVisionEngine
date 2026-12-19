#include "Transform/CanvasTransform.h"

#include <algorithm>
#include <cmath>

namespace Kutil {

namespace {

int normalizedTurns(int quarterTurns) noexcept {
    return ((quarterTurns % 4) + 4) % 4;
}

} // namespace

CanvasTransform::CanvasTransform(float canvasX, float canvasY, float canvasWidth, float canvasHeight,
                                 float imageWidth, float imageHeight, const ViewRect& visibleRect,
                                 const CanvasView& canvasView)
    : imageW(std::max(imageWidth, 1.0f)),
      imageH(std::max(imageHeight, 1.0f)),
      visible(visibleRect),
      view(canvasView) {
    view.quarterTurns = normalizedTurns(view.quarterTurns);
    if (visible.width <= 0.0f || visible.height <= 0.0f) {
        visible = {0.0f, 0.0f, imageW, imageH};
    }

    // Döndürülmüş görünen bölge tuvale sığdırılır.
    const bool swapped = (view.quarterTurns & 1) != 0;
    const float shownWidth = swapped ? visible.height : visible.width;
    const float shownHeight = swapped ? visible.width : visible.height;
    const float fit = std::min(canvasWidth / shownWidth, canvasHeight / shownHeight) * FIT_MARGIN;

    scale = std::max(fit * view.zoom, 1e-6f);
    centerX = canvasX + canvasWidth * 0.5f + view.panX;
    centerY = canvasY + canvasHeight * 0.5f + view.panY;
}

RoiPoint CanvasTransform::orient(float dx, float dy) const noexcept {
    // Ekran y aşağı: saat yönünün tersine 90° → (x, y) ↦ (y, -x)
    for (int turn = 0; turn < view.quarterTurns; ++turn) {
        const float x = dx;
        dx = dy;
        dy = -x;
    }
    if (view.mirrorHorizontal) dx = -dx;
    if (view.mirrorVertical) dy = -dy;
    return {dx, dy};
}

RoiPoint CanvasTransform::unorient(float dx, float dy) const noexcept {
    if (view.mirrorHorizontal) dx = -dx;
    if (view.mirrorVertical) dy = -dy;
    // Saat yönünde 90° → (x, y) ↦ (-y, x)
    for (int turn = 0; turn < view.quarterTurns; ++turn) {
        const float x = dx;
        dx = -dy;
        dy = x;
    }
    return {dx, dy};
}

RoiPoint CanvasTransform::imageToScreen(const RoiPoint& image) const noexcept {
    const float visibleCenterX = visible.x + visible.width * 0.5f;
    const float visibleCenterY = visible.y + visible.height * 0.5f;
    const RoiPoint d = orient(image.x - visibleCenterX, image.y - visibleCenterY);
    return {centerX + d.x * scale, centerY + d.y * scale};
}

RoiPoint CanvasTransform::screenToImage(const RoiPoint& screen) const noexcept {
    const RoiPoint d = unorient((screen.x - centerX) / scale, (screen.y - centerY) / scale);
    return {visible.x + visible.width * 0.5f + d.x, visible.y + visible.height * 0.5f + d.y};
}

RoiPoint CanvasTransform::imageToNormalized(const RoiPoint& image) const noexcept {
    return {image.x / imageW, image.y / imageH};
}

RoiPoint CanvasTransform::normalizedToImage(const RoiPoint& normalized) const noexcept {
    return {normalized.x * imageW, normalized.y * imageH};
}

RoiPoint CanvasTransform::screenToNormalized(const RoiPoint& screen) const noexcept {
    return imageToNormalized(screenToImage(screen));
}

RoiPoint CanvasTransform::normalizedToScreen(const RoiPoint& normalized) const noexcept {
    return imageToScreen(normalizedToImage(normalized));
}

RoiPoint CanvasTransform::imageToSource(const RoiPoint& image, float imageWidth, float sourceWidth) noexcept {
    const float factor = imageWidth > 0.0f ? sourceWidth / imageWidth : 1.0f;
    return {image.x * factor, image.y * factor};
}

RoiPoint CanvasTransform::sourceToImage(const RoiPoint& source, float imageWidth, float sourceWidth) noexcept {
    const float factor = sourceWidth > 0.0f ? imageWidth / sourceWidth : 1.0f;
    return {source.x * factor, source.y * factor};
}

float CanvasTransform::normalizedToBufferRow(float normalizedY, int bufferHeight) noexcept {
    return (1.0f - normalizedY) * static_cast<float>(bufferHeight);
}

std::array<RoiPoint, 4> CanvasTransform::visibleCornersOnScreen() const noexcept {
    return {
        imageToScreen({visible.x, visible.y}),
        imageToScreen({visible.x + visible.width, visible.y}),
        imageToScreen({visible.x + visible.width, visible.y + visible.height}),
        imageToScreen({visible.x, visible.y + visible.height})
    };
}

std::array<RoiPoint, 4> CanvasTransform::visibleCornersUv() const noexcept {
    // Dokular dikey çevrik yüklenir: görüntünün üst kenarı v = 1.
    const float u0 = visible.x / imageW;
    const float u1 = (visible.x + visible.width) / imageW;
    const float v0 = 1.0f - visible.y / imageH;
    const float v1 = 1.0f - (visible.y + visible.height) / imageH;
    return {RoiPoint{u0, v0}, RoiPoint{u1, v0}, RoiPoint{u1, v1}, RoiPoint{u0, v1}};
}

CanvasView CanvasTransform::zoomAround(const CanvasView& view, float newZoom, float screenX, float screenY,
                                       float canvasCenterX, float canvasCenterY) noexcept {
    CanvasView result = view;
    const float ratio = view.zoom > 0.0f ? newZoom / view.zoom : 1.0f;
    const float offsetX = screenX - canvasCenterX;
    const float offsetY = screenY - canvasCenterY;
    result.panX = offsetX - (offsetX - view.panX) * ratio;
    result.panY = offsetY - (offsetY - view.panY) * ratio;
    result.zoom = newZoom;
    return result;
}

} // namespace Kutil
