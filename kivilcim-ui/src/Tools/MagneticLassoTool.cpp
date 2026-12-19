#include "Tools/MagneticLassoTool.h"

#include "Theme/SircaTheme.h"
#include "Tools/SelectionTool.h"

#include <cmath>
#include <vector>

namespace Kui {

namespace {

constexpr float CLOSE_PIXELS = 9.0f;     // başlangıç çapasına bu kadar yakın tıklama kapatır

ImVec2 toScreen(const Kutil::CanvasTransform& transform, const Kutil::RoiPoint& normalized) {
    const Kutil::RoiPoint point = transform.normalizedToScreen(normalized);
    return {point.x, point.y};
}

} // namespace

bool MagneticLassoTool::nearStart(const Kdata::MagneticLassoData& lasso, const Kutil::CanvasTransform& transform,
                                  const ImVec2& mouse) {
    if (!lasso.active || lasso.path.empty() || lasso.anchors.size() < 2) return false;
    const ImVec2 start = toScreen(transform, lasso.path.front());
    return std::hypot(mouse.x - start.x, mouse.y - start.y) <= CLOSE_PIXELS;
}

void MagneticLassoTool::update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                               bool canvasHovered, bool canvasActivated) {
    Kdata::MagneticLassoData& lasso = state.magnetic;
    if (state.tools.activeCanvasTool != Kdata::CanvasTool::SELECT_MAGNETIC) return;

    const ImVec2 mouse = ImGui::GetIO().MousePos;
    if (canvasHovered) {
        lasso.cursor = transform.screenToNormalized({mouse.x, mouse.y});
        lasso.cursorValid = true;
    }

    const bool typing = ImGui::GetIO().WantTextInput;
    if (lasso.active && !typing) {
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) lasso.cancelRequested = true;
        if (ImGui::IsKeyPressed(ImGuiKey_Backspace, false)) lasso.undoRequested = true;
        if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)) {
            lasso.closeRequested = true;
        }
    }

    if (!canvasActivated) return;

    if (!lasso.active) {
        lasso.operation = SelectionTool::currentOperation(state.tools.selectionCtx);
        lasso.startRequested = true;
    } else if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) || nearStart(lasso, transform, mouse)) {
        lasso.closeRequested = true;
    } else {
        lasso.anchorRequested = true;
    }
}

void MagneticLassoTool::draw(ImDrawList* drawList, const Kdata::WorkspaceStateData& state,
                             const Kutil::CanvasTransform& transform) const {
    const Kdata::MagneticLassoData& lasso = state.magnetic;
    if (drawList == nullptr || !lasso.active || lasso.path.empty()) return;

    const ThemePalette& palette = SircaTheme::palette();
    std::vector<ImVec2> points;
    points.reserve(lasso.path.size());
    for (const Kutil::RoiPoint& point : lasso.path) points.push_back(toScreen(transform, point));

    // Kesinleşen yol: koyu gölge üstünde açık çizgi
    if (points.size() >= 2) {
        drawList->AddPolyline(points.data(), static_cast<int>(points.size()), IM_COL32(0, 0, 0, 150), ImDrawFlags_None, 3.0f);
        drawList->AddPolyline(points.data(), static_cast<int>(points.size()), IM_COL32(255, 255, 255, 235), ImDrawFlags_None, 1.2f);
    }

    // Kenara yapışık önizleme (vurgu rengi)
    if (lasso.preview.size() >= 2) {
        std::vector<ImVec2> preview;
        preview.reserve(lasso.preview.size());
        for (const Kutil::RoiPoint& point : lasso.preview) preview.push_back(toScreen(transform, point));
        drawList->AddPolyline(preview.data(), static_cast<int>(preview.size()), SircaTheme::u32(palette.accent),
                              ImDrawFlags_None, 1.6f);
    }

    // Çapalar; başlangıç çapası kapatma hedefidir (üzerine gelince büyür)
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    for (std::size_t i = 0; i < lasso.anchors.size(); ++i) {
        const std::size_t index = lasso.anchors[i];
        if (index >= points.size()) continue;
        const bool start = i == 0;
        const float radius = start && nearStart(lasso, transform, mouse) ? 6.5f : 3.5f;
        drawList->AddCircleFilled(points[index], radius, start ? SircaTheme::u32(palette.accent) : IM_COL32(255, 255, 255, 255));
        drawList->AddCircle(points[index], radius, IM_COL32(0, 0, 0, 160), 0, 1.0f);
    }
}

} // namespace Kui
