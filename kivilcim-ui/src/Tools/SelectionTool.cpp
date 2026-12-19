#include "Tools/SelectionTool.h"

#include "AssetsManager/IconManager.h"
#include "Layers/ToolboxIconButton.h"
#include "Theme/SircaTheme.h"

#include <cmath>

namespace Kui {

namespace {

constexpr float LASSO_STEP_PIXELS = 2.5f;     // kement noktaları arası en az ekran mesafesi
constexpr float CLICK_PIXELS = 3.0f;          // bundan kısa sürükleme tıklama sayılır

ImVec2 toImVec(const Kutil::RoiPoint& point) {
    return {point.x, point.y};
}

float screenDistance(const Kutil::RoiPoint& a, const Kutil::RoiPoint& b) {
    return std::hypot(a.x - b.x, a.y - b.y);
}

// Seçim kenarı: koyu gölge üstünde açık çizgi (her zeminde okunur).
void drawSelectionPath(ImDrawList* drawList, const std::vector<ImVec2>& points, bool closed) {
    if (points.size() < 2) return;
    const ImDrawFlags flags = closed ? ImDrawFlags_Closed : ImDrawFlags_None;
    drawList->AddPolyline(points.data(), static_cast<int>(points.size()), IM_COL32(0, 0, 0, 150), flags, 3.0f);
    drawList->AddPolyline(points.data(), static_cast<int>(points.size()), IM_COL32(255, 255, 255, 235), flags, 1.2f);
}

} // namespace

Kutil::SelectionOperation SelectionTool::currentOperation(const Kdata::SelectionToolContext& context) {
    const ImGuiIO& io = ImGui::GetIO();
    if (io.KeyShift && io.KeyAlt) return Kutil::SelectionOperation::INTERSECT;
    if (io.KeyShift) return Kutil::SelectionOperation::ADD;
    if (io.KeyAlt) return Kutil::SelectionOperation::SUBTRACT;

    switch (context.mode) {
        case Kdata::SelectionMode::ADD:       return Kutil::SelectionOperation::ADD;
        case Kdata::SelectionMode::SUBTRACT:  return Kutil::SelectionOperation::SUBTRACT;
        case Kdata::SelectionMode::INTERSECT: return Kutil::SelectionOperation::INTERSECT;
        default:                              return Kutil::SelectionOperation::REPLACE;
    }
}

void SelectionTool::cancel() {
    dragging = false;
    lassoPoints.clear();
}

void SelectionTool::update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                           bool canvasActivated, bool canvasActive, bool canvasReleased) {
    const Kdata::CanvasTool tool = state.tools.activeCanvasTool;
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const Kutil::RoiPoint mouseScreen{mouse.x, mouse.y};

    // Araç değişti veya Esc: yarım kalan sürükleme bırakılır.
    if (dragging && (tool != draggingTool || ImGui::IsKeyPressed(ImGuiKey_Escape, false))) {
        cancel();
        return;
    }

    if (canvasActivated) {
        dragging = true;
        draggingTool = tool;
        operation = currentOperation(state.tools.selectionCtx);
        startPoint = transform.screenToNormalized(mouseScreen);
        currentPoint = startPoint;
        lassoPoints.assign(1, startPoint);
        lastLassoScreen = mouseScreen;
    }

    if (!dragging) return;

    if (canvasActive) {
        currentPoint = transform.screenToNormalized(mouseScreen);
        if (tool == Kdata::CanvasTool::SELECT_FREE && screenDistance(mouseScreen, lastLassoScreen) >= LASSO_STEP_PIXELS) {
            lassoPoints.push_back(currentPoint);
            lastLassoScreen = mouseScreen;
        }
    }

    if (canvasReleased) {
        commit(state, transform);
        cancel();
    }
}

void SelectionTool::commit(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) {
    Kutil::SelectionShape shape;
    shape.operation = operation;

    const Kutil::RoiPoint startScreen = transform.normalizedToScreen(startPoint);
    const Kutil::RoiPoint endScreen = transform.normalizedToScreen(currentPoint);

    if (draggingTool == Kdata::CanvasTool::SELECT_RECTANGLE) {
        if (std::fabs(endScreen.x - startScreen.x) < CLICK_PIXELS || std::fabs(endScreen.y - startScreen.y) < CLICK_PIXELS) {
            // Tıklama: "yeni" modda seçimi kaldırır, diğer modlarda bir şey yapmaz.
            if (operation == Kutil::SelectionOperation::REPLACE) state.selection.clear();
            return;
        }
        // Dikdörtgen ekranda çizilir; döndürülmüş görünümde görüntüye köşe köşe taşınır.
        shape.points = {
            transform.screenToNormalized({startScreen.x, startScreen.y}),
            transform.screenToNormalized({endScreen.x, startScreen.y}),
            transform.screenToNormalized({endScreen.x, endScreen.y}),
            transform.screenToNormalized({startScreen.x, endScreen.y})
        };
    } else {
        lassoPoints.push_back(currentPoint);
        if (lassoPoints.size() < 3 || (screenDistance(startScreen, endScreen) < CLICK_PIXELS && lassoPoints.size() < 6)) {
            if (operation == Kutil::SelectionOperation::REPLACE) state.selection.clear();
            return;
        }
        shape.points = lassoPoints;
    }

    commitShape(state, std::move(shape));
}

void SelectionTool::commitShape(Kdata::WorkspaceStateData& state, Kutil::SelectionShape shape) {
    if (!shape.isValid()) return;
    if (shape.operation == Kutil::SelectionOperation::REPLACE) {
        state.selection.shapes.assign(1, std::move(shape));
        return;
    }
    // Seçim yokken ekleme yeni seçim gibi davranır; çıkarma ve kesişim boş kalır.
    if (!state.selection.hasSelection()) {
        if (shape.operation != Kutil::SelectionOperation::ADD) return;
        shape.operation = Kutil::SelectionOperation::REPLACE;
    }
    state.selection.shapes.push_back(std::move(shape));
}

void SelectionTool::draw(ImDrawList* drawList, const Kutil::CanvasTransform& transform) const {
    if (!dragging || drawList == nullptr) return;

    std::vector<ImVec2> screen;
    if (draggingTool == Kdata::CanvasTool::SELECT_RECTANGLE) {
        const Kutil::RoiPoint a = transform.normalizedToScreen(startPoint);
        const Kutil::RoiPoint b = transform.normalizedToScreen(currentPoint);
        screen = {ImVec2(a.x, a.y), ImVec2(b.x, a.y), ImVec2(b.x, b.y), ImVec2(a.x, b.y)};
        drawSelectionPath(drawList, screen, true);
    } else {
        screen.reserve(lassoPoints.size() + 1);
        for (const Kutil::RoiPoint& point : lassoPoints) screen.push_back(toImVec(transform.normalizedToScreen(point)));
        screen.push_back(toImVec(transform.normalizedToScreen(currentPoint)));
        drawSelectionPath(drawList, screen, false);

        // Kapanış çizgisi (bırakınca şekil buraya bağlanır)
        if (screen.size() >= 3) {
            drawList->AddLine(screen.back(), screen.front(), IM_COL32(255, 255, 255, 90), 1.0f);
        }
    }

    // Birleştirme işaretçisi: imlecin yanında seçim modu ikonu
    Icon badge = Icon::Select_New;
    switch (operation) {
        case Kutil::SelectionOperation::ADD:       badge = Icon::Select_Add; break;
        case Kutil::SelectionOperation::SUBTRACT:  badge = Icon::Select_Subtract; break;
        case Kutil::SelectionOperation::INTERSECT: badge = Icon::Select_Intersect; break;
        default: return;
    }
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const ImVec2 center(mouse.x + 20.0f, mouse.y + 18.0f);
    const float radius = 11.0f;
    const float iconHalf = 7.0f;
    drawList->AddCircleFilled(center, radius, SircaTheme::u32(SircaTheme::palette().accent));
    ToolboxUI::drawIcon(drawList, badge, ImVec2(center.x - iconHalf, center.y - iconHalf),
                        ImVec2(center.x + iconHalf, center.y + iconHalf),
                        SircaTheme::u32(SircaTheme::palette().onAccent));
}

} // namespace Kui
