#include "Platform/WindowResizer.h"

#include "Platform/UiScale.h"

#include "imgui.h"
#include "imgui_internal.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define GLFW_EXPOSE_NATIVE_WIN32
#endif

#include <GLFW/glfw3.h>
#ifdef _WIN32
#include <GLFW/glfw3native.h>
#endif

#include <algorithm>
#include <cmath>

namespace Kui {

namespace {

// Mantıksal birim (UiScale ile ekran pikseline çevrilir).
constexpr float EDGE_WIDTH = 5.0f;
constexpr float CORNER_SIZE = 14.0f;
constexpr float MIN_WIDTH = 940.0f;
constexpr float MIN_HEIGHT = 560.0f;

} // namespace

WindowResizer::~WindowResizer() {
    for (GLFWcursor* cursor : {horizontalCursor, verticalCursor, cornerDownCursor, cornerUpCursor}) {
        if (cursor != nullptr) glfwDestroyCursor(cursor);
    }
}

int WindowResizer::edgesAt(GLFWwindow* window) {
    if (glfwGetWindowAttrib(window, GLFW_HOVERED) == 0) return NONE;
    double x = 0.0, y = 0.0;
    int width = 0, height = 0;
    glfwGetCursorPos(window, &x, &y);
    glfwGetWindowSize(window, &width, &height);
    if (x < 0.0 || y < 0.0 || x >= width || y >= height) return NONE;

    const int edge = UiScale::toPixels(EDGE_WIDTH);
    const int corner = UiScale::toPixels(CORNER_SIZE);
    if (x >= edge && x < width - edge && y >= edge && y < height - edge) return NONE;
    int edges = NONE;
    if (x < corner && (x < edge || y < edge || y >= height - edge)) edges |= LEFT;
    if (x >= width - corner && (x >= width - edge || y < edge || y >= height - edge)) edges |= RIGHT;
    if (y < corner && (y < edge || x < edge || x >= width - edge)) edges |= TOP;
    if (y >= height - corner && (y >= height - edge || x < edge || x >= width - edge)) edges |= BOTTOM;
    return edges;
}

void WindowResizer::showCursor(GLFWwindow* window, int edges) {
    if (edges == shownEdges) return;
    shownEdges = edges;
#ifdef GLFW_RESIZE_NWSE_CURSOR
    constexpr int DOWN = GLFW_RESIZE_NWSE_CURSOR;
    constexpr int UP = GLFW_RESIZE_NESW_CURSOR;
#else
    constexpr int DOWN = GLFW_HRESIZE_CURSOR;   // GLFW 3.3'te köşe imleci yok
    constexpr int UP = GLFW_HRESIZE_CURSOR;
#endif
    GLFWcursor* shown = defaultCursor;
    const auto use = [&shown](GLFWcursor*& cursor, int shape) {
        if (cursor == nullptr) cursor = glfwCreateStandardCursor(shape);
        shown = cursor;
    };
    if (edges == (LEFT | TOP) || edges == (RIGHT | BOTTOM)) use(cornerDownCursor, DOWN);
    else if (edges == (RIGHT | TOP) || edges == (LEFT | BOTTOM)) use(cornerUpCursor, UP);
    else if ((edges & (LEFT | RIGHT)) != 0) use(horizontalCursor, GLFW_HRESIZE_CURSOR);
    else if (edges != NONE) use(verticalCursor, GLFW_VRESIZE_CURSOR);
    glfwSetCursor(window, shown);
}

void WindowResizer::drag(GLFWwindow* window) const {
    double cursorX = 0.0, cursorY = 0.0;
    int windowX = 0, windowY = 0, width = 0, height = 0;
    glfwGetCursorPos(window, &cursorX, &cursorY);
    glfwGetWindowPos(window, &windowX, &windowY);
    glfwGetWindowSize(window, &width, &height);
    const int deltaX = static_cast<int>(std::lround(windowX + cursorX - startCursorX));
    const int deltaY = static_cast<int>(std::lround(windowY + cursorY - startCursorY));

    // Pencere zaten en küçük boyutun altındaysa sürükleme onu büyütmeye zorlamaz.
    const int minWidth = std::min(startWidth, UiScale::toPixels(MIN_WIDTH));
    const int minHeight = std::min(startHeight, UiScale::toPixels(MIN_HEIGHT));
    int newX = startX, newY = startY, newWidth = startWidth, newHeight = startHeight;
    if (activeEdges & RIGHT) newWidth = std::max(minWidth, startWidth + deltaX);
    if (activeEdges & BOTTOM) newHeight = std::max(minHeight, startHeight + deltaY);
    if (activeEdges & LEFT) {
        newWidth = std::max(minWidth, startWidth - deltaX);
        newX = startX + startWidth - newWidth;
    }
    if (activeEdges & TOP) {
        newHeight = std::max(minHeight, startHeight - deltaY);
        newY = startY + startHeight - newHeight;
    }
    if (newX == windowX && newY == windowY && newWidth == width && newHeight == height) return;
#ifdef _WIN32
    // Konum ve boyut birlikte: sol / üst kenar sürüklenirken karşı kenar titremez.
    SetWindowPos(glfwGetWin32Window(window), nullptr, newX, newY, newWidth, newHeight, SWP_NOZORDER | SWP_NOACTIVATE);
#else
    glfwSetWindowPos(window, newX, newY);
    glfwSetWindowSize(window, newWidth, newHeight);
#endif
}

void WindowResizer::update(GLFWwindow* window, bool enabled) {
    const ImGuiID id = ImHashStr("##WindowResizer");
    enabled = enabled && glfwGetWindowAttrib(window, GLFW_MAXIMIZED) == 0;

    if (activeEdges != NONE) {
        if (enabled && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ImGui::KeepAliveID(id);
            ImGui::SetHoveredID(id);
            drag(window);
            return;
        }
        activeEdges = NONE;
        if (ImGui::GetActiveID() == id) ImGui::ClearActiveID();
    }

    const bool free = enabled && ImGui::GetActiveID() == 0 && !ImGui::IsMouseDragging(ImGuiMouseButton_Left);
    const int edges = free ? edgesAt(window) : NONE;
    showCursor(window, edges);
    if (edges == NONE) return;

    ImGui::SetHoveredID(id);
    if (!ImGui::IsMouseClicked(ImGuiMouseButton_Left)) return;
    ImGui::SetActiveID(id, nullptr);
    activeEdges = edges;
    glfwGetWindowPos(window, &startX, &startY);
    glfwGetWindowSize(window, &startWidth, &startHeight);
    glfwGetCursorPos(window, &startCursorX, &startCursorY);
    startCursorX += startX;
    startCursorY += startY;
}

} // namespace Kui
