#include "Platform/UiScale.h"

#include "Platform/DisplayScale.h"

#include "imgui.h"
#include "imgui_internal.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace Kui {

namespace {

// Sıkı / orta / büyük. Panel ölçüleri (15 birim yazı) ferah tasarlandı; sıkı boyut %100 ekranda 12 piksel yazı verir.
constexpr float SIZE_FACTORS[] = {0.75f, 0.88f, 1.0f};
constexpr float MIN_SCALE = 0.8f;   // en küçük yazı (13 birim) okunur kalsın

float scale = 1.0f;
float sizeFactor = SIZE_FACTORS[0];
ImU32 nextEventId = 1;              // bundan küçük kimlikli fare olayları çevrildi
ImGuiPlatformIO backend;            // GLFW backend'inin özgün işlevleri (gerçek piksel)

ImVec2 times(const ImVec2& value, float factor) {
    return ImVec2(value.x * factor, value.y * factor);
}

ImVec2 roundedPixels(const ImVec2& logical) {
    return ImVec2(std::round(logical.x * scale), std::round(logical.y * scale));
}

float wantedScale(GLFWwindow* window) {
    return std::max(MIN_SCALE, Kcore::DisplayScale::of(window) * sizeFactor);
}

// ImGui konum ve boyutu tam sayıya keser; kesirli ölçekte bu, bir mantıksal birimden küçük fark doğurur.
// Pencere zaten oradaysa dokunulmaz: yoksa her karede birkaç piksel kayar, büyütülmüş pencere küçülürdü.
bool alreadyThere(const ImVec2& current, const ImVec2& target) {
    const float tolerance = scale != 1.0f ? scale + 0.5f : 0.5f;
    return std::fabs(current.x - target.x) < tolerance && std::fabs(current.y - target.y) < tolerance;
}

void createWindow(ImGuiViewport* viewport) {
    const ImVec2 position = viewport->Pos;
    const ImVec2 size = viewport->Size;
    viewport->Pos = roundedPixels(position);
    viewport->Size = roundedPixels(size);
    backend.Platform_CreateWindow(viewport);
    viewport->Pos = position;
    viewport->Size = size;
}

ImVec2 getWindowPos(ImGuiViewport* viewport) {
    return times(backend.Platform_GetWindowPos(viewport), 1.0f / scale);
}

void setWindowPos(ImGuiViewport* viewport, ImVec2 position) {
    const ImVec2 target = roundedPixels(position);
    if (!alreadyThere(backend.Platform_GetWindowPos(viewport), target)) backend.Platform_SetWindowPos(viewport, target);
}

ImVec2 getWindowSize(ImGuiViewport* viewport) {
    return times(backend.Platform_GetWindowSize(viewport), 1.0f / scale);
}

void setWindowSize(ImGuiViewport* viewport, ImVec2 size) {
    const ImVec2 target = roundedPixels(size);
    if (!alreadyThere(backend.Platform_GetWindowSize(viewport), target)) backend.Platform_SetWindowSize(viewport, target);
}

ImVec2 getFramebufferScale(ImGuiViewport* viewport) {
    return times(backend.Platform_GetWindowFramebufferScale(viewport), scale);
}

// Giriş yöntemi (IME) penceresi yazı imlecinin yanında açılır.
void setImeData(ImGuiContext* context, ImGuiViewport* viewport, ImGuiPlatformImeData* data) {
    ImGuiPlatformImeData scaled = *data;
    scaled.InputPos = ImVec2(viewport->Pos.x + (data->InputPos.x - viewport->Pos.x) * scale,
                             viewport->Pos.y + (data->InputPos.y - viewport->Pos.y) * scale);
    scaled.InputLineHeight = data->InputLineHeight * scale;
    backend.Platform_SetImeDataFn(context, viewport, &scaled);
}

// Ölçek değişince pencereler ekranda aynı yerde ve boyutta kalır; içerikleri yeni ölçekle dizilir.
void changeScale(float newScale) {
    ImGuiContext& g = *ImGui::GetCurrentContext();
    const float ratio = scale / newScale;
    for (ImGuiWindow* window : g.Windows) {
        window->Pos = times(window->Pos, ratio);
        window->Size = times(window->Size, ratio);
        window->SizeFull = times(window->SizeFull, ratio);
    }
    for (ImGuiViewportP* viewport : g.Viewports) {
        viewport->Pos = times(viewport->Pos, ratio);
        viewport->Size = times(viewport->Size, ratio);
        viewport->LastPos = times(viewport->LastPos, ratio);
        viewport->LastPlatformPos = times(viewport->LastPlatformPos, ratio);
        viewport->LastPlatformSize = times(viewport->LastPlatformSize, ratio);
        viewport->LastRendererSize = times(viewport->LastRendererSize, ratio);
    }
    if (ImGui::IsMousePosValid(&g.IO.MousePos)) g.IO.MousePos = times(g.IO.MousePos, ratio);
    if (ImGui::IsMousePosValid(&g.IO.MousePosPrev)) g.IO.MousePosPrev = times(g.IO.MousePosPrev, ratio);
    scale = newScale;
}

} // namespace

void UiScale::install(GLFWwindow* mainWindow) {
    ImGuiPlatformIO& platform = ImGui::GetPlatformIO();
    scale = wantedScale(mainWindow);
    nextEventId = ImGui::GetCurrentContext()->InputEventsNextEventId;

    backend.Platform_CreateWindow = platform.Platform_CreateWindow;
    backend.Platform_GetWindowPos = platform.Platform_GetWindowPos;
    backend.Platform_SetWindowPos = platform.Platform_SetWindowPos;
    backend.Platform_GetWindowSize = platform.Platform_GetWindowSize;
    backend.Platform_SetWindowSize = platform.Platform_SetWindowSize;
    backend.Platform_GetWindowFramebufferScale = platform.Platform_GetWindowFramebufferScale;
    backend.Platform_SetImeDataFn = platform.Platform_SetImeDataFn;

    platform.Platform_CreateWindow = createWindow;
    platform.Platform_GetWindowPos = getWindowPos;
    platform.Platform_SetWindowPos = setWindowPos;
    platform.Platform_GetWindowSize = getWindowSize;
    platform.Platform_SetWindowSize = setWindowSize;
    platform.Platform_GetWindowFramebufferScale = getFramebufferScale;
    if (backend.Platform_SetImeDataFn != nullptr) platform.Platform_SetImeDataFn = setImeData;
}

void UiScale::beginFrame(GLFWwindow* activeWindow) {
    ImGuiContext& g = *ImGui::GetCurrentContext();

    // Pencere sürüklenirken ölçek değişmez (fare bırakılınca uyarlanır).
    const float wanted = wantedScale(activeWindow);
    if (std::fabs(wanted - scale) > 0.001f && !ImGui::IsAnyMouseDown()) changeScale(wanted);

    // Backend bu değerleri her karede gerçek pikselle yeniden doldurur.
    g.IO.DisplaySize = times(g.IO.DisplaySize, 1.0f / scale);
    g.IO.DisplayFramebufferScale = times(g.IO.DisplayFramebufferScale, scale);
    for (ImGuiPlatformMonitor& monitor : g.PlatformIO.Monitors) {
        monitor.MainPos = times(monitor.MainPos, 1.0f / scale);
        monitor.MainSize = times(monitor.MainSize, 1.0f / scale);
        monitor.WorkPos = times(monitor.WorkPos, 1.0f / scale);
        monitor.WorkSize = times(monitor.WorkSize, 1.0f / scale);
    }

    // Kuyrukta önceki kareden kalan olaylar bir kez çevrilir.
    for (ImGuiInputEvent& event : g.InputEventsQueue) {
        if (event.EventId < nextEventId || event.Type != ImGuiInputEventType_MousePos) continue;
        if (event.MousePos.PosX == -FLT_MAX || event.MousePos.PosY == -FLT_MAX) continue;
        event.MousePos.PosX /= scale;
        event.MousePos.PosY /= scale;
    }
    nextEventId = g.InputEventsNextEventId;
}

void UiScale::setSize(int interfaceSize) {
    sizeFactor = SIZE_FACTORS[std::clamp(interfaceSize, 0, 2)];
}

float UiScale::value() {
    return scale;
}

int UiScale::toPixels(float logical) {
    return static_cast<int>(std::lround(logical * scale));
}

} // namespace Kui
