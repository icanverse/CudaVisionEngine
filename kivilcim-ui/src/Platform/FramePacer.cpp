#include "Platform/FramePacer.h"

#include "imgui.h"
#include "imgui_internal.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif

#include <GLFW/glfw3.h>

#include <algorithm>
#include <chrono>
#include <thread>

namespace Kui {

namespace {

constexpr double IDLE_AFTER_SECONDS = 2.0;      // son girdiden sonra
constexpr double IDLE_RATE = 30.0;
constexpr double BACKGROUND_RATE = 15.0;        // başka program öndeyken
constexpr double MINIMIZED_RATE = 10.0;
constexpr int MINIMUM_REFRESH = 60;

// Backend geri çağrıları ImGui kuyruğuna olay ekledi mi (fare, tuş, tekerlek, odak)?
ImU32 inputCounter() {
    return ImGui::GetCurrentContext()->InputEventsNextEventId;
}

int highestRefreshRate() {
    int count = 0;
    GLFWmonitor** monitors = glfwGetMonitors(&count);
    int rate = MINIMUM_REFRESH;
    for (int i = 0; i < count; ++i) {
        if (const GLFWvidmode* mode = glfwGetVideoMode(monitors[i])) rate = std::max(rate, mode->refreshRate);
    }
    return rate;
}

} // namespace

FramePacer::FramePacer() {
#ifdef _WIN32
    timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#endif
}

FramePacer::~FramePacer() {
#ifdef _WIN32
    if (timer != nullptr) CloseHandle(timer);
#endif
}

void FramePacer::sleepUntil(double time) {
    const double seconds = time - glfwGetTime();
    if (seconds <= 0.0) return;
#ifdef _WIN32
    if (timer != nullptr) {
        LARGE_INTEGER due;
        due.QuadPart = -static_cast<LONGLONG>(seconds * 1.0e7);   // 100 ns birimiyle, göreli
        if (due.QuadPart < 0 && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) {
            WaitForSingleObject(timer, 1000);
            return;
        }
    }
#endif
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
}

double FramePacer::frameSeconds(GLFWwindow* mainWindow, bool fullRate, double now) const {
    const double full = 1.0 / highestRefreshRate();
    if (fullRate || ImGui::IsAnyMouseDown() || now - lastInput < IDLE_AFTER_SECONDS) return full;

    bool focused = false;
    bool visible = false;
    for (const ImGuiViewport* viewport : ImGui::GetPlatformIO().Viewports) {
        GLFWwindow* window = static_cast<GLFWwindow*>(viewport->PlatformHandle);
        if (window == nullptr) window = viewport == ImGui::GetMainViewport() ? mainWindow : nullptr;
        if (window == nullptr) continue;
        focused |= glfwGetWindowAttrib(window, GLFW_FOCUSED) != 0;
        visible |= glfwGetWindowAttrib(window, GLFW_VISIBLE) != 0 && glfwGetWindowAttrib(window, GLFW_ICONIFIED) == 0;
    }
    if (!visible) return 1.0 / MINIMIZED_RATE;
    return 1.0 / (focused ? IDLE_RATE : BACKGROUND_RATE);
}

void FramePacer::wait(GLFWwindow* mainWindow, bool fullRate) {
    const double start = glfwGetTime();
    const double seconds = frameSeconds(mainWindow, fullRate, start);
    const double activeSeconds = 1.0 / highestRefreshRate();
    nextFrame = std::clamp(nextFrame + seconds, start, start + seconds);

    ImU32 seen = inputCounter();
    if (seconds > activeSeconds) {
        // Boşta: olay beklenir; girdi gelince kare hemen çizilir.
        for (double now = start; now < nextFrame && inputCounter() == seen; now = glfwGetTime()) {
            glfwWaitEventsTimeout(nextFrame - now);
        }
    } else {
        sleepUntil(nextFrame);
    }
    glfwPollEvents();
    if (inputCounter() != seen) {
        lastInput = glfwGetTime();
        nextFrame = std::min(nextFrame, lastInput);
    }
}

} // namespace Kui
