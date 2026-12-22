#include "Presentation/PresentationShow.h"

#include "Audio/AudioPlayer.h"
#include "Data/WorkspaceStateData.h"
#include "Theme/SircaTheme.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cstdio>
#include <iostream>

namespace Kui {

namespace {

constexpr double CURSOR_HIDE_AFTER = 2.0;   // sn: fare durunca imleç ve ipucu gizlenir

// Pencerenin merkezinin bulunduğu monitörün tam alanı.
bool monitorRect(GLFWwindow* window, int& x, int& y, int& width, int& height) {
    int wx = 0, wy = 0, ww = 0, wh = 0;
    glfwGetWindowPos(window, &wx, &wy);
    glfwGetWindowSize(window, &ww, &wh);
    const int cx = wx + ww / 2;
    const int cy = wy + wh / 2;
    int count = 0;
    GLFWmonitor** monitors = glfwGetMonitors(&count);
    GLFWmonitor* chosen = count > 0 ? monitors[0] : nullptr;
    for (int i = 0; i < count; ++i) {
        int mx = 0, my = 0;
        glfwGetMonitorPos(monitors[i], &mx, &my);
        const GLFWvidmode* mode = glfwGetVideoMode(monitors[i]);
        if (mode == nullptr) continue;
        if (cx >= mx && cx < mx + mode->width && cy >= my && cy < my + mode->height) {
            chosen = monitors[i];
            break;
        }
    }
    if (chosen == nullptr) return false;
    const GLFWvidmode* mode = glfwGetVideoMode(chosen);
    if (mode == nullptr) return false;
    glfwGetMonitorPos(chosen, &x, &y);
    width = mode->width;
    height = mode->height;
    return true;
}

bool pressed(ImGuiKey key) {
    return ImGui::IsKeyPressed(key, false);
}

} // namespace

void PresentationShow::start(Kdata::WorkspaceStateData& state, GLFWwindow* workspaceWindow, int fromIndex) {
    Kdata::PagesData& pages = state.pages;
    if (pages.pages.empty() || workspaceWindow == nullptr) return;
    running = true;
    pages.showing = true;
    pages.settingsOpen = false;
    projectId = state.project.id;
    currentIndex = -1;
    pendingIndex = -1;
    waitingAfterAudio = false;

    // Pencere monitörü kaplar (çıkışta eski yerine döner).
    window = workspaceWindow;
    wasMaximized = glfwGetWindowAttrib(window, GLFW_MAXIMIZED) != 0;
    if (wasMaximized) glfwRestoreWindow(window);
    glfwGetWindowPos(window, &savedX, &savedY);
    glfwGetWindowSize(window, &savedWidth, &savedHeight);
    int mx = 0, my = 0, mw = 0, mh = 0;
    if (monitorRect(window, mx, my, mw, mh)) {
        // Monitörü birebir kaplayan kenarsız OpenGL penceresinde sürücü "tam ekran" sunuma geçer; çok
        // pencereli (ImGui viewport) çizimde ekran eski karede donabiliyor. 1 piksel taşırmak bunu önler.
        glfwSetWindowPos(window, mx, my);
        glfwSetWindowSize(window, mw, mh + 1);
    }

    AudioPlayer& player = AudioPlayer::instance();
    player.stop(AudioPlayer::Channel::PREVIEW);
    const Kdata::PresentationSettings& settings = pages.settings;
    if (!settings.musicPath.empty()) {
        player.play(AudioPlayer::Channel::MUSIC, settings.musicPath, settings.musicVolume, settings.musicLoop);
    }
    go(state, std::clamp(fromIndex, 0, pages.count() - 1));
    std::cout << "[Sunum] Gosterim basladi (" << pages.count() << " sayfa)\n";
}

void PresentationShow::stop(Kdata::WorkspaceStateData& state) {
    if (!running) return;
    running = false;
    state.pages.showing = false;
    AudioPlayer::instance().stopAll();
    if (window != nullptr) {
        glfwSetWindowPos(window, savedX, savedY);
        glfwSetWindowSize(window, savedWidth, savedHeight);
        if (wasMaximized) glfwMaximizeWindow(window);
    }
    window = nullptr;
    ImGui::SetMouseCursor(ImGuiMouseCursor_Arrow);
    std::cout << "[Sunum] Gosterim bitti\n";
}

void PresentationShow::go(Kdata::WorkspaceStateData& state, int index) {
    Kdata::PagesData& pages = state.pages;
    if (!pages.valid(index)) return;
    pendingIndex = index;
    if (index != pages.activeIndex) pages.ask(Kdata::PageRequest::SWITCH_TO, index);
}

void PresentationShow::enterPage(Kdata::WorkspaceStateData& state) {
    const Kdata::PagesData& pages = state.pages;
    currentIndex = pages.activeIndex;
    pendingIndex = -1;
    pageStart = ImGui::GetTime();
    waitingAfterAudio = false;
    AudioPlayer& player = AudioPlayer::instance();
    const Kdata::PageData& page = pages.pages[currentIndex];
    if (page.audioPath.empty()) {
        player.stop(AudioPlayer::Channel::PAGE);
    } else {
        player.play(AudioPlayer::Channel::PAGE, page.audioPath, page.audioVolume, false);
    }
}

void PresentationShow::update(Kdata::WorkspaceStateData& state, GLFWwindow* workspaceWindow) {
    Kdata::PagesData& pages = state.pages;
    AudioPlayer& player = AudioPlayer::instance();
    const ImGuiIO& io = ImGui::GetIO();

    if (!running) {
        // Kısayol: F5 baştan, Shift+F5 bu sayfadan (metin yazılırken değil).
        const bool keyStart = pages.presentation && !io.WantTextInput && pressed(ImGuiKey_F5);
        if ((pages.showRequested || keyStart) && !pages.pages.empty()) {
            const bool fromCurrent = pages.showRequested ? pages.showFromCurrent : io.KeyShift;
            pages.showFromCurrent = false;
            pages.showRequested = false;
            start(state, workspaceWindow, fromCurrent ? pages.activeIndex : 0);
        }
        pages.showRequested = false;
        player.update(false);
        return;
    }

    if (state.project.id != projectId || pages.pages.empty()) {
        stop(state);
        return;
    }

    // Sayfa geçişi tamamlandı mı (istek kare başında işlenir).
    if (pages.request == Kdata::PageRequest::NONE && pages.activeIndex != currentIndex &&
        (pendingIndex < 0 || pendingIndex == pages.activeIndex)) {
        enterPage(state);
    }
    const bool busy = pendingIndex >= 0 || pages.request != Kdata::PageRequest::NONE;

    auto next = [&]() {
        if (busy) return;
        if (currentIndex + 1 < pages.count()) go(state, currentIndex + 1);
        else if (pages.settings.loopShow) go(state, 0);
        else stop(state);
    };
    auto previous = [&]() {
        if (busy || currentIndex <= 0) return;
        go(state, currentIndex - 1);
    };

    if (pressed(ImGuiKey_Escape)) {
        stop(state);
        return;
    }
    if (pressed(ImGuiKey_RightArrow) || pressed(ImGuiKey_DownArrow) || pressed(ImGuiKey_Space) ||
        pressed(ImGuiKey_PageDown) || pressed(ImGuiKey_Enter) || pressed(ImGuiKey_KeypadEnter) ||
        ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        next();
    } else if (pressed(ImGuiKey_LeftArrow) || pressed(ImGuiKey_UpArrow) || pressed(ImGuiKey_PageUp) ||
               pressed(ImGuiKey_Backspace) || ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        previous();
    } else if (pressed(ImGuiKey_Home)) {
        if (!busy) go(state, 0);
    } else if (pressed(ImGuiKey_End)) {
        if (!busy) go(state, pages.count() - 1);
    } else if (io.MouseWheel != 0.0f) {
        if (io.MouseWheel < 0.0f) next();
        else previous();
    }
    if (!running) return;

    // Otomatik ilerleme
    const Kdata::PresentationSettings& settings = pages.settings;
    if (settings.autoAdvance > 0.0f && !busy && currentIndex >= 0) {
        const bool timeUp = ImGui::GetTime() - pageStart >= settings.autoAdvance;
        const bool audioDone = !settings.advanceAfterAudio || !player.isPlaying(AudioPlayer::Channel::PAGE);
        if (timeUp && audioDone) next();
    }
    if (running) player.update(settings.duckMusic);
}

void PresentationShow::draw(Kdata::WorkspaceStateData& state, unsigned int textureId, const ImVec2& min, const ImVec2& max,
                            ImDrawList* drawList) {
    drawList->AddRectFilled(min, max, IM_COL32(0, 0, 0, 255));

    // Kırpılmış bölge, en-boy oranı korunarak alanın ortasına sığdırılır (doku dikey çevrik: v = 1 - y).
    const Kdata::CropData& crop = state.crop;
    const bool cropped = crop.isCropped();
    const float left = cropped ? crop.left : 0.0f, top = cropped ? crop.top : 0.0f;
    const float right = cropped ? crop.right : 1.0f, bottom = cropped ? crop.bottom : 1.0f;
    const float visibleWidth = std::max(state.project.projectWidth, 1) * (right - left);
    const float visibleHeight = std::max(state.project.projectHeight, 1) * (bottom - top);
    const float areaWidth = max.x - min.x, areaHeight = max.y - min.y;
    const float scale = std::min(areaWidth / std::max(visibleWidth, 1.0f), areaHeight / std::max(visibleHeight, 1.0f));
    const ImVec2 imageSize(visibleWidth * scale, visibleHeight * scale);
    const ImVec2 imageMin(min.x + (areaWidth - imageSize.x) * 0.5f, min.y + (areaHeight - imageSize.y) * 0.5f);
    if (textureId != 0) {
        drawList->AddImage((ImTextureID)(intptr_t)textureId, imageMin, ImVec2(imageMin.x + imageSize.x, imageMin.y + imageSize.y),
                           ImVec2(left, 1.0f - top), ImVec2(right, 1.0f - bottom));
    }
    static bool logged = false;   // ilk gösterimde alan (tanı için)
    if (!logged) {
        std::cout << "[Sunum] Gosterim alani " << min.x << "," << min.y << " " << areaWidth << "x" << areaHeight << "\n";
        logged = true;
    }

    // Fare durunca imleç ve sayaç gizlenir.
    static double lastMove = 0.0;
    const ImGuiIO& io = ImGui::GetIO();
    if (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f) lastMove = ImGui::GetTime();
    const bool idle = ImGui::GetTime() - lastMove > CURSOR_HIDE_AFTER;
    if (idle) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_None);
        return;
    }
    const Kdata::PagesData& pages = state.pages;
    char text[96];
    std::snprintf(text, sizeof(text), "%d / %d   ·   Ok tuşları: geç   ·   Esc: çık", pages.activeIndex + 1, pages.count());
    const ImVec2 size = ImGui::CalcTextSize(text);
    const ImVec2 pos(max.x - size.x - 24.0f, max.y - size.y - 18.0f);
    drawList->AddRectFilled(ImVec2(pos.x - 10.0f, pos.y - 6.0f), ImVec2(pos.x + size.x + 10.0f, pos.y + size.y + 6.0f),
                            IM_COL32(0, 0, 0, 150), 8.0f);
    drawList->AddText(pos, IM_COL32(255, 255, 255, 200), text);
}

} // namespace Kui
