#include "Presentation/PresentationShow.h"
#include "Platform/Locale.h"

#include "Presentation/PresentationFeature.h"

#include "Audio/AudioPlayer.h"
#include "Data/WorkspaceStateData.h"
#include "Theme/SircaTheme.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>

using Kcore::tr;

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

// Gerçek zaman (sn). ImGui'nin saati kare başında ilerler: sayfa yüklemesi uzun süren karede geride kalır,
// sonraki karede sıçrar; geçiş baştan atlardı.
double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr int MAX_TRANSITION_SIDE = 2560;   // 4K monitörde geçiş karesi küçük çizilip büyütülür (sayfa önizlemesi zaten 2048)

// Ekrandaki sayfa: hareketliyse o anki karesi.
unsigned int pageTexture(const Kdata::WorkspaceStateData& state) {
    return state.pages.motionTexture != 0 ? state.pages.motionTexture : state.project.proxyID;
}

bool pressed(ImGuiKey key) {
    return ImGui::IsKeyPressed(key, false);
}

} // namespace

void PresentationShow::start(Kdata::WorkspaceStateData& state, GLFWwindow* workspaceWindow, int fromIndex) {
    state.layers.maskEditing = false;   // maske örtüsü gösterimde görünmez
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
    // Geçişler baştan derlenir; ilk derleme bir saniyeyi bulabilir, gösterimin ortasında takılmasın.
    for (const Kdata::PageData& page : pages.pages) {
        if (const Krender::TransitionDefinition* definition = transitionOf(page); definition != nullptr) definition->prepare();
    }
    transitionArmed = false;
    transitionPlaying = false;
    pages.showBlank = true;
    go(state, std::clamp(fromIndex, 0, pages.count() - 1), true);
    std::cout << "[Sunum] Gosterim basladi (" << pages.count() << " sayfa)\n";
}

void PresentationShow::stop(Kdata::WorkspaceStateData& state) {
    if (!running) return;
    running = false;
    state.pages.showing = false;
    state.pages.showBlank = false;
    state.pages.transitionTexture = 0;
    state.pages.motionTexture = 0;
    motion.release();
    motionIndex = -1;
    transitionArmed = false;
    transitionPlaying = false;
    transition.release();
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

void PresentationShow::go(Kdata::WorkspaceStateData& state, int index, bool forward) {
    Kdata::PagesData& pages = state.pages;
    if (!pages.valid(index)) return;
    if (transitionPlaying) finishTransition(state);
    pendingIndex = index;
    // Sayfa değişince eski sayfanın dokusu yok olur; geçiş için şimdi kopyalanır. İlk sayfa siyahtan gelir.
    transitionArmed = false;
    if (forward && transitionOf(pages.pages[index]) != nullptr) {
        transitionArmed = currentIndex < 0
            ? transition.captureBlack(TransitionPlayer::Slot::FROM)
            : transition.capture(TransitionPlayer::Slot::FROM, pageTexture(state), static_cast<float>(state.project.projectWidth),
                                 static_cast<float>(state.project.projectHeight), &state.crop);
    }
    if (index != pages.activeIndex) pages.ask(Kdata::PageRequest::SWITCH_TO, index);
    else enterPage(state);
}

void PresentationShow::finishTransition(Kdata::WorkspaceStateData& state) {
    transitionPlaying = false;
    state.pages.transitionTexture = 0;
    pageStart = now();   // otomatik ilerlemenin süresi geçiş bitince başlar
}

void PresentationShow::renderTransition(Kdata::WorkspaceStateData& state) {
    Kdata::PagesData& pages = state.pages;
    if (!running || !transitionPlaying) return;
    const Kdata::PageData& page = pages.pages[pages.activeIndex];
    const Krender::TransitionDefinition* definition = transitionOf(page);
    int width = 0, height = 0;
    if (window != nullptr) glfwGetFramebufferSize(window, &width, &height);
    if (definition == nullptr || width <= 0 || height <= 0) {
        finishTransition(state);
        return;
    }
    if (transitionStart < 0.0) {
        if (!transition.capture(TransitionPlayer::Slot::TO, pageTexture(state), static_cast<float>(state.project.projectWidth),
                                static_cast<float>(state.project.projectHeight), &state.crop)) {
            finishTransition(state);
            return;
        }
        transitionStart = now();
    }
    const float progress = static_cast<float>((now() - transitionStart) / std::max(page.transition.duration, 0.05f));
    if (progress >= 1.0f) {
        finishTransition(state);
        return;
    }
    if (const int side = std::max(width, height); side > MAX_TRANSITION_SIDE) {
        width = std::max(1, static_cast<int>(static_cast<long long>(width) * MAX_TRANSITION_SIDE / side));
        height = std::max(1, static_cast<int>(static_cast<long long>(height) * MAX_TRANSITION_SIDE / side));
    }
    pages.transitionTexture = transition.render(*definition, page.transition, progress, width, height);
    if (pages.transitionTexture == 0) finishTransition(state);   // çekirdek hatası: doğrudan yeni sayfa
}

void PresentationShow::renderMotion(Kdata::WorkspaceStateData& state, AdjustmentPipeline& pipeline, const LayerStack& layerStack) {
    Kdata::PagesData& pages = state.pages;
    if (!running || currentIndex < 0 || currentIndex != pages.activeIndex) return;
    const Kdata::PageMotion& settings = pages.pages[currentIndex].motion;
    if (settings.kind == Kdata::PageMotionKind::NONE) return;
    if (motionIndex != currentIndex) {
        motionIndex = currentIndex;
        if (!motion.prepare(state, pipeline, layerStack)) motion.release();
        if (!transitionPlaying) pageStart = now();      // hazırlık hareketin başını yemesin
    }
    // Giriş geçişi sürerken ilk kare bekler.
    pages.motionTexture = motion.render(settings, transitionPlaying ? 0.0 : now() - pageStart);
}

void PresentationShow::enterPage(Kdata::WorkspaceStateData& state) {
    Kdata::PagesData& pages = state.pages;
    currentIndex = pages.activeIndex;
    pendingIndex = -1;
    pageStart = now();
    state.pages.showBlank = false;
    state.pages.motionTexture = 0;
    motionIndex = -1;
    transitionPlaying = transitionArmed;
    transitionArmed = false;
    transitionStart = -1.0;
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
        if (!PresentationFeature::available()) {
            pages.showRequested = false;
            pages.showFromCurrent = false;
            pages.showFromIndex = -1;
            if (keyStart) {
                state.documents.message = tr("Gösterim için Sunum eklentisi gerekli: Dosya › Sunum araçlarını ekle...");
                state.documents.messageError = false;
                state.documents.messageUntil = ImGui::GetTime() + 5.0;
            }
            player.update(false);
            return;
        }
        if ((pages.showRequested || keyStart) && !pages.pages.empty()) {
            const bool fromCurrent = pages.showRequested ? pages.showFromCurrent : io.KeyShift;
            const int fromIndex = pages.showRequested && pages.valid(pages.showFromIndex) ? pages.showFromIndex
                                  : fromCurrent ? pages.activeIndex : 0;
            pages.showFromCurrent = false;
            pages.showRequested = false;
            start(state, workspaceWindow, fromIndex);
        }
        pages.showRequested = false;
        pages.showFromIndex = -1;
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
        if (transitionPlaying) {
            finishTransition(state);   // geçiş sürerken basmak geçişi bitirir (sayfa atlanmaz)
            return;
        }
        if (currentIndex + 1 < pages.count()) go(state, currentIndex + 1, true);
        else if (pages.settings.loopShow) go(state, 0, true);
        else stop(state);
    };
    auto previous = [&]() {
        if (busy || currentIndex <= 0) return;
        go(state, currentIndex - 1, false);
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
        if (!busy) go(state, 0, false);
    } else if (pressed(ImGuiKey_End)) {
        if (!busy) go(state, pages.count() - 1, currentIndex < pages.count() - 1);
    } else if (io.MouseWheel != 0.0f) {
        if (io.MouseWheel < 0.0f) next();
        else previous();
    }
    if (!running) return;

    // Otomatik ilerleme
    const Kdata::PresentationSettings& settings = pages.settings;
    if (settings.autoAdvance > 0.0f && !busy && !transitionPlaying && currentIndex >= 0) {
        const bool timeUp = now() - pageStart >= settings.autoAdvance;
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
    if (state.pages.showBlank) {
        // ilk sayfa açılıyor
    } else if (state.pages.transitionTexture != 0) {
        drawList->AddImage((ImTextureID)(intptr_t)state.pages.transitionTexture, min, max, ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
    } else if (const unsigned int shown = state.pages.motionTexture != 0 ? state.pages.motionTexture : textureId; shown != 0) {
        drawList->AddImage((ImTextureID)(intptr_t)shown, imageMin, ImVec2(imageMin.x + imageSize.x, imageMin.y + imageSize.y),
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
    std::snprintf(text, sizeof(text), tr("%d / %d   ·   Ok tuşları: geç   ·   Esc: çık"), pages.activeIndex + 1, pages.count());
    const ImVec2 size = ImGui::CalcTextSize(text);
    const ImVec2 pos(max.x - size.x - 24.0f, max.y - size.y - 18.0f);
    drawList->AddRectFilled(ImVec2(pos.x - 10.0f, pos.y - 6.0f), ImVec2(pos.x + size.x + 10.0f, pos.y + size.y + 6.0f),
                            IM_COL32(0, 0, 0, 150), 8.0f);
    drawList->AddText(pos, IM_COL32(255, 255, 255, 200), text);
}

} // namespace Kui
