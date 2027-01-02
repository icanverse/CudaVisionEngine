#include "Workspace.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "Layers/ToolboxIconButton.h"
#include "Platform/UiScale.h"
#include "Theme/SircaTheme.h"
#include "Presentation/PresentationShow.h"
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

namespace {

    void synchronizeWorkspaceViewport(GLFWwindow* workspaceWindow, ImGuiViewport* workspaceViewport) {
        if (workspaceWindow == nullptr || workspaceViewport == nullptr) return;

        int windowScreenX = 0;
        int windowScreenY = 0;
        glfwGetWindowPos(workspaceWindow, &windowScreenX, &windowScreenY);

        const ImVec2 actualWindowPosition(
            Kui::UiScale::toLogical(windowScreenX),
            Kui::UiScale::toLogical(windowScreenY)
        );

        workspaceViewport->Pos = actualWindowPosition;
        ImGui::SetWindowPos(actualWindowPosition, ImGuiCond_Always);
    }

    // Pencere kare ortasında boyutlanınca (Büyüt / Eski boyut, gösterime giriş / çıkış) Windows olayı eşzamanlı
    // gönderir; ImGui isteği kare sonunda işlemeden siler ve ImGui penceresi eski boyutta kalır (büyütülmüş
    // pencerede içerik ~1366x768'de kalıp çevresi siyah görünüyordu). Boyut GLFW'den alınır.
    void synchronizeWorkspaceSize(GLFWwindow* workspaceWindow, ImGuiViewport* workspaceViewport, int width, int height) {
        if (workspaceWindow == nullptr || workspaceViewport == nullptr || width <= 0 || height <= 0) return;
        const ImVec2 size(Kui::UiScale::toLogical(width), Kui::UiScale::toLogical(height));
        workspaceViewport->Size = size;
        ImGui::SetWindowSize(size, ImGuiCond_Always);
    }

    // Kare başında ImGui penceresi ile işletim sistemi penceresi aynı boyutta olmalıdır: ImGui'nin kenardan
    // boyutlaması kare sonunda GLFW'ye yazılır. Yazılmadıysa (pencere isteği almadı) içerik tek başına küçülür;
    // bu durumda işletim sistemi penceresinin boyutu geçerlidir.
    void followPlatformSize(const ImGuiWindow* window) {
        GLFWwindow* handle = window != nullptr && window->ViewportOwned && window->Viewport != nullptr
            ? static_cast<GLFWwindow*>(window->Viewport->PlatformHandle) : nullptr;
        if (handle == nullptr || glfwGetWindowAttrib(handle, GLFW_ICONIFIED) != 0) return;
        int width = 0;
        int height = 0;
        glfwGetWindowSize(handle, &width, &height);
        if (width <= 0 || height <= 0) return;
        const ImVec2 size(Kui::UiScale::toLogical(width), Kui::UiScale::toLogical(height));
        const float tolerance = Kui::UiScale::value() != 1.0f ? 1.01f : 0.5f;   // ImGui boyutu tam sayıya keser
        if (std::abs(window->Size.x - size.x) > tolerance || std::abs(window->Size.y - size.y) > tolerance) {
            ImGui::SetNextWindowSize(size, ImGuiCond_Always);
        }
    }

    // Açılış dikdörtgeni ekranın kullanılabilir alanına sığdırılır (büyük ölçekte ekran, mantıksal birimle küçüktür).
    void fitToScreen(ImVec2& position, ImVec2& size) {
        constexpr float SCREEN_MARGIN = 16.0f;
        for (const ImGuiPlatformMonitor& monitor : ImGui::GetPlatformIO().Monitors) {
            const ImVec2 end(monitor.MainPos.x + monitor.MainSize.x, monitor.MainPos.y + monitor.MainSize.y);
            if (position.x < monitor.MainPos.x || position.y < monitor.MainPos.y || position.x >= end.x || position.y >= end.y) continue;
            size.x = std::min(size.x, monitor.WorkSize.x - 2.0f * SCREEN_MARGIN);
            size.y = std::min(size.y, monitor.WorkSize.y - 2.0f * SCREEN_MARGIN);
            position.x = std::min(position.x, monitor.WorkPos.x + monitor.WorkSize.x - SCREEN_MARGIN - size.x);
            position.y = std::min(position.y, monitor.WorkPos.y + monitor.WorkSize.y - SCREEN_MARGIN - size.y);
            return;
        }
    }

} // namespace

Workspace::Workspace() {
}

void Workspace::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    // Güvenlik kontrolü: State yoksa veya geçerli bir proje başlatılmadıysa çizme
    if (!state || (state->project.id == 0 && state->project.name.empty())) {
        return;
    }

    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    ImGuiWindowClass windowClass;
    windowClass.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge | ImGuiViewportFlags_NoDecoration;
    windowClass.ViewportFlagsOverrideClear = ImGuiViewportFlags_NoRendererClear;

    ImGui::SetNextWindowClass(&windowClass);
    ImVec2 openPosition(100.0f, 100.0f);
    ImVec2 openSize(displayWidth * 1.24f, displayHeight * 1.24f);
    fitToScreen(openPosition, openSize);
    ImGui::SetNextWindowPos(openPosition, ImGuiCond_Appearing);
    ImGui::SetNextWindowSize(openSize, ImGuiCond_Appearing);

    ImGuiWindowFlags workspaceFlags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse;

    ImGui::PushStyleColor(ImGuiCol_WindowBg, palette.workspaceBottom);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);

    // Başlığı State üzerinden çekiyoruz
    const std::string windowTitle = "Kivilcim Editor - " + state->project.name + "###Workspace_Main";

    bool closeWorkspace = false;

    if (const ImGuiWindow* previous = ImGui::FindWindowByName(windowTitle.c_str()); previous != nullptr && previous->WasActive) {
        followPlatformSize(previous);
        // Büyütülmüş pencere kenarından boyutlanmaz.
        if (previous->Viewport != nullptr &&
            WorkspaceTopPanel::windowMaximized(static_cast<GLFWwindow*>(previous->Viewport->PlatformHandle))) {
            workspaceFlags |= ImGuiWindowFlags_NoResize;
        }
    }

    if (ImGui::Begin(windowTitle.c_str(), nullptr, workspaceFlags)) {
        ImGuiViewport* workspaceViewport = ImGui::GetWindowViewport();
        viewportId = workspaceViewport != nullptr ? workspaceViewport->ID : 0;
        GLFWwindow* workspaceWindow = workspaceViewport != nullptr
            ? static_cast<GLFWwindow*>(workspaceViewport->PlatformHandle) : nullptr;

        synchronizeWorkspaceViewport(workspaceWindow, workspaceViewport);
        // GLFW penceresinin boyutu dışarıdan değiştiyse (önceki karede görülenden farklı ve ImGui penceresinden
        // farklı) ImGui penceresi ona uydurulur. ImGui'nin kendi boyutlaması kare sonunda GLFW'ye yazıldığından
        // sonraki karede boyutlar zaten eşittir. Gösterimde ve çıkışından sonraki birkaç karede her kare eşitlenir.
        if (workspaceWindow != nullptr) {
            int glfwWidth = 0;
            int glfwHeight = 0;
            glfwGetWindowSize(workspaceWindow, &glfwWidth, &glfwHeight);
            const ImVec2 imguiSize = ImGui::GetWindowSize();
            const bool platformChanged = glfwWidth != lastPlatformWidth || glfwHeight != lastPlatformHeight;
            // ImGui boyutu tam sayıya keser; kesirli ekran ölçeğinde bir birime kadar fark olağandır.
            const float tolerance = Kui::UiScale::value() != 1.0f ? 1.01f : 0.5f;
            const bool differs = std::abs(imguiSize.x - Kui::UiScale::toLogical(glfwWidth)) > tolerance ||
                                 std::abs(imguiSize.y - Kui::UiScale::toLogical(glfwHeight)) > tolerance;
            if (state->pages.showing) sizeSyncFrames = 4;
            if (((platformChanged && lastPlatformWidth > 0) || sizeSyncFrames > 0) && differs) {
                synchronizeWorkspaceSize(workspaceWindow, workspaceViewport, glfwWidth, glfwHeight);
            }
            if (sizeSyncFrames > 0 && !state->pages.showing) --sizeSyncFrames;
            lastPlatformWidth = glfwWidth;
            lastPlatformHeight = glfwHeight;
        }

        const ImVec2 windowMin = ImGui::GetWindowPos();
        const ImVec2 windowMax(windowMin.x + ImGui::GetWindowSize().x, windowMin.y + ImGui::GetWindowSize().y);

        const ImU32 colorTop = Kui::SircaTheme::u32(palette.workspaceTop);
        const ImU32 colorBottom = Kui::SircaTheme::u32(palette.workspaceBottom);
        ImGui::GetWindowDrawList()->AddRectFilledMultiColor(
            windowMin, windowMax, colorTop, colorTop, colorBottom, colorBottom
        );

        const float workspaceWidth = ImGui::GetWindowSize().x;

        // Tam ekran gösterim: paneller yerine yalnızca sayfa.
        if (state->pages.showing && workspaceViewport != nullptr) {
            // Pencere monitörü kaplar; ImGui penceresi platform penceresine (viewport) uydurulur
            // (boyutu bir kare gecikebilir, bu yüzden çizim viewport alanına ve ön plan listesine yapılır).
            const ImVec2 showMin = workspaceViewport->Pos;
            const ImVec2 showMax(showMin.x + workspaceViewport->Size.x, showMin.y + workspaceViewport->Size.y);
            const unsigned int texture = state->project.proxyID != 0 ? state->project.proxyID : state->project.textureID;
            Kui::PresentationShow::draw(*state, texture, showMin, showMax, ImGui::GetForegroundDrawList(workspaceViewport));
            ImGui::End();
            ImGui::PopStyleVar(3);
            ImGui::PopStyleColor();
            return;
        }

        closeWorkspace = workspaceTopPanel.render(state, workspaceWindow, workspaceWidth, 0);

        // Eylemler alt panellerin içinde doğrudan State'e yazılıyor.
        const float contentTop = WorkspaceTopPanel::getPanelHeight();

        ImGui::SetCursorPos(ImVec2(0.0f, contentTop));
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));

        ImGui::BeginChild(
            "Workspace_Content", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None,
            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse
        );

        const float editorWidth = ImGui::GetWindowSize().x;
        const float editorHeight = ImGui::GetWindowSize().y;

        // Yerleşim:
        //   sol üst  : Baz Bar + aktif araca göre bağlam barı
        //   sol      : Sol Araç Paneli (dikey)
        //   orta     : tuval
        //   sağ      : Sağ Araç Paneli, Özellikler, Katmanlar
        // Tuval önce çizilir ki yüzen araç kutuları üstünde kalsın.
        additionalToolboxes.render(state, editorWidth, editorHeight);

        // Üst barın sıcak tonu tuvalin üstüne erir (araç kutuları bunun da üstündedir).
        const ImVec2 contentPos = ImGui::GetWindowPos();
        WorkspaceTopPanel::drawBottomFade(ImGui::GetWindowDrawList(), contentPos.x, contentPos.x + editorWidth, contentPos.y);
        // Araç çubukları Görünüm › Araç Çubukları menüsünden gizlenip açılır.
        const Kdata::ToolbarVisibility& toolbars = state->editors.toolbars;
        // Betik paneli açıkken Özellikler'in yerini alır (daha uzun ve geniş).
        if (state->editors.script.open) scriptPanel.render(state, editorWidth, editorHeight);
        else if (toolbars.properties) quickInspectorToolbox.render(state, editorWidth, editorHeight);
        if (toolbars.leftPanel) quickToolbar.render(state, editorWidth, editorHeight);

        const float margin = ToolboxUI::PANEL_MARGIN;
        const float iconSide = ToolboxUI::iconSide(editorHeight);
        const float baseWidth = toolbars.baseBar ? baseToolbox.render(state, ImVec2(margin, margin), iconSide) : 0.0f;
        if (toolbars.contextBar) {
            const float contextLeft = toolbars.baseBar ? margin + baseWidth + margin * 0.75f : margin;
            contextToolbox.render(state, ImVec2(contextLeft, margin), iconSide);
        }
        const ImVec2& areaMin = additionalToolboxes.freeAreaMin();
        const ImVec2& areaMax = additionalToolboxes.freeAreaMax();
        modelDownloadCard.render(*state, ImVec2(contentPos.x + areaMin.x, contentPos.y + areaMin.y),
                                 ImVec2(contentPos.x + areaMax.x, contentPos.y + areaMax.y));
        assistantPanel.render(*state, ImVec2(contentPos.x + areaMin.x, contentPos.y + areaMin.y),
                              ImVec2(contentPos.x + areaMax.x, contentPos.y + areaMax.y));

        ImGui::EndChild();
        ImGui::PopStyleColor();
    }

    ImGui::End();
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor();

    if (closeWorkspace) {
        // Workspace kapanırken editörleri de kapat
        state->editors.activeEditor = Kdata::ExclusiveEditor::NONE;
        if (onClose) onClose();
        return;
    }

    // Özel editörler (ör. Fiziksel Katman editörü) GPU kaynaklarına eriştikleri için
    // MainUI tarafından çizilir.
}
