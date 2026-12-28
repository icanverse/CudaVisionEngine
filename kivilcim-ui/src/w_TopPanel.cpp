#include "w_TopPanel.h"
#include "Platform/Locale.h"
#include "WorkspaceTopPanel.h"
#include "imgui.h"
#include "Layers/ToolboxIconButton.h"
#include "Theme/SircaTheme.h"

#ifdef _WIN32
#include <windows.h>
#endif

#include <GLFW/glfw3.h>

using Kcore::tr;

// DUZELTME: "static" eklendi. Onceden bu global bir degiskendi ve baska bir
// .cpp dosyasinda ayni isimde global bir sey tanimlanirsa ODR (One Definition
// Rule) ihlali / link hatasi riski vardi. Artik bu degisken sadece bu
// translation unit'e ozel.
static float panelHeight = 60.0f;

namespace {

constexpr float WINDOW_BUTTON_WIDTH = 52.0f;
constexpr float SETTINGS_BUTTON_WIDTH = 48.0f;
constexpr float ICON_SIZE = 18.0f;

// Ust bar yuksekliginin tamamini kaplayan, ikonu ortalanmis buton.
bool barButton(const char* id, Icon icon, float width, const ImVec4& tint = Kui::SircaTheme::palette().topBarIcon) {
    ImGui::PushStyleVar(
        ImGuiStyleVar_FramePadding,
        ImVec2((width - ICON_SIZE) * 0.5f, (panelHeight - ICON_SIZE) * 0.5f)
    );
    ImGui::SetCursorPosY(0.0f);
    const bool pressed = ToolboxUI::iconButton(id, icon, ImVec2(ICON_SIZE, ICON_SIZE), tint);
    ImGui::PopStyleVar();
    return pressed;
}

} // namespace

void TopPanel::toggleMaximize(GLFWwindow* window) {
    if (glfwGetWindowAttrib(window, GLFW_MAXIMIZED) != 0) {
        glfwRestoreWindow(window);
    } else {
        glfwMaximizeWindow(window);
    }
}

void TopPanel::render(GLFWwindow* window, float displayWidth, unsigned int logoTextureId,
                      bool& showPreferences, bool& themeToggleRequested, bool& closeRequested) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    // Yalnizca texture kimligini paylasir; ana TopPanel'in gorunumu ve
    // pencere davranisi degismez.
    if (logoTextureId != 0) {
        WorkspaceTopPanel::setSharedLogoTexture(logoTextureId);
    }

    ImGuiViewport* viewport = ImGui::GetMainViewport();

    // Paneli ana pencereye hapseder
    ImGui::SetNextWindowViewport(viewport->ID);
    ImGui::SetNextWindowPos(viewport->Pos, ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(viewport->Size.x, panelHeight), ImGuiCond_Always);

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, palette.topBarBottom);

    ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                             ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar |
                             ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoDocking;

    ImGui::Begin("TopPanel", nullptr, flags);

    ImVec2 minPos = ImGui::GetWindowPos();
    ImVec2 maxPos = ImVec2(minPos.x + ImGui::GetWindowWidth(), minPos.y + ImGui::GetWindowHeight());

    ImU32 colorTopLeft  = Kui::SircaTheme::u32(palette.topBarTop);
    ImU32 colorTopRight = colorTopLeft;
    ImU32 colorBotLeft  = Kui::SircaTheme::u32(palette.topBarBottom);
    ImU32 colorBotRight = colorBotLeft;

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilledMultiColor(minPos, maxPos, colorTopLeft, colorTopRight, colorBotRight, colorBotLeft);

    if (logoTextureId != 0) {
        float padding = 16.0f;
        float logoHeight = panelHeight - padding;
        float logoWidth = logoHeight;

        glBindTexture(GL_TEXTURE_2D, logoTextureId);
        int texWidth = 0, texHeight = 0;
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &texWidth);
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &texHeight);

        if (texHeight > 0) {
            logoWidth = logoHeight * ((float)texWidth / (float)texHeight);
        }

        ImGui::SetCursorPos(ImVec2(15.0f, padding * 0.5f));
        ImGui::Image((void*)(intptr_t)logoTextureId, ImVec2(logoWidth, logoHeight), ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
        ImGui::SameLine();
    }

    ImGui::SetCursorPosY(0.0f);

    const bool isMaximized = glfwGetWindowAttrib(window, GLFW_MAXIMIZED) != 0;
    const float controlsWidth = SETTINGS_BUTTON_WIDTH * 2.0f + 1.0f + WINDOW_BUTTON_WIDTH * 3.0f;

    float dragAreaWidth = displayWidth - ImGui::GetCursorPosX() - controlsWidth;
    if (dragAreaWidth < 10.0f) dragAreaWidth = 10.0f;

    ImGui::InvisibleButton("DragArea", ImVec2(dragAreaWidth, panelHeight));

    // Bos bar alanina cift tiklamak pencereyi buyutur / eski boyutuna getirir.
    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0)) {
        toggleMaximize(window);
        isDragging = false;
    } else if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(0) && !isMaximized) {
        isDragging = true;
        double mX, mY;
        glfwGetCursorPos(window, &mX, &mY);
        dragOffsetX = (int)mX;
        dragOffsetY = (int)mY;
    }

    if (isDragging && ImGui::IsMouseDown(0)) {
#ifdef _WIN32
        POINT p;
        GetCursorPos(&p);
        glfwSetWindowPos(window, p.x - dragOffsetX, p.y - dragOffsetY);
#endif
    } else {
        isDragging = false;
    }

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.topBarHover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, Kui::SircaTheme::withAlpha(palette.topBarHover, palette.topBarHover.w * 2.0f));

    // --- Acik / koyu tema ---
    ImGui::SameLine(0, 0);
    const bool isLight = Kui::SircaTheme::mode() == Kdata::UITheme::LIGHT;
    if (barButton("##TopTheme", Icon::Contrast, SETTINGS_BUTTON_WIDTH)) {
        themeToggleRequested = true;
    }
    ImGui::SetItemTooltip(isLight ? tr("Koyu moda geç") : tr("Açık moda geç"));

    // --- Ayarlar ---
    ImGui::SameLine(0, 0);
    const ImVec4 settingsTint = showPreferences ? palette.accent : palette.topBarIcon;
    if (barButton("##TopSettings", Icon::Settings, SETTINGS_BUTTON_WIDTH, settingsTint)) {
        showPreferences = !showPreferences;
    }
    ImGui::SetItemTooltip(tr("Ayarlar"));

    // Ayarlar ile pencere butonlari arasindaki ince ayrac
    ImGui::SameLine(0, 0);
    const ImVec2 separatorPos = ImGui::GetCursorScreenPos();
    drawList->AddLine(
        ImVec2(separatorPos.x, minPos.y + 14.0f),
        ImVec2(separatorPos.x, minPos.y + panelHeight - 14.0f),
        Kui::SircaTheme::u32(palette.border)
    );
    ImGui::Dummy(ImVec2(1.0f, panelHeight));

    // --- Kucult / Buyut / Kapat ---
    ImGui::SameLine(0, 0);
    if (barButton("##TopMinimize", Icon::Window_Minimize, WINDOW_BUTTON_WIDTH)) {
        glfwIconifyWindow(window);
    }
    ImGui::SetItemTooltip(tr("Küçült"));

    ImGui::SameLine(0, 0);
    if (barButton("##TopMaximize", isMaximized ? Icon::Window_Restore : Icon::Window_Maximize, WINDOW_BUTTON_WIDTH)) {
        toggleMaximize(window);
    }
    ImGui::SetItemTooltip(isMaximized ? tr("Eski boyut") : tr("Büyüt"));

    ImGui::PopStyleColor(2);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.9f, 0.1f, 0.15f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.7f, 0.1f, 0.1f, 1.0f));

    ImGui::SameLine(0, 0);
    if (barButton("##TopClose", Icon::Window_Close, WINDOW_BUTTON_WIDTH)) {
        closeRequested = true;
    }
    ImGui::SetItemTooltip(tr("Kapat"));

    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(2);

    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
}

float TopPanel::getPanelHeight() {
    return panelHeight;
}
