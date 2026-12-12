#include "WorkspaceTopPanel.h"
#include "imgui.h"
#include "Layers/ToolboxIconButton.h"
#include "Theme/SircaTheme.h"

#ifdef _WIN32
#include <windows.h>
#endif

#include <GLFW/glfw3.h>
#include <string>

namespace {
constexpr float WORKSPACE_PANEL_HEIGHT = 48.0f;
constexpr float WINDOW_BUTTON_WIDTH = 46.0f;
constexpr float SETTINGS_BUTTON_WIDTH = 42.0f;
constexpr float BAR_ICON_SIZE = 16.0f;
constexpr float MENU_HEIGHT = 32.0f;
constexpr float MENU_POPUP_OFFSET_Y = 4.0f;

// Menü başlığı: metne göre genişleyen, saydam zeminli buton.
void menuButton(const char* label, const char* popupId) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.topBarHover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, Kui::SircaTheme::withAlpha(palette.accent, 0.35f));

    const float width = ImGui::CalcTextSize(label, nullptr, true).x + 22.0f;
    if (ImGui::Button(label, ImVec2(width, MENU_HEIGHT))) {
        ImGui::OpenPopup(popupId);
    }
    ImGui::PopStyleColor(3);

    const ImVec2 buttonMin = ImGui::GetItemRectMin();
    const ImVec2 buttonMax = ImGui::GetItemRectMax();
    ImGui::SetNextWindowPos(ImVec2(buttonMin.x, buttonMax.y + MENU_POPUP_OFFSET_Y), ImGuiCond_Appearing);
}

// Bar yüksekliğinin tamamını kaplayan, ikonu ortalanmış buton.
bool barButton(const char* id, Icon icon, float width, const ImVec4& tint) {
    ImGui::PushStyleVar(
        ImGuiStyleVar_FramePadding,
        ImVec2((width - BAR_ICON_SIZE) * 0.5f, (WORKSPACE_PANEL_HEIGHT - BAR_ICON_SIZE) * 0.5f)
    );
    ImGui::SetCursorPosY(0.0f);
    const bool pressed = ToolboxUI::iconButton(id, icon, ImVec2(BAR_ICON_SIZE, BAR_ICON_SIZE), tint);
    ImGui::PopStyleVar();
    return pressed;
}

void toggleMaximize(GLFWwindow* window) {
    if (glfwGetWindowAttrib(window, GLFW_MAXIMIZED) != 0) {
        glfwRestoreWindow(window);
    } else {
        glfwMaximizeWindow(window);
    }
}
} // namespace

bool WorkspaceTopPanel::render(
    Kdata::WorkspaceStateData* state,
    GLFWwindow* window,
    float displayWidth,
    unsigned int logoTextureId
) {
    // Güvenlik kontrolü
    if (window == nullptr || state == nullptr) return false;

    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    if (logoTextureId == 0) logoTextureId = sharedLogoTextureId;

    ImGui::SetCursorPos(ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 6.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, palette.topBarBottom);

    const ImGuiWindowFlags panelFlags =
        ImGuiWindowFlags_NoScrollbar |
        ImGuiWindowFlags_NoScrollWithMouse;

    ImGui::BeginChild("WorkspaceTopPanel", ImVec2(displayWidth, WORKSPACE_PANEL_HEIGHT), ImGuiChildFlags_None, panelFlags);

    const ImVec2 minPos = ImGui::GetWindowPos();
    const ImVec2 maxPos(minPos.x + ImGui::GetWindowWidth(), minPos.y + ImGui::GetWindowHeight());

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImU32 colorTop = Kui::SircaTheme::u32(palette.topBarTop);
    const ImU32 colorBottom = Kui::SircaTheme::u32(palette.topBarBottom);
    drawList->AddRectFilledMultiColor(minPos, maxPos, colorTop, colorTop, colorBottom, colorBottom);
    drawList->AddLine(ImVec2(minPos.x, maxPos.y - 1.0f), ImVec2(maxPos.x, maxPos.y - 1.0f),
                      Kui::SircaTheme::u32(palette.border));

    float nextX = 12.0f;

    if (logoTextureId != 0) {
        constexpr float logoPadding = 14.0f;
        const float logoHeight = WORKSPACE_PANEL_HEIGHT - logoPadding;
        float logoWidth = logoHeight;

        glBindTexture(GL_TEXTURE_2D, logoTextureId);
        int textureWidth = 0;
        int textureHeight = 0;
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &textureWidth);
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &textureHeight);

        if (textureHeight > 0) {
            logoWidth = logoHeight * (static_cast<float>(textureWidth) / static_cast<float>(textureHeight));
        }

        ImGui::SetCursorPos(ImVec2(14.0f, logoPadding * 0.5f));
        ImGui::Image(
            (ImTextureID)(intptr_t)logoTextureId,
            ImVec2(logoWidth, logoHeight),
            ImVec2(0.0f, 1.0f),
            ImVec2(1.0f, 0.0f)
        );
        nextX = 14.0f + logoWidth + 14.0f;
    }

    const float menuY = (WORKSPACE_PANEL_HEIGHT - MENU_HEIGHT) * 0.5f;

    bool closeWorkspace = false;

    Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);

    ImGui::SetCursorPos(ImVec2(nextX, menuY));
    menuButton("Dosya", "WorkspaceFileMenu");
    if (ImGui::BeginPopup("WorkspaceFileMenu")) {
        // İleride dosya modallarını tetikleyeceğin yerler
        if (ImGui::MenuItem("İçe aktar...")) state->editors.activeEditor = Kdata::ExclusiveEditor::IMPORT_DIALOG;
        ImGui::Separator();
        if (ImGui::MenuItem("Farklı kaydet...", "Ctrl+Shift+S")) state->editors.activeEditor = Kdata::ExclusiveEditor::SAVE_AS_DIALOG;
        if (ImGui::MenuItem("Dışa aktar...")) state->editors.activeEditor = Kdata::ExclusiveEditor::EXPORT_SETTINGS;
        ImGui::Separator();
        if (ImGui::MenuItem("Çalışma alanını kapat")) closeWorkspace = true;
        ImGui::EndPopup();
    }

    ImGui::SameLine(0.0f, 2.0f);
    menuButton("Düzen", "WorkspaceEditMenu");
    if (ImGui::BeginPopup("WorkspaceEditMenu")) {
        if (ImGui::MenuItem("Geri al", "Ctrl+Z")) state->tools.lastFiredAction = Kdata::InstantAction::UNDO;
        if (ImGui::MenuItem("Yinele", "Ctrl+Y")) state->tools.lastFiredAction = Kdata::InstantAction::REDO;

        ImGui::Separator();

        // Ayarlar penceresini MainUI çizer; burada yalnızca bayrak kaldırılır.
        if (ImGui::MenuItem("Motor tercihleri...")) {
            state->showPreferences = true;
        }

        ImGui::EndPopup();
    }

    ImGui::SameLine(0.0f, 2.0f);
    menuButton("Katmanlar", "WorkspaceLayersMenu");
    if (ImGui::BeginPopup("WorkspaceLayersMenu")) {
        const Kdata::LayerData& layerData = state->layers;
        const bool hasActive = layerData.hasActiveLayer();
        const Kdata::Layer* active = hasActive ? &layerData.layers[layerData.activeLayerIndex] : nullptr;
        const bool activeMovable = active != nullptr && !active->isBackground && !active->isLocked;

        if (ImGui::MenuItem("Yeni katman")) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_ADD;
        }
        if (ImGui::MenuItem("Katmanı çoğalt", nullptr, false,
                            active != nullptr && active->type != Kdata::LayerType::DEPTH)) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_DUPLICATE;
        }
        if (ImGui::MenuItem("Katmanı sil", nullptr, false, activeMovable)) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_DELETE;
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Yukarı taşı", nullptr, false,
                            activeMovable && layerData.activeLayerIndex + 1 < static_cast<int>(layerData.layers.size()))) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_UP;
        }
        if (ImGui::MenuItem("Aşağı taşı", nullptr, false, activeMovable && layerData.activeLayerIndex > 1)) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_DOWN;
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Fiziksel katman oluştur...")) {
            state->editors.isoDepthCtx.editingLayerId = -1;
            state->editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
        }

        ImGui::Separator();

        // Katmanları doğrudan merkez (state) yapıdan çekiyoruz
        if (state->layers.layers.empty()) {
            ImGui::TextDisabled("Gösterilecek katman yok");
        } else {
            for (auto it = state->layers.layers.rbegin(); it != state->layers.layers.rend(); ++it) {
                auto& layer = *it;
                const std::string itemId = layer.name + "##WorkspaceLayer" + std::to_string(layer.id);
                // boolean değeri doğrudan layer.isVisible'a bağlandı
                ImGui::MenuItem(itemId.c_str(), nullptr, &layer.isVisible);
            }
        }
        ImGui::EndPopup();
    }

    ImGui::SameLine(0.0f, 2.0f);
    menuButton("Filtreler", "WorkspaceFiltersMenu");
    if (ImGui::BeginPopup("WorkspaceFiltersMenu")) {
        if (ImGui::MenuItem("Parlaklık / Kontrast")) state->tools.activeAdjustment = Kdata::AdjustmentTool::BRIGHTNESS_CONTRAST;
        if (ImGui::MenuItem("Renk dengesi")) state->tools.activeAdjustment = Kdata::AdjustmentTool::COLOR_BALANCE;
        if (ImGui::MenuItem("Ton / Doygunluk")) state->tools.activeAdjustment = Kdata::AdjustmentTool::HUE_SATURATION;
        ImGui::Separator();
        if (ImGui::MenuItem("Bulanıklaştır")) state->tools.activeAdjustment = Kdata::AdjustmentTool::BLUR_SHARPEN;
        if (ImGui::MenuItem("Pozlama / Gama")) state->tools.activeAdjustment = Kdata::AdjustmentTool::EXPOSURE_GAMMA;
        ImGui::EndPopup();
    }

    ImGui::SameLine(0.0f, 2.0f);
    menuButton("Araçlar", "WorkspaceToolsMenu");
    if (ImGui::BeginPopup("WorkspaceToolsMenu")) {
        if (ImGui::BeginMenu("Oluştur")) {
            if (ImGui::MenuItem("Fiziksel derinlik katmanı")) {
                state->editors.isoDepthCtx.editingLayerId = -1;
                state->editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
            }
            // if (ImGui::MenuItem("Sanal Işık")) { ... } (Gelecekte eklenecek)
            ImGui::EndMenu();
        }
        ImGui::EndPopup();
    }

    ImGui::SameLine(0.0f, 8.0f);
    const float dragAreaStartX = ImGui::GetCursorPosX();

    Kui::SircaTheme::popFont();

    // ------------------------------------------------ sağdaki kontroller
    const bool isMaximized = glfwGetWindowAttrib(window, GLFW_MAXIMIZED) != 0;
    const float controlsWidth = SETTINGS_BUTTON_WIDTH * 2.0f + 1.0f + WINDOW_BUTTON_WIDTH * 3.0f;
    const float controlsStartX = displayWidth - controlsWidth;

    const float availableDragWidth = controlsStartX - dragAreaStartX;
    const float dragAreaWidth = availableDragWidth > 10.0f ? availableDragWidth : 10.0f;

    ImGui::SetCursorPos(ImVec2(dragAreaStartX, 0.0f));
    ImGui::InvisibleButton("WorkspaceDragArea", ImVec2(dragAreaWidth, WORKSPACE_PANEL_HEIGHT));

    // Boş bar alanına çift tıklamak pencereyi büyütür / eski boyutuna getirir.
    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0)) {
        toggleMaximize(window);
        isDragging = false;
    } else if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(0) && !isMaximized) {
        isDragging = true;
        double mouseX = 0.0;
        double mouseY = 0.0;
        glfwGetCursorPos(window, &mouseX, &mouseY);
        dragOffsetX = static_cast<int>(mouseX);
        dragOffsetY = static_cast<int>(mouseY);
    }

    if (isDragging && ImGui::IsMouseDown(0)) {
#ifdef _WIN32
        POINT cursorPosition;
        GetCursorPos(&cursorPosition);
        glfwSetWindowPos(window, cursorPosition.x - dragOffsetX, cursorPosition.y - dragOffsetY);
#endif
    } else {
        isDragging = false;
    }

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.topBarHover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, Kui::SircaTheme::withAlpha(palette.topBarHover, palette.topBarHover.w * 2.0f));

    // --- Açık / koyu tema ---
    ImGui::SetCursorPos(ImVec2(controlsStartX, 0.0f));
    const bool isLight = Kui::SircaTheme::mode() == Kdata::UITheme::LIGHT;
    if (barButton("##WorkspaceTheme", Icon::Contrast, SETTINGS_BUTTON_WIDTH, palette.topBarIcon)) {
        state->themeToggleRequested = true;
    }
    ImGui::SetItemTooltip(isLight ? "Koyu moda geç" : "Açık moda geç");

    // --- Ayarlar ---
    ImGui::SameLine(0.0f, 0.0f);
    const ImVec4 settingsTint = state->showPreferences ? palette.accent : palette.topBarIcon;
    if (barButton("##WorkspaceSettings", Icon::Settings, SETTINGS_BUTTON_WIDTH, settingsTint)) {
        state->showPreferences = !state->showPreferences;
    }
    ImGui::SetItemTooltip("Ayarlar");

    // Ayarlar ile pencere butonları arasındaki ince ayraç
    ImGui::SameLine(0.0f, 0.0f);
    const ImVec2 separatorPos = ImGui::GetCursorScreenPos();
    drawList->AddLine(
        ImVec2(separatorPos.x, minPos.y + 12.0f),
        ImVec2(separatorPos.x, minPos.y + WORKSPACE_PANEL_HEIGHT - 12.0f),
        Kui::SircaTheme::u32(palette.border)
    );
    ImGui::Dummy(ImVec2(1.0f, WORKSPACE_PANEL_HEIGHT));

    // --- Küçült / Büyüt / Kapat ---
    ImGui::SameLine(0.0f, 0.0f);
    if (barButton("##WorkspaceMinimize", Icon::Window_Minimize, WINDOW_BUTTON_WIDTH, palette.topBarIcon)) {
        glfwIconifyWindow(window);
    }
    ImGui::SetItemTooltip("Küçült");

    ImGui::SameLine(0.0f, 0.0f);
    if (barButton("##WorkspaceMaximize", isMaximized ? Icon::Window_Restore : Icon::Window_Maximize,
                  WINDOW_BUTTON_WIDTH, palette.topBarIcon)) {
        toggleMaximize(window);
    }
    ImGui::SetItemTooltip(isMaximized ? "Eski boyut" : "Büyüt");

    ImGui::PopStyleColor(2);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.9f, 0.1f, 0.15f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.7f, 0.1f, 0.1f, 1.0f));

    ImGui::SameLine(0.0f, 0.0f);
    const bool closeButtonClicked = barButton("##WorkspaceClose", Icon::Window_Close, WINDOW_BUTTON_WIDTH, palette.topBarIcon);
    ImGui::SetItemTooltip("Çalışma alanını kapat");

    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar();

    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(5);

    return closeButtonClicked || closeWorkspace;
}

float WorkspaceTopPanel::getPanelHeight() {
    return WORKSPACE_PANEL_HEIGHT;
}
