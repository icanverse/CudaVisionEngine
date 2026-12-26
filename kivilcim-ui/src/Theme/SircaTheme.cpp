#include "Theme/SircaTheme.h"

#include "Platform/Resources.h"

#include <filesystem>
#include <iostream>
#include <system_error>

namespace Kui {

namespace {

// ---------------------------------------------------------------- fontlar
constexpr float BODY_SIZE = 15.0f;
constexpr float TITLE_SIZE = 21.0f;
constexpr float SMALL_SIZE = 13.0f;

const char* FONT_DIRECTORY = "font/Inter/static/";   // resources/ altında

ImFont* regularFont = nullptr;
ImFont* mediumFont = nullptr;
ImFont* semiBoldFont = nullptr;

// ---------------------------------------------------------------- durum
bool hasApplied = false;
Kdata::UITheme currentMode = Kdata::UITheme::DARK;
ThemeSurface currentSurface = ThemeSurface::WELCOME;

constexpr ImVec4 rgb(int r, int g, int b, float a = 1.0f) {
    return ImVec4(r / 255.0f, g / 255.0f, b / 255.0f, a);
}

// ---------------------------------------------------------------- paletler
ThemePalette makeDarkPalette() {
    ThemePalette p{};
    p.text = rgb(232, 232, 236);
    p.textMuted = rgb(160, 160, 171);
    p.textFaint = rgb(130, 130, 141);    // en soluk yazı da yüzeylerde en az 4,5:1

    p.accent = rgb(217, 115, 6);
    p.accentHover = rgb(240, 138, 28);
    p.accentActive = rgb(179, 92, 0);
    p.onAccent = rgb(255, 255, 255);

    p.panelBg = rgb(10, 10, 12, 0.62f);
    p.surface = rgb(20, 20, 24);
    p.surfaceHover = rgb(27, 27, 33);
    p.surfaceSelected = rgb(42, 26, 12);

    p.border = rgb(255, 255, 255, 0.08f);
    p.borderStrong = rgb(255, 255, 255, 0.18f);

    p.frameBg = rgb(23, 23, 28);
    p.frameBgHovered = rgb(30, 30, 37);
    p.frameBgActive = rgb(36, 32, 28);
    p.button = rgb(28, 28, 34);
    p.buttonHovered = rgb(38, 38, 46);
    p.buttonActive = rgb(48, 48, 58);
    p.popupBg = rgb(20, 20, 24, 0.98f);

    p.shaderScrim = rgb(14, 10, 7, 0.74f);
    p.panelOutline = rgb(217, 115, 6, 0.35f);
    p.dropZoneBg = rgb(26, 20, 16, 0.85f);
    p.dropZoneBgHover = rgb(45, 32, 20, 0.92f);
    p.actionStrip = rgb(0, 0, 0, 0.62f);
    p.thumbnailBg = rgb(24, 24, 29);

    p.iconTint = rgb(218, 218, 224);
    p.danger = rgb(240, 75, 75);

    p.topBarTop = rgb(55, 30, 10);
    p.topBarBottom = rgb(0, 0, 0);
    p.topBarIcon = rgb(217, 217, 224);
    p.topBarHover = rgb(255, 255, 255, 0.10f);
    p.footerText = rgb(140, 140, 149);
    p.sceneBackground = rgb(0, 0, 0);            // kivilcimlar eklenerek parlar

    p.workspaceTop = rgb(22, 22, 25);
    p.workspaceBottom = rgb(10, 10, 12);
    p.toolboxBg = rgb(18, 18, 21, 0.88f);
    p.toolboxBorder = rgb(217, 115, 6, 0.30f);
    p.dockPanelBg = rgb(17, 17, 20, 0.97f);
    p.canvasBg = rgb(16, 16, 18);
    p.canvasGrid = rgb(32, 32, 36);
    p.layerRow = rgb(26, 26, 31);
    p.layerRowSelected = rgb(58, 34, 12);
    return p;
}

ThemePalette makeLightPalette() {
    ThemePalette p{};
    p.text = rgb(29, 29, 34);
    p.textMuted = rgb(84, 84, 95);
    p.textFaint = rgb(105, 105, 115);    // en soluk yazı da yüzeylerde en az 4,5:1

    p.accent = rgb(208, 106, 0);
    p.accentHover = rgb(229, 122, 10);
    p.accentActive = rgb(168, 84, 0);
    p.onAccent = rgb(255, 255, 255);

    p.panelBg = rgb(246, 244, 241, 0.80f);
    p.surface = rgb(255, 255, 255);
    p.surfaceHover = rgb(246, 242, 238);
    p.surfaceSelected = rgb(252, 235, 217);

    p.border = rgb(0, 0, 0, 0.10f);
    p.borderStrong = rgb(0, 0, 0, 0.22f);

    p.frameBg = rgb(255, 255, 255);
    p.frameBgHovered = rgb(247, 245, 242);
    p.frameBgActive = rgb(255, 243, 230);
    p.button = rgb(239, 236, 232);
    p.buttonHovered = rgb(229, 225, 220);
    p.buttonActive = rgb(218, 213, 207);
    p.popupBg = rgb(255, 255, 255, 0.99f);

    p.shaderScrim = rgb(250, 247, 243, 0.84f);
    p.panelOutline = rgb(208, 106, 0, 0.45f);
    p.dropZoneBg = rgb(255, 247, 238, 0.92f);
    p.dropZoneBgHover = rgb(255, 236, 214, 0.96f);
    p.actionStrip = rgb(20, 16, 12, 0.58f);
    p.thumbnailBg = rgb(236, 233, 229);

    p.iconTint = rgb(58, 58, 66);
    p.danger = rgb(217, 54, 54);

    p.topBarTop = rgb(246, 230, 210);
    p.topBarBottom = rgb(251, 248, 244);
    p.topBarIcon = rgb(58, 58, 66);
    p.topBarHover = rgb(0, 0, 0, 0.06f);
    p.footerText = rgb(92, 92, 102);
    p.sceneBackground = rgb(238, 233, 227);      // kivilcimlar carpilarak turuncu leke olur

    p.workspaceTop = rgb(236, 232, 227);
    p.workspaceBottom = rgb(225, 220, 214);
    p.toolboxBg = rgb(255, 255, 255, 0.92f);
    p.toolboxBorder = rgb(208, 106, 0, 0.35f);
    p.dockPanelBg = rgb(251, 250, 248, 0.98f);
    p.canvasBg = rgb(214, 210, 205);
    p.canvasGrid = rgb(201, 197, 192);
    p.layerRow = rgb(255, 255, 255);
    p.layerRowSelected = rgb(252, 235, 217);
    return p;
}

const ThemePalette DARK_PALETTE = makeDarkPalette();
const ThemePalette LIGHT_PALETTE = makeLightPalette();

ImFont* loadFont(const char* fileName) {
    const std::string path = Kcore::Resources::pathUtf8(std::string(FONT_DIRECTORY) + fileName);

    std::error_code error;
    if (!std::filesystem::exists(std::filesystem::path(std::u8string(path.begin(), path.end())), error)) {
        std::cout << "[SircaTheme - UYARI] Font bulunamadi: " << path << "\n";
        return nullptr;
    }

    // 1.92 dinamik font atlası: glyph'ler gereken boyutta anında üretilir.
    return ImGui::GetIO().Fonts->AddFontFromFileTTF(path.c_str(), BODY_SIZE);
}

// ---------------------------------------------------------------- stil profilleri
void applyWelcomeSizes(ImGuiStyle& style) {
    style.WindowPadding = ImVec2(14.0f, 12.0f);
    style.FramePadding = ImVec2(10.0f, 7.0f);
    style.ItemSpacing = ImVec2(8.0f, 8.0f);
    style.ItemInnerSpacing = ImVec2(6.0f, 6.0f);
    style.CellPadding = ImVec2(6.0f, 4.0f);
    style.ScrollbarSize = 10.0f;
    style.GrabMinSize = 10.0f;

    style.WindowRounding = 6.0f;
    style.ChildRounding = 8.0f;
    style.FrameRounding = 5.0f;
    style.PopupRounding = 6.0f;
    style.ScrollbarRounding = 6.0f;
    style.GrabRounding = 4.0f;
    style.TabRounding = 5.0f;

    style.WindowBorderSize = 0.0f;
    style.ChildBorderSize = 0.0f;
    style.PopupBorderSize = 1.0f;
    style.FrameBorderSize = 1.0f;
}

void applyWelcomeColors(ImGuiStyle& style, const ThemePalette& p, bool dark) {
    ImVec4* c = style.Colors;

    c[ImGuiCol_Text] = p.text;
    c[ImGuiCol_TextDisabled] = p.textMuted;
    c[ImGuiCol_WindowBg] = p.surface;
    c[ImGuiCol_ChildBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_PopupBg] = p.popupBg;
    c[ImGuiCol_Border] = p.border;
    c[ImGuiCol_BorderShadow] = ImVec4(0, 0, 0, 0);

    c[ImGuiCol_FrameBg] = p.frameBg;
    c[ImGuiCol_FrameBgHovered] = p.frameBgHovered;
    c[ImGuiCol_FrameBgActive] = p.frameBgActive;

    c[ImGuiCol_TitleBg] = p.surface;
    c[ImGuiCol_TitleBgActive] = p.surfaceHover;
    c[ImGuiCol_TitleBgCollapsed] = p.surface;
    c[ImGuiCol_MenuBarBg] = p.surface;

    c[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_ScrollbarGrab] = p.borderStrong;
    c[ImGuiCol_ScrollbarGrabHovered] = SircaTheme::withAlpha(p.textMuted, 0.6f);
    c[ImGuiCol_ScrollbarGrabActive] = p.accent;

    c[ImGuiCol_CheckMark] = p.accent;
    c[ImGuiCol_SliderGrab] = p.accent;
    c[ImGuiCol_SliderGrabActive] = p.accentHover;

    c[ImGuiCol_Button] = p.button;
    c[ImGuiCol_ButtonHovered] = p.buttonHovered;
    c[ImGuiCol_ButtonActive] = p.buttonActive;

    c[ImGuiCol_Header] = SircaTheme::withAlpha(p.accent, 0.22f);
    c[ImGuiCol_HeaderHovered] = SircaTheme::withAlpha(p.accent, 0.32f);
    c[ImGuiCol_HeaderActive] = SircaTheme::withAlpha(p.accent, 0.45f);

    c[ImGuiCol_Separator] = p.border;
    c[ImGuiCol_SeparatorHovered] = p.borderStrong;
    c[ImGuiCol_SeparatorActive] = p.accent;

    c[ImGuiCol_ResizeGrip] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_ResizeGripHovered] = SircaTheme::withAlpha(p.accent, 0.5f);
    c[ImGuiCol_ResizeGripActive] = p.accent;

    c[ImGuiCol_Tab] = p.button;
    c[ImGuiCol_TabHovered] = p.buttonHovered;
    c[ImGuiCol_TabSelected] = p.surfaceSelected;

    c[ImGuiCol_TextSelectedBg] = SircaTheme::withAlpha(p.accent, 0.35f);
    c[ImGuiCol_NavCursor] = p.accent;
    c[ImGuiCol_ModalWindowDimBg] = dark ? ImVec4(0, 0, 0, 0.45f) : ImVec4(0, 0, 0, 0.22f);
}

// Çalışma alanı: başlangıç ekranıyla aynı dil, düzenleme için biraz daha sıkı.
void applyWorkspaceSizes(ImGuiStyle& style) {
    applyWelcomeSizes(style);
    style.FramePadding = ImVec2(8.0f, 5.0f);
    style.ItemSpacing = ImVec2(6.0f, 6.0f);
    style.WindowPadding = ImVec2(10.0f, 10.0f);
}

} // namespace

// =====================================================================

void SircaTheme::loadFonts() {
    ImGuiIO& io = ImGui::GetIO();

    regularFont = loadFont("Inter_18pt-Regular.ttf");
    mediumFont = loadFont("Inter_18pt-Medium.ttf");
    semiBoldFont = loadFont("Inter_18pt-SemiBold.ttf");

    if (regularFont == nullptr) {
        regularFont = io.Fonts->AddFontDefault();
    }
    if (mediumFont == nullptr) mediumFont = regularFont;
    if (semiBoldFont == nullptr) semiBoldFont = mediumFont;

    io.FontDefault = regularFont;
    ImGui::GetStyle().FontSizeBase = BODY_SIZE;
}

void SircaTheme::apply(Kdata::UITheme mode, ThemeSurface surface) {
    if (hasApplied && mode == currentMode && surface == currentSurface) {
        return;
    }

    ImGuiStyle& style = ImGui::GetStyle();
    style.FontSizeBase = BODY_SIZE;

    style = ImGuiStyle();
    style.FontSizeBase = BODY_SIZE;
    if (surface == ThemeSurface::WORKSPACE) {
        applyWorkspaceSizes(style);
    } else {
        applyWelcomeSizes(style);
    }
    applyWelcomeColors(style, mode == Kdata::UITheme::LIGHT ? LIGHT_PALETTE : DARK_PALETTE,
                       mode != Kdata::UITheme::LIGHT);

    currentMode = mode;
    currentSurface = surface;
    hasApplied = true;
}

Kdata::UITheme SircaTheme::mode() {
    return currentMode;
}

const ThemePalette& SircaTheme::palette() {
    return currentMode == Kdata::UITheme::LIGHT ? LIGHT_PALETTE : DARK_PALETTE;
}

ImFont* SircaTheme::font(FontRole role) {
    switch (role) {
        case FontRole::MEDIUM: return mediumFont;
        case FontRole::TITLE: return semiBoldFont;
        case FontRole::SMALL:
        case FontRole::BODY:
        default: return regularFont;
    }
}

float SircaTheme::fontSize(FontRole role) {
    switch (role) {
        case FontRole::TITLE: return TITLE_SIZE;
        case FontRole::SMALL: return SMALL_SIZE;
        case FontRole::MEDIUM:
        case FontRole::BODY:
        default: return BODY_SIZE;
    }
}

void SircaTheme::pushFont(FontRole role) {
    ImGui::PushFont(font(role), fontSize(role));
}

void SircaTheme::popFont() {
    ImGui::PopFont();
}

ImU32 SircaTheme::u32(const ImVec4& color) {
    return ImGui::ColorConvertFloat4ToU32(color);
}

ImVec4 SircaTheme::withAlpha(const ImVec4& color, float alpha) {
    return ImVec4(color.x, color.y, color.z, alpha);
}

} // namespace Kui
