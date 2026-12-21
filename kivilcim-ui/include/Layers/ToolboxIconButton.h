#pragma once

#include "imgui.h"
#include "AssetsManager/IconManager.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include <algorithm>
#include <cstdint>
#include <string>

namespace ToolboxUI {

// ---------------------------------------------------------------- ölçüler
// Çalışma alanındaki tüm araç kutuları aynı ölçüleri kullanır; böylece
// yan yana duran barlar aynı yükseklikte olur.
constexpr float PANEL_MARGIN = 12.0f;    // pencere kenarı ve paneller arası boşluk
constexpr float PANEL_PADDING = 6.0f;    // araç kutusunun iç boşluğu
constexpr float BUTTON_PADDING = 5.0f;   // ikon ile buton kenarı arası
constexpr float ITEM_SPACING = 4.0f;     // butonlar arası
constexpr float PANEL_ROUNDING = 10.0f;
constexpr float BUTTON_ROUNDING = 7.0f;

inline float iconSide(float displayHeight) {
    return std::clamp(displayHeight / 36.0f, 20.0f, 26.0f);
}

inline float buttonSide(float iconSide) {
    return iconSide + BUTTON_PADDING * 2.0f;
}

// Yatay bir araç barının toplam yüksekliği.
inline float barHeight(float iconSide) {
    return buttonSide(iconSide) + PANEL_PADDING * 2.0f;
}

// ---------------------------------------------------------------- ikon çizimi
// Ikonlar tek bir atlas texture'indan cizilir. Atlas dikey cevrilmeden
// yuklendigi icin UV'ler ImGui'nin ust-sol orijinli duzeniyle aynidir.
// Ikonlar beyazdir; tint rengi ikonun gorunen rengini belirler.
inline bool iconButton(
    const char* id,
    Icon icon,
    const ImVec2& size,
    const ImVec4& tint = ImVec4(1.0f, 1.0f, 1.0f, 1.0f)
) {
    const unsigned int textureId = IconManager::getAtlasTexture();
    IconUV uv{};

    if (textureId == 0 || !IconManager::getUV(icon, uv)) {
        const std::string fallbackId = std::string("?##") + id;
        return ImGui::Button(fallbackId.c_str(), size);
    }

    return ImGui::ImageButton(
        id,
        (ImTextureID)(intptr_t)textureId,
        size,
        ImVec2(uv.u0, uv.v0),
        ImVec2(uv.u1, uv.v1),
        ImVec4(0.0f, 0.0f, 0.0f, 0.0f),
        tint
    );
}

// Tiklanamayan ikon; metin satirlari arasinda kullanilir.
inline void iconImage(
    Icon icon,
    const ImVec2& size,
    const ImVec4& tint = ImVec4(1.0f, 1.0f, 1.0f, 1.0f)
) {
    const unsigned int textureId = IconManager::getAtlasTexture();
    IconUV uv{};

    if (textureId == 0 || !IconManager::getUV(icon, uv)) {
        ImGui::Dummy(size);
        return;
    }

    ImGui::ImageWithBg(
        (ImTextureID)(intptr_t)textureId,
        size,
        ImVec2(uv.u0, uv.v0),
        ImVec2(uv.u1, uv.v1),
        ImVec4(0.0f, 0.0f, 0.0f, 0.0f),
        tint
    );
}

// Ikonu dogrudan bir cizim listesine (ozel cizilen kartlar, alanlar) cizer.
inline void drawIcon(
    ImDrawList* drawList,
    Icon icon,
    const ImVec2& min,
    const ImVec2& max,
    ImU32 color = IM_COL32(255, 255, 255, 255)
) {
    const unsigned int textureId = IconManager::getAtlasTexture();
    IconUV uv{};

    if (drawList == nullptr || textureId == 0 || !IconManager::getUV(icon, uv)) {
        return;
    }

    drawList->AddImage(
        (ImTextureID)(intptr_t)textureId,
        min,
        max,
        ImVec2(uv.u0, uv.v0),
        ImVec2(uv.u1, uv.v1),
        color
    );
}

inline ImGuiWindowFlags floatingPanelFlags() {
    return ImGuiWindowFlags_NoResize |
           ImGuiWindowFlags_NoMove |
           ImGuiWindowFlags_NoScrollbar |
           ImGuiWindowFlags_NoScrollWithMouse |
           ImGuiWindowFlags_NoCollapse |
           ImGuiWindowFlags_NoTitleBar;
}

// ---------------------------------------------------------------- panel stilleri
// Yüzen araç kutusu (sol, sağ ve üst barlar). popFloatingPanelStyle() ile kapatılır.
inline void pushFloatingPanelStyle() {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, palette.toolboxBg);
    ImGui::PushStyleColor(ImGuiCol_Border, palette.toolboxBorder);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, PANEL_ROUNDING);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(PANEL_PADDING, PANEL_PADDING));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(BUTTON_PADDING, BUTTON_PADDING));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, BUTTON_ROUNDING);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ITEM_SPACING, ITEM_SPACING));
}

inline void popFloatingPanelStyle() {
    ImGui::PopStyleVar(7);
    ImGui::PopStyleColor(2);
}

// Sağdaki sabit paneller (özellikler, katmanlar). popDockedPanelStyle() ile kapatılır.
inline void pushDockedPanelStyle() {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, palette.dockPanelBg);
    ImGui::PushStyleColor(ImGuiCol_Border, palette.border);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, PANEL_ROUNDING);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 10.0f));
}

inline void popDockedPanelStyle() {
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor(2);
}

// ---------------------------------------------------------------- bar öğeleri
// Seçili olduğunda vurgu rengiyle dolan ikon butonu.
inline bool toolButton(const char* id, Icon icon, float iconSide, bool selected,
                       const char* tooltip = nullptr) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_Button, selected ? palette.accent : ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, selected ? palette.accentHover : palette.buttonHovered);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, selected ? palette.accentActive : palette.buttonActive);

    const bool pressed = iconButton(id, icon, ImVec2(iconSide, iconSide),
                                    selected ? palette.onAccent : palette.iconTint);
    ImGui::PopStyleColor(3);

    if (tooltip != nullptr && tooltip[0] != '\0') {
        ImGui::SetItemTooltip("%s", tooltip);
    }
    return pressed;
}

// Atlas dışı dokuyla (eklenti ikonu) aynı buton; doku 0 ise atlas ikonu kullanılır.
inline bool toolButton(const char* id, Icon icon, unsigned int customTexture, float iconSide, bool selected,
                       const char* tooltip = nullptr) {
    if (customTexture == 0) return toolButton(id, icon, iconSide, selected, tooltip);
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_Button, selected ? palette.accent : ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, selected ? palette.accentHover : palette.buttonHovered);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, selected ? palette.accentActive : palette.buttonActive);
    const bool pressed = ImGui::ImageButton(id, (ImTextureID)(intptr_t)customTexture, ImVec2(iconSide, iconSide),
                                            ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f), ImVec4(0.0f, 0.0f, 0.0f, 0.0f),
                                            selected ? palette.onAccent : palette.iconTint);
    ImGui::PopStyleColor(3);
    if (tooltip != nullptr && tooltip[0] != '\0') {
        ImGui::SetItemTooltip("%s", tooltip);
    }
    return pressed;
}

// Dikey barda iki grup arasına ince yatay çizgi koyar (yükseklik: VERTICAL_SEPARATOR).
constexpr float VERTICAL_SEPARATOR = 9.0f;
inline void verticalSeparator(float width) {
    const ImVec2 position = ImGui::GetCursorScreenPos();
    const float y = position.y + (VERTICAL_SEPARATOR - ITEM_SPACING) * 0.5f;
    ImGui::GetWindowDrawList()->AddLine(ImVec2(position.x + 5.0f, y), ImVec2(position.x + width - 5.0f, y),
                                        Kui::SircaTheme::u32(Kui::SircaTheme::palette().border));
    ImGui::Dummy(ImVec2(width, VERTICAL_SEPARATOR - ITEM_SPACING));
}

// Yatay barda sonraki öğeyi aynı satıra, satırın üst kenarına koyar.
// ImGui farklı FramePadding'li öğeleri (alan / ikon butonu) metin taban çizgisine
// göre hizalayıp sonraki öğeleri aşağı kaydırdığı için yatay barlarda
// ImGui::SameLine yerine bu kullanılır.
inline void barNext(float spacing = -1.0f) {
    ImGui::SameLine(0.0f, spacing);
    ImGui::SetCursorPosY(ImGui::GetCursorStartPos().y);
}

// Yatay barda iki grup arasına ince dikey çizgi koyar.
inline void barSeparator(float iconSide) {
    const float rowHeight = buttonSide(iconSide);
    barNext(ITEM_SPACING + 2.0f);

    const ImVec2 position = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddLine(
        ImVec2(position.x, position.y + 7.0f),
        ImVec2(position.x, position.y + rowHeight - 7.0f),
        Kui::SircaTheme::u32(Kui::SircaTheme::palette().border)
    );
    ImGui::Dummy(ImVec2(1.0f, rowHeight));
    barNext(ITEM_SPACING + 2.0f);
}

// Bar içindeki kaydırıcı, sayı ve renk alanlarını ikon butonlarıyla aynı
// yüksekliğe getirir. popInlineFieldStyle() ile kapatılır.
inline void pushInlineFieldStyle(float iconSide) {
    const float verticalPadding = std::max(2.0f, (buttonSide(iconSide) - ImGui::GetFontSize()) * 0.5f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(8.0f, verticalPadding));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, BUTTON_ROUNDING - 1.0f);
}

inline void popInlineFieldStyle() {
    ImGui::PopStyleVar(3);
}

// Bar içinde alan etiketi (ikincil renkte, satıra ortalı).
inline void barLabel(const char* text, float iconSide) {
    pushInlineFieldStyle(iconSide);
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
    popInlineFieldStyle();
}

// 0..1 aralığındaki bir değeri yüzde olarak düzenleyen kaydırıcı.
// pushInlineFieldStyle() içinde çağrılır.
inline bool percentSlider(const char* id, float& value, float width) {
    ImGui::SetNextItemWidth(width);
    return Kui::SircaWidgets::percentSlider(id, &value);
}

// Bar içinde renk kutusu (tıklanınca seçici açılır).
// pushInlineFieldStyle() içinde çağrılır.
inline bool colorSwatch(const char* id, float color[4]) {
    return ImGui::ColorEdit4(
        id, color,
        ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel |
        ImGuiColorEditFlags_AlphaBar | ImGuiColorEditFlags_AlphaPreviewHalf
    );
}

// Bar içinde tıklanamayan ikon (satıra ortalı); ardından barNext() uygular.
inline void barIcon(Icon icon, float iconSide) {
    const float rowHeight = buttonSide(iconSide);
    const float side = iconSide * 0.85f;
    const ImVec2 position = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(side, rowHeight));
    const float top = position.y + (rowHeight - side) * 0.5f;
    drawIcon(ImGui::GetWindowDrawList(), icon, ImVec2(position.x, top), ImVec2(position.x + side, top + side),
             Kui::SircaTheme::u32(Kui::SircaTheme::palette().textMuted));
    barNext();
}

// Yatay bar araç kutusunu açar: genişlik içeriğe göre, yükseklik sabittir.
// Genişlik bir önceki karenin içeriğinden ölçülür (ImGui AutoResizeX).
inline bool beginBar(const char* id, const ImVec2& position, float iconSide) {
    ImGui::SetCursorPos(position);
    pushFloatingPanelStyle();
    return ImGui::BeginChild(
        id,
        ImVec2(0.0f, barHeight(iconSide)),
        ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeX,
        floatingPanelFlags()
    );
}

// beginBar() ile açılan barı kapatır ve barın genişliğini döndürür.
inline float endBar() {
    ImGui::EndChild();
    const float width = ImGui::GetItemRectSize().x;
    popFloatingPanelStyle();
    return width;
}

} // namespace ToolboxUI
