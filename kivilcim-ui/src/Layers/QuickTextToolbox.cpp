#include "Layers/QuickTextToolbox.h"
#include "Platform/Locale.h"
#include "Theme/SircaWidgets.h"
#include "Layers/ToolboxIconButton.h"
#include "Text/FontCatalog.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

using Kcore::tr;

namespace {

constexpr float FONT_COMBO_WIDTH = 150.0f;
constexpr float POPUP_FIELD_WIDTH = 220.0f;
constexpr float COMPACT_ICON_SIDE = 17.0f;
constexpr int MIN_FONT_SIZE = 4;
constexpr int MAX_FONT_SIZE = 2000;

// Bütün Metin Bar'lar aynı önizlemeleri kullanır.
Kui::FontPreviews& fontPreviews() {
    static Kui::FontPreviews previews;
    return previews;
}

bool containsIgnoreCase(const std::string& text, const char* filter) {
    if (filter[0] == '\0') return true;
    const std::size_t length = std::char_traits<char>::length(filter);
    for (std::size_t start = 0; start + length <= text.size(); ++start) {
        std::size_t i = 0;
        while (i < length && std::tolower(static_cast<unsigned char>(text[start + i])) ==
                             std::tolower(static_cast<unsigned char>(filter[i]))) ++i;
        if (i == length) return true;
    }
    return false;
}

// Bar düğmesi + altında açılan ayar penceresi. Kapalı bir efektin penceresi
// açılırken efekt de açılır (tıklayınca sonucu hemen görmek için).
bool effectPopup(const char* id, const char* popupId, Icon icon, float iconSide, bool active,
                 const char* tooltip, bool* enableOnOpen) {
    if (ToolboxUI::toolButton(id, icon, iconSide, active, tooltip)) {
        ImGui::OpenPopup(popupId);
        if (enableOnOpen != nullptr) *enableOnOpen = true;
    }
    ImGui::SetNextWindowPos(ImVec2(ImGui::GetItemRectMin().x, ImGui::GetItemRectMax().y + 10.0f));
    return ImGui::BeginPopup(popupId);
}

void popupLabel(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
}

} // namespace

void QuickTextToolbox::renderFontCombo(Kdata::TextStyle& style, float width) {
    ImGui::SetNextItemWidth(width);
    if (!ImGui::BeginCombo("##TextFont", Kutil::FontCatalog::displayName(style.fontFamily), ImGuiComboFlags_HeightLargest)) {
        ImGui::SetItemTooltip(tr("Font ailesi"));
        return;
    }

    const bool appearing = ImGui::IsWindowAppearing();
    if (appearing) {
        fontFilter[0] = '\0';
        ImGui::SetKeyboardFocusHere();
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::CloseCurrentPopup();   // klavye gezintisi kapalı: ImGui kendisi kapatmaz
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::InputTextWithHint("##FontFilter", tr("Font ara..."), fontFilter, sizeof(fontFilter));

    // İlk açılışta sistem fontları taranır.
    const std::vector<Kutil::FontFamily>& families = Kutil::FontCatalog::families();
    std::vector<int> visible;
    visible.reserve(families.size());
    for (int i = 0; i < static_cast<int>(families.size()); ++i) {
        if (containsIgnoreCase(families[i].name, fontFilter)) visible.push_back(i);
    }

    const std::string& current = Kutil::FontCatalog::find(style.fontFamily).name;
    ImGui::BeginChild("##FontList", ImVec2(300.0f, 360.0f));
    Kui::FontPreviews& previews = fontPreviews();
    previews.beginFrame();
    const float rowHeight = ImGui::GetFontSize() * 1.9f;
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(visible.size()), rowHeight + ImGui::GetStyle().ItemSpacing.y);
    while (clipper.Step()) {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
            const int index = visible[row];
            const Kutil::FontFamily& family = families[index];
            const bool selected = family.name == current;
            ImGui::PushID(index);
            const ImVec2 rowMin = ImGui::GetCursorScreenPos();
            const bool chosen = ImGui::Selectable("##Font", selected, ImGuiSelectableFlags_None, ImVec2(0.0f, rowHeight));
            previews.draw(ImGui::GetWindowDrawList(), family, rowMin.x + 4.0f, rowMin.y + rowHeight * 0.5f, ImGui::GetColorU32(ImGuiCol_Text));
            if (chosen) {
                style.fontFamily = index == 0 ? std::string() : family.name;   // 0: varsayılan Inter
                ImGui::CloseCurrentPopup();
            }
            if (selected && appearing) ImGui::SetScrollHereY();
            ImGui::PopID();
        }
    }
    if (visible.empty()) popupLabel(tr("Eşleşen font yok"));
    ImGui::EndChild();
    ImGui::EndCombo();
}

void QuickTextToolbox::renderSize(Kdata::TextStyle& style) {
    ImGui::SetNextItemWidth(72.0f);
    // Büyük yazıda adım da büyür.
    ImGui::DragInt("##TextSize", &style.fontSize, std::max(0.5f, style.fontSize * 0.01f), MIN_FONT_SIZE, MAX_FONT_SIZE, "%d pt",
                   ImGuiSliderFlags_AlwaysClamp);
}

void QuickTextToolbox::renderAlignment(Kdata::TextStyle& style, float iconSide) {
    struct AlignOption {
        Kdata::TextAlignment alignment;
        const char* id;
        Icon icon;
        const char* tooltip;
    };
    const AlignOption alignOptions[] = {
        { Kdata::TextAlignment::LEFT,   "Sola##Text",   Icon::Align_Left,   tr("Sola hizala") },
        { Kdata::TextAlignment::CENTER, "Orta##Text",   Icon::Align_Center, tr("Ortala") },
        { Kdata::TextAlignment::RIGHT,  "Saga##Text",   Icon::Align_Right,  tr("Sağa hizala") }
    };
    for (int i = 0; i < 3; ++i) {
        const AlignOption& option = alignOptions[i];
        if (i > 0) ToolboxUI::barNext();
        if (ToolboxUI::toolButton(option.id, option.icon, iconSide, style.alignment == option.alignment, option.tooltip)) {
            style.alignment = option.alignment;
        }
    }
}

ImVec2 QuickTextToolbox::renderCompact(Kdata::TextStyle& style) {
    constexpr float side = COMPACT_ICON_SIDE;
    ToolboxUI::pushFloatingPanelStyle();
    ImGui::BeginChild(tr("Metin Çubuğu"), ImVec2(0.0f, ToolboxUI::barHeight(side)), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeX,
                      ToolboxUI::floatingPanelFlags());

    ToolboxUI::pushInlineFieldStyle(side);
    renderFontCombo(style, 130.0f);
    ToolboxUI::popInlineFieldStyle();
    ToolboxUI::barNext();
    ToolboxUI::pushInlineFieldStyle(side);
    renderSize(style);
    ImGui::SetItemTooltip(tr("Yazı boyutu"));
    ToolboxUI::popInlineFieldStyle();
    ToolboxUI::barNext();
    ToolboxUI::pushInlineFieldStyle(side);
    ToolboxUI::colorSwatch("##TextColor", style.color);
    ToolboxUI::popInlineFieldStyle();
    ImGui::SetItemTooltip(tr("Yazı rengi"));

    ToolboxUI::barSeparator(side);
    if (ToolboxUI::toolButton("Kalin##Compact", Icon::Bold, side, style.isBold, tr("Kalın (Ctrl+B)"))) style.isBold = !style.isBold;
    ToolboxUI::barNext();
    if (ToolboxUI::toolButton("Italik##Compact", Icon::Italic, side, style.isItalic, tr("İtalik (Ctrl+I)"))) style.isItalic = !style.isItalic;
    ToolboxUI::barSeparator(side);
    renderAlignment(style, side);

    const ImVec2 size = ImGui::GetWindowSize();
    ImGui::EndChild();
    ToolboxUI::popFloatingPanelStyle();
    return size;
}

void QuickTextToolbox::render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide) {
    if (!state) return;

    Kdata::TextStyle& style = state->tools.textCtx.style;

    ToolboxUI::beginBar("Metin Bar", position, iconSide);

    // Font
    ToolboxUI::barIcon(Icon::Text_Font, iconSide);
    ToolboxUI::pushInlineFieldStyle(iconSide);
    renderFontCombo(style, FONT_COMBO_WIDTH);
    ToolboxUI::popInlineFieldStyle();

    ToolboxUI::barNext(ToolboxUI::ITEM_SPACING * 3.0f);

    // Boyut
    ToolboxUI::barIcon(Icon::Text_Size, iconSide);
    ToolboxUI::pushInlineFieldStyle(iconSide);
    renderSize(style);
    ToolboxUI::popInlineFieldStyle();
    ImGui::SetItemTooltip(tr("Yazı boyutu"));

    ToolboxUI::barNext(ToolboxUI::ITEM_SPACING * 3.0f);

    // Renk
    ToolboxUI::barIcon(Icon::Text_Color, iconSide);
    ToolboxUI::pushInlineFieldStyle(iconSide);
    ToolboxUI::colorSwatch("##TextColor", style.color);
    ToolboxUI::popInlineFieldStyle();
    ImGui::SetItemTooltip(tr("Yazı rengi"));

    ToolboxUI::barSeparator(iconSide);

    // Hizalama
    renderAlignment(style, iconSide);

    ToolboxUI::barSeparator(iconSide);

    // Biçim
    struct ToggleOption {
        bool* value;
        const char* id;
        Icon icon;
        const char* tooltip;
    };
    const ToggleOption toggles[] = {
        { &style.isBold,          "Kalin##Text",  Icon::Bold,           tr("Kalın") },
        { &style.isItalic,        "Italik##Text", Icon::Italic,         tr("İtalik") },
        { &style.isUnderline,     "Alti##Text",   Icon::Text_Underline, tr("Altı çizili") },
        { &style.isStrikethrough, "Ustu##Text",   Icon::Text_Strike,    tr("Üstü çizili") }
    };
    for (int i = 0; i < 4; ++i) {
        if (i > 0) ToolboxUI::barNext();
        if (ToolboxUI::toolButton(toggles[i].id, toggles[i].icon, iconSide, *toggles[i].value, toggles[i].tooltip)) {
            *toggles[i].value = !*toggles[i].value;
        }
    }

    ToolboxUI::barSeparator(iconSide);

    // Aralık
    const bool spaced = style.letterSpacing != 0.0f || style.lineSpacing != 1.0f;
    if (effectPopup("Aralik##Text", "TextSpacingPopup", Icon::Text_Spacing, iconSide, spaced,
                    tr("Harf ve satır aralığı"), nullptr)) {
        popupLabel(tr("Harf aralığı"));
        float letter = style.letterSpacing * 100.0f;
        ImGui::SetNextItemWidth(POPUP_FIELD_WIDTH);
        if (Kui::SircaWidgets::slider("##LetterSpacing", &letter, -20.0f, 100.0f, "%.0f%%")) {
            style.letterSpacing = letter / 100.0f;
        }
        popupLabel(tr("Satır aralığı"));
        ImGui::SetNextItemWidth(POPUP_FIELD_WIDTH);
        Kui::SircaWidgets::slider("##LineSpacing", &style.lineSpacing, 0.5f, 3.0f, "%.2fx");
        if (ImGui::Button(tr("Sıfırla##Spacing"), ImVec2(POPUP_FIELD_WIDTH, 0.0f))) {
            style.letterSpacing = 0.0f;
            style.lineSpacing = 1.0f;
        }
        ImGui::EndPopup();
    }

    ToolboxUI::barNext();

    // Dış çizgi
    if (effectPopup(tr("Kontur##Text"), "TextOutlinePopup", Icon::Text_Outline, iconSide, style.hasOutline,
                    tr("Dış çizgi"), &style.hasOutline)) {
        Kui::SircaWidgets::toggle(tr("Dış çizgi"), &style.hasOutline);
        ImGui::BeginDisabled(!style.hasOutline);
        popupLabel(tr("Kalınlık"));
        ImGui::SetNextItemWidth(POPUP_FIELD_WIDTH);
        Kui::SircaWidgets::slider("##OutlineWidth", &style.outlineWidth, 0.5f, 40.0f, "%.1f px", Kui::SircaWidgets::SliderOptions{true});
        popupLabel(tr("Renk"));
        ImGui::SetNextItemWidth(POPUP_FIELD_WIDTH);
        ImGui::ColorEdit4("##OutlineColor", style.outlineColor, ImGuiColorEditFlags_AlphaBar | ImGuiColorEditFlags_AlphaPreviewHalf);
        ImGui::EndDisabled();
        ImGui::EndPopup();
    }

    ToolboxUI::barNext();

    // Gölge
    if (effectPopup("Golge##Text", "TextShadowPopup", Icon::Text_Shadow, iconSide, style.hasShadow,
                    tr("Gölge"), &style.hasShadow)) {
        Kui::SircaWidgets::toggle(tr("Gölge"), &style.hasShadow);
        ImGui::BeginDisabled(!style.hasShadow);
        popupLabel(tr("Sağa kaydırma"));
        ImGui::SetNextItemWidth(POPUP_FIELD_WIDTH);
        Kui::SircaWidgets::slider("##ShadowOffsetX", &style.shadowOffsetX, -60.0f, 60.0f, "%.0f px",
                                  Kui::SircaWidgets::SliderOptions{false, 3.0f});
        popupLabel(tr("Aşağı kaydırma"));
        ImGui::SetNextItemWidth(POPUP_FIELD_WIDTH);
        Kui::SircaWidgets::slider("##ShadowOffsetY", &style.shadowOffsetY, -60.0f, 60.0f, "%.0f px",
                                  Kui::SircaWidgets::SliderOptions{false, 3.0f});
        popupLabel(tr("Bulanıklık"));
        ImGui::SetNextItemWidth(POPUP_FIELD_WIDTH);
        Kui::SircaWidgets::slider("##ShadowBlur", &style.shadowBlur, 0.0f, 60.0f, "%.0f px");
        popupLabel(tr("Renk"));
        ImGui::SetNextItemWidth(POPUP_FIELD_WIDTH);
        ImGui::ColorEdit4("##ShadowColor", style.shadowColor, ImGuiColorEditFlags_AlphaBar | ImGuiColorEditFlags_AlphaPreviewHalf);
        ImGui::EndDisabled();
        ImGui::EndPopup();
    }

    ToolboxUI::endBar();
}
