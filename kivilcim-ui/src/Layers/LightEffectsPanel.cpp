#include "Layers/LightEffectsPanel.h"

#include "Data/LayerTree.h"
#include "Dialogs/SubjectDialog.h"
#include "Platform/Locale.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"
#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cfloat>

using Kcore::tr;
using Kdata::LightEffectRequest;

namespace Kui {

namespace {

constexpr int COLUMNS = 3;
constexpr float GAP = 6.0f;
constexpr float MAX_THUMBNAIL_HEIGHT = 84.0f;

bool colorField(const char* label, const char* id, float (&color)[3]) {
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(label);
    ImGui::PopStyleColor();
    ImGui::SameLine(SircaWidgets::LABEL_COLUMN);
    ImGui::SetNextItemWidth(-FLT_MIN);
    return ImGui::ColorEdit3(id, color, ImGuiColorEditFlags_DisplayHex | ImGuiColorEditFlags_NoLabel | ImGuiColorEditFlags_PickerHueWheel);
}

} // namespace

void LightEffectsPanel::panel(Kdata::WorkspaceStateData& state) {
    const ThemePalette& palette = SircaTheme::palette();
    Kdata::LightEffectsContext& context = state.editors.lightEffects;
    const int index = Kdata::LayerTree::indexOf(state.layers, context.groupId);
    const Kdata::Layer* group = index >= 0 ? &state.layers.layers[index] : nullptr;
    const bool locked = group != nullptr && group->isLocked;

    SircaTheme::pushFont(FontRole::MEDIUM);
    ImGui::TextUnformatted(tr("Işık efektleri"));
    SircaTheme::popFont();
    if (group == nullptr) {
        colorsChosen = false;
        const char* close = tr("Kapat");
        ImGui::SameLine();
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(close).x - ImGui::GetStyle().FramePadding.x * 2.0f);
        if (ImGui::Button(close)) state.tools.lightEffectsPanel = false;
    }
    if (context.previewing && group != nullptr) {       // panel kısayken de görünsün diye kaydırılan alanın dışında
        const float half = (ImGui::GetContentRegionAvail().x - GAP) * 0.5f;
        if (ImGui::Button(tr("Uygula  Enter"), ImVec2(half, 0.0f))) context.request = LightEffectRequest::ACCEPT;
        ImGui::SameLine(0.0f, GAP);
        if (ImGui::Button(tr("Vazgeç  Esc"), ImVec2(half, 0.0f))) context.request = LightEffectRequest::CANCEL;
        if (!ImGui::GetIO().WantTextInput && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel) &&
            (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false))) context.request = LightEffectRequest::ACCEPT;
    }

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::BeginChild("LightEffects", ImVec2(0.0f, 0.0f));
    ImGui::PopStyleVar();
    ImGui::BeginDisabled(locked);

    // Küçük resimler
    const float width = std::floor((ImGui::GetContentRegionAvail().x - GAP * (COLUMNS - 1)) / COLUMNS);
    const float height = std::min(MAX_THUMBNAIL_HEIGHT, width / std::max(context.aspect, 0.2f));
    const std::string current = group != nullptr ? group->lightEffect.package : std::string();
    SircaTheme::pushFont(FontRole::SMALL);
    const float labelHeight = ImGui::GetTextLineHeight() * 2.0f + 4.0f;
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    for (std::size_t i = 0; i < context.entries.size(); ++i) {
        const Kdata::LightEffectsContext::Entry& entry = context.entries[i];
        if (i % COLUMNS != 0) ImGui::SameLine(0.0f, GAP);
        ImGui::PushID(entry.id.c_str());
        ImGui::BeginGroup();
        const ImVec2 min = ImGui::GetCursorScreenPos(), max(min.x + width, min.y + height);
        const bool pressed = ImGui::InvisibleButton("##Effect", ImVec2(width, height + labelHeight));
        const bool hovered = ImGui::IsItemHovered(), selected = entry.id == current;
        drawList->AddRectFilled(min, max, SircaTheme::u32(palette.thumbnailBg), 6.0f);
        if (entry.thumbnail != 0) {
            // En boy oranı korunur, taşan kırpılır.
            const float shown = width / height;
            const float u = shown < context.aspect ? (1.0f - shown / context.aspect) * 0.5f : 0.0f;
            const float v = shown > context.aspect ? (1.0f - context.aspect / shown) * 0.5f : 0.0f;
            drawList->AddImageRounded((ImTextureID)(intptr_t)entry.thumbnail, min, max, ImVec2(u, 1.0f - v), ImVec2(1.0f - u, v), IM_COL32_WHITE, 6.0f);
        }
        drawList->AddRect(min, max, SircaTheme::u32(selected || hovered ? palette.accent : palette.border), 6.0f, 0, selected ? 2.5f : 1.0f);
        drawList->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(min.x + 2.0f, max.y + 3.0f), SircaTheme::u32(selected ? palette.text : palette.textMuted),
                          entry.name.c_str(), nullptr, width - 2.0f);
        ImGui::EndGroup();
        ImGui::PopID();
        if (!pressed || selected || context.request != LightEffectRequest::NONE) continue;
        context.wanted = group != nullptr ? group->lightEffect : Kdata::LightEffectTag{};
        context.wanted.package = entry.id;
        if (!colorsChosen) {
            context.wanted.color[0] = entry.color[0]; context.wanted.color[1] = entry.color[1]; context.wanted.color[2] = entry.color[2];
            context.wanted.color2[0] = entry.color2[0]; context.wanted.color2[1] = entry.color2[1]; context.wanted.color2[2] = entry.color2[2];
        }
        context.request = LightEffectRequest::CHOOSE;
    }
    SircaTheme::popFont();

    if (group != nullptr) {
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
        const auto entry = std::find_if(context.entries.begin(), context.entries.end(), [&](const auto& item) { return item.id == current; });
        Kdata::LightEffectTag wanted = group->lightEffect;
        bool changed = colorField(tr("Ana renk"), "##EffectColor", wanted.color);
        if (entry != context.entries.end() && entry->secondColor) changed = colorField(tr("İkinci renk"), "##EffectColor2", wanted.color2) || changed;
        if (changed) colorsChosen = true;
        float power = wanted.power * 100.0f;
        SircaWidgets::SliderOptions options;
        options.resetValue = 100.0f;
        if (SircaWidgets::propertySlider(tr("Güç"), "##EffectPower", &power, 0.0f, 150.0f, "%.0f%%", options)) {
            wanted.power = power / 100.0f;
            changed = true;
        }
        if (changed) {
            context.wanted = wanted;
            context.request = LightEffectRequest::CONFIGURE;
        }
    } else if (!context.hasSubject) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextWrapped("%s", tr("Efektler öznenin kenarını izler. Özneyi bir seçim aracıyla seçin ya da buldurun."));
        ImGui::PopStyleColor();
        if (ImGui::Button(tr("Konuyu bul"), ImVec2(-1.0f, 0.0f))) SubjectDialog::request(state, Kdata::SubjectAction::SELECT);
    } else {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextWrapped("%s", tr("Birini seçin; sonuç tuvalde görünür ve katman grubu olarak düzenlenebilir kalır."));
        ImGui::PopStyleColor();
    }
    ImGui::EndDisabled();
    ImGui::EndChild();
}

} // namespace Kui
