#include "Layers/GradientEditor.h"

#include "Layers/ToolboxIconButton.h"
#include "Platform/Locale.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"
#include "Tools/GradientTool.h"

#include <algorithm>
#include <cmath>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float STRIP_HEIGHT = 24.0f;
constexpr float MARK_HEIGHT = 16.0f;
constexpr float REMOVE_DISTANCE = 34.0f;    // durak şeritten bu kadar uzağa sürüklenince silinir
constexpr std::size_t MAX_STOPS = 12;

const char* kindName(Kutil::GradientKind kind) {
    switch (kind) {
        case Kutil::GradientKind::RADIAL:    return tr("Dairesel");
        case Kutil::GradientKind::REFLECTED: return tr("Yansıyan");
        case Kutil::GradientKind::ANGULAR:   return tr("Açısal");
        default:                             return tr("Doğrusal");
    }
}

bool kindCombo(const char* id, Kutil::GradientKind& kind, float width) {
    bool changed = false;
    ImGui::SetNextItemWidth(width);
    if (ImGui::BeginCombo(id, kindName(kind))) {
        for (int i = 0; i <= static_cast<int>(Kutil::GradientKind::ANGULAR); ++i) {
            const auto option = static_cast<Kutil::GradientKind>(i);
            if (ImGui::Selectable(kindName(option), option == kind) && option != kind) {
                kind = option;
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    return changed;
}

struct Preset {
    const char* name;
    std::vector<Kutil::GradientStop> stops;
};

const std::vector<Preset>& presets() {
    static const std::vector<Preset> list = {
        {"Siyahtan saydama", {{0.0f, {0, 0, 0, 1}}, {1.0f, {0, 0, 0, 0}}}},
        {"Beyazdan saydama", {{0.0f, {1, 1, 1, 1}}, {1.0f, {1, 1, 1, 0}}}},
        {"Siyah beyaz", {{0.0f, {0, 0, 0, 1}}, {1.0f, {1, 1, 1, 1}}}},
        {"Gün batımı", {{0.0f, {0.16f, 0.10f, 0.35f, 1}}, {0.45f, {0.85f, 0.25f, 0.42f, 1}}, {0.75f, {1.0f, 0.55f, 0.25f, 1}}, {1.0f, {1.0f, 0.86f, 0.55f, 1}}}},
        {"Gökyüzü", {{0.0f, {0.10f, 0.35f, 0.75f, 1}}, {1.0f, {0.75f, 0.90f, 1.0f, 1}}}},
        {"Altın", {{0.0f, {0.48f, 0.32f, 0.08f, 1}}, {0.5f, {1.0f, 0.88f, 0.55f, 1}}, {1.0f, {0.60f, 0.40f, 0.10f, 1}}}},
        {"Orman", {{0.0f, {0.03f, 0.17f, 0.14f, 1}}, {1.0f, {0.55f, 0.76f, 0.38f, 1}}}},
        {"Gökkuşağı", {{0.0f, {0.93f, 0.20f, 0.20f, 1}}, {0.25f, {0.98f, 0.80f, 0.15f, 1}}, {0.5f, {0.20f, 0.75f, 0.35f, 1}}, {0.75f, {0.15f, 0.50f, 0.95f, 1}}, {1.0f, {0.60f, 0.25f, 0.85f, 1}}}},
    };
    return list;
}

// Renk şeridi ve altındaki duraklar. Şeride tıklamak durak ekler; durak sürüklenir, aşağı çekilince silinir.
bool stopsEditor(Kutil::GradientStyle& style, int& selected) {
    bool changed = false;
    const ThemePalette& palette = SircaTheme::palette();
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 min(origin.x + 7.0f, origin.y);
    const float width = std::max(ImGui::GetContentRegionAvail().x - 14.0f, 40.0f);
    const ImVec2 max(min.x + width, min.y + STRIP_HEIGHT);
    GradientEditor::strip(drawList, min, max, style);
    drawList->AddRect(min, max, SircaTheme::u32(palette.border), 4.0f);

    ImGui::InvisibleButton("##GradientStops", ImVec2(width + 14.0f, STRIP_HEIGHT + MARK_HEIGHT));
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const float at = std::clamp((mouse.x - min.x) / width, 0.0f, 1.0f);
    int under = -1;
    for (int i = 0; i < static_cast<int>(style.stops.size()); ++i) {
        const float distance = std::fabs(min.x + style.stops[i].position * width - mouse.x);
        if (distance <= 8.0f && (under < 0 || distance < std::fabs(min.x + style.stops[under].position * width - mouse.x))) under = i;
    }
    static bool removing = false;
    if (ImGui::IsItemActivated()) {
        removing = false;
        if (under >= 0) {
            selected = under;
        } else if (style.stops.size() < MAX_STOPS) {
            Kutil::GradientStop stop;
            stop.position = at;
            style.sample(at, stop.color);
            style.stops.push_back(stop);
            selected = static_cast<int>(style.stops.size()) - 1;
            changed = true;
        }
    } else if (ImGui::IsItemActive() && !removing && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 3.0f) &&
               selected < static_cast<int>(style.stops.size())) {
        if (mouse.y > max.y + REMOVE_DISTANCE && style.stops.size() > 2) {
            style.stops.erase(style.stops.begin() + selected);
            selected = 0;
            ImGui::ResetMouseDragDelta();
            removing = true;   // tuş bırakılana kadar başka durak sürüklenmez
            changed = true;
        } else if (style.stops[selected].position != at) {
            style.stops[selected].position = at;
            changed = true;
        }
    } else if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("%s", under >= 0 ? tr("Sürükle: yerini değiştir  ·  Aşağı çek: sil") : tr("Tıkla: yeni renk durağı"));
    }
    for (int i = 0; i < static_cast<int>(style.stops.size()); ++i) {
        const Kutil::GradientStop& stop = style.stops[i];
        const ImVec2 tip(min.x + stop.position * width, max.y + 1.0f);
        const ImU32 edge = SircaTheme::u32(i == selected ? palette.accent : palette.textMuted);
        drawList->AddTriangleFilled(tip, ImVec2(tip.x + 6.0f, tip.y + 6.0f), ImVec2(tip.x - 6.0f, tip.y + 6.0f), edge);
        drawList->AddRectFilled(ImVec2(tip.x - 6.0f, tip.y + 5.0f), ImVec2(tip.x + 6.0f, tip.y + 15.0f),
                                ImGui::ColorConvertFloat4ToU32(ImVec4(stop.color[0], stop.color[1], stop.color[2], 1.0f)), 2.0f);
        drawList->AddRect(ImVec2(tip.x - 6.0f, tip.y + 5.0f), ImVec2(tip.x + 6.0f, tip.y + 15.0f), edge, 2.0f, 0, i == selected ? 2.0f : 1.0f);
    }
    return changed;
}

} // namespace

void GradientEditor::strip(ImDrawList* drawList, const ImVec2& min, const ImVec2& max, const Kutil::GradientStyle& style) {
    constexpr float CELL = 6.0f;
    drawList->AddRectFilled(min, max, IM_COL32(205, 205, 210, 255));
    drawList->PushClipRect(min, max, true);
    for (int row = 0; min.y + row * CELL < max.y; ++row) {
        for (int column = row % 2; min.x + column * CELL < max.x; column += 2) {
            const ImVec2 corner(min.x + column * CELL, min.y + row * CELL);
            drawList->AddRectFilled(corner, ImVec2(corner.x + CELL, corner.y + CELL), IM_COL32(150, 150, 158, 255));
        }
    }
    drawList->PopClipRect();
    const int parts = std::clamp(static_cast<int>((max.x - min.x) / 4.0f), 8, 96);
    const auto color = [&](int i) {
        float c[4];
        style.sample(static_cast<float>(i) / parts, c);
        return ImGui::ColorConvertFloat4ToU32(ImVec4(c[0], c[1], c[2], c[3]));
    };
    for (int i = 0; i < parts; ++i) {
        const ImU32 a = color(i), b = color(i + 1);
        drawList->AddRectFilledMultiColor(ImVec2(min.x + (max.x - min.x) * i / parts, min.y),
                                          ImVec2(min.x + (max.x - min.x) * (i + 1) / parts, max.y), a, b, b, a);
    }
}

void GradientEditor::panel(Kdata::WorkspaceStateData& state) {
    Kutil::GradientStyle& style = GradientTool::style(state);
    Kdata::Layer* layer = state.gradientEdit.newLayer ? nullptr : GradientTool::selected(state);
    int& selected = state.gradientEdit.selectedStop;
    selected = std::clamp(selected, 0, std::max(static_cast<int>(style.stops.size()) - 1, 0));

    ImGui::BeginDisabled(layer != nullptr && layer->isLocked);
    bool changed = kindCombo("##GradientKind", style.kind, 150.0f);
    ImGui::SameLine();
    if (ImGui::Button(tr("Ters çevir##Degrade"))) {
        style.reverse();
        selected = static_cast<int>(style.stops.size()) - 1 - selected;
        changed = true;
    }
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    changed = stopsEditor(style, selected) || changed;

    if (selected < static_cast<int>(style.stops.size())) {
        Kutil::GradientStop& stop = style.stops[selected];
        ImGui::SetNextItemWidth(-1.0f);
        changed = ImGui::ColorEdit4("##GradientColor", stop.color, ImGuiColorEditFlags_AlphaPreviewHalf | ImGuiColorEditFlags_NoLabel |
                                    ImGuiColorEditFlags_PickerHueWheel) || changed;
        float position = stop.position * 100.0f;
        if (SircaWidgets::propertySlider(tr("Konum"), "##GradientPosition", &position, 0.0f, 100.0f, "%.0f%%")) {
            stop.position = position / 100.0f;
            changed = true;
        }
        float opacity = stop.color[3] * 100.0f;
        if (SircaWidgets::propertySlider(tr("Opaklık"), "##GradientOpacity", &opacity, 0.0f, 100.0f, "%.0f%%")) {
            stop.color[3] = opacity / 100.0f;
            changed = true;
        }
    }

    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    const float gap = 6.0f;
    const int count = static_cast<int>(presets().size());
    const float side = std::floor((ImGui::GetContentRegionAvail().x - gap * (count - 1)) / count);
    for (int i = 0; i < count; ++i) {
        if (i > 0) ImGui::SameLine(0.0f, gap);
        ImGui::PushID(i);
        const ImVec2 min = ImGui::GetCursorScreenPos();
        const ImVec2 max(min.x + side, min.y + 22.0f);
        if (ImGui::InvisibleButton("##GradientPreset", ImVec2(side, 22.0f))) {
            style.stops = presets()[i].stops;
            selected = 0;
            changed = true;
        }
        Kutil::GradientStyle preview;
        preview.stops = presets()[i].stops;
        strip(ImGui::GetWindowDrawList(), min, max, preview);
        ImGui::GetWindowDrawList()->AddRect(min, max, SircaTheme::u32(ImGui::IsItemHovered() ? SircaTheme::palette().accent : SircaTheme::palette().border), 3.0f);
        ImGui::SetItemTooltip("%s", tr(presets()[i].name));
        ImGui::PopID();
    }
    ImGui::EndDisabled();
    if (changed) GradientTool::changed(state);
}

void GradientEditor::maskPanel(Kdata::WorkspaceStateData& state) {
    Kdata::GradientToolContext& context = state.tools.gradientCtx;
    kindCombo("##GradientMaskKind", context.maskKind, 150.0f);
    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    SircaWidgets::toggle(tr("Başta gizli, sonda görünür"), &context.maskReversed);
    SircaWidgets::toggle(tr("Var olan maskeyle birleştir"), &context.maskMultiply);
    ImGui::SetItemTooltip("%s", tr("Açıkken önceki geçişler ve boyamalar kalır: iki kenarı ayrı ayrı soldurmak için."));
}

void GradientEditor::bar(Kdata::WorkspaceStateData& state, const ImVec2& position, float iconSide) {
    ToolboxUI::beginBar("Degrade Bar", position, iconSide);
    ToolboxUI::pushInlineFieldStyle(iconSide);
    if (GradientTool::paintsMask(state)) {
        Kdata::GradientToolContext& context = state.tools.gradientCtx;
        kindCombo("##GradientBarMaskKind", context.maskKind, 130.0f);
        ToolboxUI::popInlineFieldStyle();
        ToolboxUI::barSeparator(iconSide);
        if (ToolboxUI::toolButton("Ters##Degrade", Icon::Mirror_Horizontal, iconSide, context.maskReversed, tr("Başta gizli, sonda görünür"))) {
            context.maskReversed = !context.maskReversed;
        }
        ToolboxUI::barNext();
        if (ToolboxUI::toolButton("Birlestir##Degrade", Icon::Select_Intersect, iconSide, context.maskMultiply, tr("Var olan maskeyle birleştir"))) {
            context.maskMultiply = !context.maskMultiply;
        }
    } else {
        Kutil::GradientStyle& style = GradientTool::style(state);
        bool changed = kindCombo("##GradientBarKind", style.kind, 130.0f);
        ToolboxUI::popInlineFieldStyle();
        ToolboxUI::barNext();
        const ImVec2 min = ImGui::GetCursorScreenPos();
        const float height = ToolboxUI::buttonSide(iconSide);
        ImGui::Dummy(ImVec2(120.0f, height));
        strip(ImGui::GetWindowDrawList(), ImVec2(min.x, min.y + height * 0.2f), ImVec2(min.x + 120.0f, min.y + height * 0.8f), style);
        ToolboxUI::barNext();
        if (ToolboxUI::toolButton("Ters##Degrade", Icon::Mirror_Horizontal, iconSide, false, tr("Renkleri ters çevir"))) {
            style.reverse();
            changed = true;
        }
        if (GradientTool::selected(state) != nullptr) {
            ToolboxUI::barSeparator(iconSide);
            if (ToolboxUI::toolButton("Yeni##Degrade", Icon::Layers_Add, iconSide, state.gradientEdit.newLayer,
                                      tr("Sıradaki sürükleme yeni degrade katmanı açar"))) {
                state.gradientEdit.newLayer = !state.gradientEdit.newLayer;
            }
        }
        if (changed) GradientTool::changed(state);
    }
    ToolboxUI::endBar();
}

} // namespace Kui
