#include "Layers/QuickRetouchToolbox.h"
#include "Platform/Locale.h"

#include "Layers/ToolboxIconButton.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include <cfloat>

using Kcore::tr;

namespace {

constexpr float MAX_RADIUS = 300.0f;

struct ScopeOption {
    Kdata::SampleScope value;
    const char* label;
    const char* tip;
};
constexpr ScopeOption SCOPES[] = {
    {Kdata::SampleScope::LAYER_AND_BELOW, "Katman ve altı", "Seçili katman ile altındakiler okunur; üstteki ışık, yazı ve ayarlar karışmaz."},
    {Kdata::SampleScope::ALL, "Görünen her şey", "Tuvalde görünen sonuç okunur."},
    {Kdata::SampleScope::LAYER, "Yalnız katman", "Yalnızca seçili katman okunur."},
};

void hint(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().textMuted);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

bool slider(const char* label, const char* id, float* value, float minimum, float maximum, const char* format, float reset, bool logarithmic = false) {
    Kui::SircaWidgets::SliderOptions options{logarithmic};
    options.resetValue = reset;
    return Kui::SircaWidgets::propertySlider(label, id, value, minimum, maximum, format, options);
}

bool percent(const char* label, const char* id, float* value, float reset) {
    float shown = *value * 100.0f;
    if (!slider(label, id, &shown, 0.0f, 100.0f, "%.0f%%", reset * 100.0f)) return false;
    *value = shown / 100.0f;
    return true;
}

void toolButtons(Kdata::ToolData& tools, float iconSide) {
    if (ToolboxUI::toolButton("Iyilestir##Retouch", Icon::Healing, iconSide, tools.activeCanvasTool == Kdata::CanvasTool::HEAL,
                              tr("İyileştir: dokuyu kaynaktan alır, rengi çevreye uydurur"))) {
        tools.activeCanvasTool = Kdata::CanvasTool::HEAL;
    }
    ImGui::SameLine();
    if (ToolboxUI::toolButton("Klonla##Retouch", Icon::Clone_Stamp, iconSide, tools.activeCanvasTool == Kdata::CanvasTool::CLONE_STAMP,
                              tr("Klonla: kaynağı olduğu gibi kopyalar"))) {
        tools.activeCanvasTool = Kdata::CanvasTool::CLONE_STAMP;
    }
}

} // namespace

bool QuickRetouchToolbox::scopeCombo(const char* id, Kdata::SampleScope& scope, float width) {
    const char* current = "";
    for (const ScopeOption& option : SCOPES) {
        if (option.value == scope) current = tr(option.label);
    }
    bool changed = false;
    ImGui::SetNextItemWidth(width);
    if (ImGui::BeginCombo(id, current)) {
        for (const ScopeOption& option : SCOPES) {
            if (ImGui::Selectable(tr(option.label), option.value == scope)) {
                scope = option.value;
                changed = true;
            }
            ImGui::SetItemTooltip("%s", tr(option.tip));
        }
        ImGui::EndCombo();
    }
    return changed;
}

void QuickRetouchToolbox::render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide) {
    if (!state) return;
    Kdata::RetouchToolContext& context = state->tools.retouchCtx;

    ToolboxUI::beginBar("Rotus Bar", position, iconSide);
    toolButtons(state->tools, iconSide);
    ToolboxUI::barSeparator(iconSide);

    ToolboxUI::barLabel(tr("Boyut"), iconSide);
    ToolboxUI::barNext();
    ToolboxUI::pushInlineFieldStyle(iconSide);
    ImGui::SetNextItemWidth(150.0f);
    Kui::SircaWidgets::slider("##RetouchRadius", &context.radius, 1.0f, MAX_RADIUS, "%.0f px", Kui::SircaWidgets::SliderOptions{true});
    ToolboxUI::popInlineFieldStyle();
    ToolboxUI::barNext();
    ToolboxUI::barLabel(tr("Sertlik"), iconSide);
    ToolboxUI::barNext();
    ToolboxUI::pushInlineFieldStyle(iconSide);
    ToolboxUI::percentSlider("##RetouchHardness", context.hardness, 110.0f);
    ToolboxUI::popInlineFieldStyle();
    ToolboxUI::barSeparator(iconSide);

    ToolboxUI::barLabel(tr("Örnek"), iconSide);
    ToolboxUI::barNext();
    ToolboxUI::pushInlineFieldStyle(iconSide);
    scopeCombo("##RetouchScope", context.scope, 150.0f);
    ToolboxUI::popInlineFieldStyle();
    ToolboxUI::endBar();
}

void QuickRetouchToolbox::renderPanel(Kdata::WorkspaceStateData& state) {
    Kdata::RetouchToolContext& context = state.tools.retouchCtx;
    const bool healing = state.tools.activeCanvasTool == Kdata::CanvasTool::HEAL;

    toolButtons(state.tools, 22.0f);
    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    slider(tr("Boyut"), "##InsRetouchRadius", &context.radius, 1.0f, MAX_RADIUS, "%.0f px", 30.0f, true);
    percent(tr("Sertlik"), "##InsRetouchHardness", &context.hardness, 0.6f);
    percent(tr("Opaklık"), "##InsRetouchOpacity", &context.opacity, 1.0f);
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(tr("Örnek"));
    ImGui::SameLine(90.0f);
    scopeCombo("##InsRetouchScope", context.scope, -FLT_MIN);
    if (healing) {
        Kui::SircaWidgets::toggle(tr("Kaynağı kendisi bulsun"), &context.automaticSource);
        ImGui::SetItemTooltip(tr("Boyanan yer çevresindeki dokuyla doldurulur. Alt+tık ile kaynak seçmek bunu kapatır."));
    }
    ImGui::BeginDisabled(healing && context.automaticSource);
    if (Kui::SircaWidgets::toggle(tr("Kaynak fırçayla ilerlesin"), &context.aligned)) context.hasOffset = false;
    ImGui::SetItemTooltip(tr("Kapalıyken her vuruş, seçilen kaynak noktasından yeniden başlar."));
    ImGui::EndDisabled();
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    if (healing && context.automaticSource) hint(tr("Lekenin üstünü boyayın. Alt+tık: kaynağı kendiniz seçin."));
    else if (!context.hasSource) hint(tr("Önce Alt+tık ile kaynak noktayı seçin."));
    else hint(tr("Alt+tık: kaynağı değiştir. Sonuç ayrı bir rötuş katmanına yazılır, özgün görüntü değişmez."));

    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    renderFill(state);
}

void QuickRetouchToolbox::renderFill(Kdata::WorkspaceStateData& state) {
    Kdata::ContentFillContext& context = state.tools.fillCtx;
    ImGui::SeparatorText(tr("İçeriğe duyarlı doldur"));
    ImGui::BeginDisabled(!state.selection.hasSelection());
    slider(tr("Genişlet"), "##InsFillExpand", &context.expand, 0.0f, 60.0f, "%.0f px", 4.0f);
    percent(tr("Renk uyumu"), "##InsFillColor", &context.colorAdaptation, 1.0f);
    if (ImGui::Button(tr("Seçimi doldur  Shift+Del"))) state.tools.lastFiredAction = Kdata::InstantAction::CONTENT_FILL;
    ImGui::SameLine();
    if (ImGui::Button(tr("Başka sonuç dene"))) {
        ++context.seed;
        state.tools.lastFiredAction = Kdata::InstantAction::CONTENT_FILL;
    }
    ImGui::SetItemTooltip(tr("Aynı seçimi farklı bir başlangıçla yeniden doldurur."));
    ImGui::EndDisabled();
    if (!state.selection.hasSelection()) hint(tr("Kaldırılacak yeri bir seçim aracıyla seçin."));
}
