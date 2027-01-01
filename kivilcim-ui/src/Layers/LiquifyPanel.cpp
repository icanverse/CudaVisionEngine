#include "Layers/LiquifyPanel.h"

#include "Layers/ToolboxIconButton.h"
#include "Platform/Locale.h"
#include "Processing/LiquifyPipeline.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include <cmath>

using Kcore::tr;

namespace Kui {

namespace {

struct Mode {
    Kutil::WarpBrushMode mode;
    const char* id;
    Icon icon;
    const char* name;
    const char* tip;
};

constexpr Mode MODES[] = {
    {Kutil::WarpBrushMode::PUSH, "It##Sivi", Icon::Liquify, "İt", "Görüntüyü fırçayla birlikte sürükler"},
    {Kutil::WarpBrushMode::BLOAT, "Sisir##Sivi", Icon::Fullscreen, "Şişir", "Basılı tut: merkezden dışa büyütür (Alt: büzer)"},
    {Kutil::WarpBrushMode::PINCH, "Buz##Sivi", Icon::Fullscreen_Exit, "Büz", "Basılı tut: merkeze doğru küçültür (Alt: şişirir)"},
    {Kutil::WarpBrushMode::TWIRL, "Dondur##Sivi", Icon::Rotate_Free, "Döndür", "Basılı tut: merkezin çevresinde döndürür (Alt: ters yöne)"},
    {Kutil::WarpBrushMode::RESTORE, "Geri##Sivi", Icon::Erase, "Düzelt", "Fırçalanan yeri eski haline getirir"},
};

void modeButtons(Kdata::LiquifyToolContext& context, float iconSide, bool bar) {
    bool first = true;
    for (const Mode& mode : MODES) {
        if (!first) {
            if (bar) ToolboxUI::barNext();
            else ImGui::SameLine();
        }
        first = false;
        if (ToolboxUI::toolButton(mode.id, mode.icon, iconSide, context.mode == mode.mode, tr(mode.tip))) context.mode = mode.mode;
    }
}

void hint(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

} // namespace

void LiquifyPanel::panel(Kdata::WorkspaceStateData& state) {
    Kdata::LiquifyToolContext& context = state.tools.liquifyCtx;
    const bool usable = LiquifyPipeline::canLiquify(state.layers);
    ImGui::BeginDisabled(!usable);
    modeButtons(context, 22.0f, false);
    for (const Mode& mode : MODES) {
        if (mode.mode == context.mode) ImGui::TextUnformatted(tr(mode.name));
    }
    SircaWidgets::SliderOptions size;
    size.resetValue = 120.0f;
    size.logarithmic = true;
    SircaWidgets::propertySlider(tr("Boyut"), "##LiquifyRadius", &context.radius, 5.0f, 2000.0f, "%.0f px", size);
    float strength = context.strength * 100.0f;
    SircaWidgets::SliderOptions power;
    power.resetValue = 60.0f;
    if (SircaWidgets::propertySlider(tr("Güç"), "##LiquifyStrength", &strength, 1.0f, 100.0f, "%.0f%%", power)) context.strength = strength / 100.0f;

    const bool warped = usable && state.layers.layers[state.layers.activeLayerIndex].liquify != nullptr;
    ImGui::BeginDisabled(!warped);
    if (ImGui::Button(tr("Hepsini düzelt##Sivi"))) LiquifyPipeline::reset(state.layers);
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    hint(usable ? tr("Pikseller bozulmaz: istediğiniz zaman geri dönebilirsiniz. Seçim varsa yalnız içi değişir.")
                : tr("Arka plan, piksel, metin ya da şekil katmanı seçin; katman kilitliyse kilidini açın."));
}

void LiquifyPanel::bar(Kdata::WorkspaceStateData& state, const ImVec2& position, float iconSide) {
    ToolboxUI::beginBar("Sivilastirma Bar", position, iconSide);
    modeButtons(state.tools.liquifyCtx, iconSide, true);
    ToolboxUI::endBar();
}

} // namespace Kui
