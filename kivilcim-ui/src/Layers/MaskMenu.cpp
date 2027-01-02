#include "Layers/MaskMenu.h"
#include "Platform/Locale.h"

#include "Layers/GradientEditor.h"
#include "Layers/MenuCommands.h"
#include "Layers/ToolboxIconButton.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/MaskOperations.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"
#include "imgui.h"

using Kcore::tr;

namespace Kui {

namespace {

bool canApply(const Kdata::LayerData& layers, bool onAdjustment) {
    const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    return !onAdjustment && layer.type == Kdata::LayerType::PIXEL && !layer.isBackground && !layer.isLocked;
}

} // namespace

void MaskMenu::items(Kdata::WorkspaceStateData& state) {
    Kdata::LayerData& layers = state.layers;
    Kdata::PixelMask* mask = layers.activeMask();
    if (mask == nullptr) return;
    const bool onAdjustment = LayerAdjustments::findActive(layers) != nullptr;
    const bool editable = !layers.layers[layers.activeLayerIndex].isLocked;
    const bool selected = state.selection.hasSelection();
    const auto request = [&](const char* label, Kdata::MaskRequest value, bool enabled) {
        if (!Menu::item(label, nullptr, false, enabled)) return;
        if (!mask->exists()) MaskOperations::beginEditing(state);   // eklenen maske hemen boyanabilir
        layers.maskRequest = value;
    };

    if (!mask->exists()) {
        const bool shapes = onAdjustment && LayerAdjustments::findActive(layers)->hasMask();
        if (shapes) {
            request(tr("Seçim maskesini boyanabilir yap"), Kdata::MaskRequest::ADD, editable);
            return;
        }
        request(selected ? tr("Maske ekle (seçileni göster)") : tr("Maske ekle (hepsini göster)"), Kdata::MaskRequest::ADD, editable);
        request(selected ? tr("Maske ekle (seçileni gizle)") : tr("Maske ekle (hepsini gizle)"), Kdata::MaskRequest::ADD_HIDDEN, editable);
        return;
    }
    if (Menu::item(tr("Maskeyi fırçayla düzenle"), nullptr, MaskOperations::editing(layers), editable)) {
        if (layers.maskEditing) layers.maskEditing = false;
        else MaskOperations::beginEditing(state);
    }
    if (Menu::item(tr("Maske açık"), nullptr, mask->enabled)) mask->enabled = !mask->enabled;
    request(tr("Maskeyi ters çevir"), Kdata::MaskRequest::INVERT, editable);
    request(tr("Maskeyi seçimden kur"), Kdata::MaskRequest::FROM_SELECTION, editable && selected);
    if (canApply(layers, onAdjustment)) request(tr("Maskeyi piksellere uygula"), Kdata::MaskRequest::APPLY, true);
    request(tr("Maskeyi sil"), Kdata::MaskRequest::REMOVE, editable);
}

void MaskMenu::brushPanel(Kdata::WorkspaceStateData& state) {
    const ThemePalette& palette = SircaTheme::palette();
    Kdata::LayerData& layers = state.layers;
    Kdata::PixelMask* mask = layers.activeMask();
    if (mask == nullptr) return;
    Kdata::ToolData& tools = state.tools;
    const bool erasing = tools.activeCanvasTool == Kdata::CanvasTool::ERASE;
    Kdata::BrushToolContext& brush = tools.brushCtx;

    const Kdata::LayerAdjustment* adjustment = LayerAdjustments::findActive(layers);
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::TextWrapped("%s · %s", layers.layers[layers.activeLayerIndex].name.c_str(),
                       adjustment != nullptr ? tr("ayarın maskesi") : tr("katman maskesi"));
    ImGui::PopStyleColor();
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    // Fırçanın yönü; silgi hep tersini yapar.
    ImGui::BeginDisabled(tools.activeCanvasTool == Kdata::CanvasTool::GRADIENT);
    const bool reveal = brush.maskReveal != erasing;
    if (ToolboxUI::toolButton("Gizle##Maske", Icon::Hidden, 22.0f, !reveal, tr("Gizle: boyanan yer görünmez / ayar etkisiz"))) {
        brush.maskReveal = erasing;
    }
    ImGui::SameLine();
    if (ToolboxUI::toolButton("Goster##Maske", Icon::Visible, 22.0f, reveal, tr("Göster: boyanan yer görünür / ayar etkili"))) {
        brush.maskReveal = !erasing;
    }
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 14.0f);
    if (ToolboxUI::toolButton("Firca##Maske", Icon::Brush, 22.0f, tools.activeCanvasTool == Kdata::CanvasTool::BRUSH, tr("Fırça"))) tools.activeCanvasTool = Kdata::CanvasTool::BRUSH;
    ImGui::SameLine();
    if (ToolboxUI::toolButton("Silgi##Maske", Icon::Erase, 22.0f, erasing, tr("Silgi: fırçanın tersini yapar"))) {
        tools.activeCanvasTool = Kdata::CanvasTool::ERASE;
    }
    ImGui::SameLine();
    const bool gradient = tools.activeCanvasTool == Kdata::CanvasTool::GRADIENT;
    if (ToolboxUI::toolButton("Degrade##Maske", Icon::Gradient, 22.0f, gradient, tr("Degrade: maskeye yumuşak geçiş"))) {
        tools.activeCanvasTool = Kdata::CanvasTool::GRADIENT;
    }
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    if (gradient) {
        GradientEditor::maskPanel(state);
    } else {
    SircaWidgets::SliderOptions size;
    size.logarithmic = true;
    size.resetValue = 15.0f;
    SircaWidgets::propertySlider(tr("Boyut"), "##MaskeBoyut", erasing ? &tools.eraseCtx.radius : &brush.radius, 1.0f, 300.0f, "%.0f px", size);
    SircaWidgets::SliderOptions half;
    half.resetValue = 50.0f;
    SircaWidgets::SliderOptions full;
    full.resetValue = 100.0f;
    if (!erasing) {
        float hardness = brush.hardness * 100.0f;
        if (SircaWidgets::propertySlider(tr("Sertlik"), "##MaskeSertlik", &hardness, 0.0f, 100.0f, "%.0f%%", half)) brush.hardness = hardness / 100.0f;
    }
    float& strength = erasing ? tools.eraseCtx.opacity : brush.maskOpacity;
    float percent = strength * 100.0f;
    if (SircaWidgets::propertySlider(tr("Güç"), "##MaskeGuc", &percent, 0.0f, 100.0f, "%.0f%%", full)) strength = percent / 100.0f;
    }

    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    ImGui::Checkbox(tr("Gizlenen yeri kırmızı göster"), &layers.maskOverlay);
    ImGui::Checkbox(tr("Maske açık"), &mask->enabled);

    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    if (ImGui::Button(tr("Ters çevir##Maske"))) layers.maskRequest = Kdata::MaskRequest::INVERT;
    ImGui::SameLine();
    ImGui::BeginDisabled(!state.selection.hasSelection());
    if (ImGui::Button(tr("Seçimden kur##Maske"))) layers.maskRequest = Kdata::MaskRequest::FROM_SELECTION;
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
    if (ImGui::Button(tr("Maskeyi sil##Maske"))) layers.maskRequest = Kdata::MaskRequest::REMOVE;
    ImGui::PopStyleColor();
    if (canApply(layers, adjustment != nullptr)) {
        if (ImGui::Button(tr("Piksellere uygula##Maske"))) layers.maskRequest = Kdata::MaskRequest::APPLY;
        ImGui::SameLine();
    }
    if (ImGui::Button(tr("Düzenlemeyi bitir##Maske"))) layers.maskEditing = false;
}

} // namespace Kui
