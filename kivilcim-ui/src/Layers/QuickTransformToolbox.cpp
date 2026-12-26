#include "Layers/QuickTransformToolbox.h"
#include "Layers/ToolboxIconButton.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"
#include "Tools/TransformEdit.h"

#include <algorithm>
#include <cmath>

using Kui::TransformEdit;

void QuickTransformToolbox::render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide) {
    if (!state) return;
    Kdata::TransformEditData& edit = state->transformEdit;
    const bool available = TransformEdit::target(*state) != nullptr;

    ToolboxUI::beginBar("Donusturme Bar", position, iconSide);
    ImGui::BeginDisabled(!available);
    if (ToolboxUI::toolButton("Oran##Transform", Icon::Link, iconSide, edit.keepAspect, "Köşeden ölçeklerken oranı koru (Shift: tersi)")) {
        edit.keepAspect = !edit.keepAspect;
    }
    ToolboxUI::barNext();
    if (ToolboxUI::toolButton("Yatay##Transform", Icon::Mirror_Horizontal, iconSide, false, "Katmanı yatay çevir")) TransformEdit::flip(*state, true);
    ToolboxUI::barNext();
    if (ToolboxUI::toolButton("Dikey##Transform", Icon::Mirror_Vertical, iconSide, false, "Katmanı dikey çevir")) TransformEdit::flip(*state, false);
    ToolboxUI::barNext();
    if (ToolboxUI::toolButton("Bukme##Transform", Icon::Grid, iconSide, edit.warpMode, "Bükme: ağın noktalarını sürükle")) edit.warpMode = !edit.warpMode;
    ToolboxUI::barNext();
    if (ToolboxUI::toolButton("Sifirla##Transform", Icon::Undo, iconSide, false, "Dönüşümü sıfırla")) TransformEdit::reset(*state);
    ImGui::EndDisabled();

    ToolboxUI::barSeparator(iconSide);
    if (ToolboxUI::toolButton("Onayla##Transform", Icon::Accept, iconSide, false, "Bitti (Enter)")) {
        state->tools.lastFiredAction = Kdata::InstantAction::ACCEPT_ACTION;
    }
    ToolboxUI::barNext();
    if (ToolboxUI::toolButton("Iptal##Transform", Icon::Cancel, iconSide, false, "Vazgeç: baştaki haline dön (Esc)")) {
        state->tools.lastFiredAction = Kdata::InstantAction::CANCEL_ACTION;
    }
    ToolboxUI::endBar();
}

void QuickTransformToolbox::renderPanel(Kdata::WorkspaceStateData& state) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    Kdata::TransformEditData& edit = state.transformEdit;
    Kdata::Layer* layer = TransformEdit::target(state);
    if (layer == nullptr) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextWrapped("%s", TransformEdit::unavailableReason(state));
        ImGui::PopStyleColor();
        return;
    }

    Kdata::Transform& t = layer->transform;
    const float aspect = TransformEdit::aspect(state);
    const Kutil::RoiPoint center = TransformEdit::shapeBox(state, t).center();
    const float width = static_cast<float>(std::max(state.project.projectWidth, 1));
    const float height = static_cast<float>(std::max(state.project.projectHeight, 1));

    // Konum: içeriğin ortası (proje pikseli). Ölçek ve açı içeriğin ortası çevresinde değişir.
    const Kutil::RoiPoint placed = TransformEdit::affineMap(t, center, aspect);
    const float spacing = 6.0f;
    const float column = (ImGui::GetContentRegionAvail().x - spacing) * 0.5f;
    const auto field = [&](const char* id, const char* format, float value, float speed, float low, float high, float& out) {
        out = value;
        ImGui::SetNextItemWidth(column);
        return ImGui::DragFloat(id, &out, speed, low, high, format, ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_NoRoundToFormat);
    };
    float value = 0.0f;
    if (field("##TransformX", "X  %.0f px", placed.x * width, 1.0f, -100000.0f, 100000.0f, value)) t.posX += value / width - placed.x;
    ImGui::SetItemTooltip("İçeriğin ortası. Sürükle ya da çift tıklayıp yaz.");
    ImGui::SameLine(0.0f, spacing);
    if (field("##TransformY", "Y  %.0f px", placed.y * height, 1.0f, -100000.0f, 100000.0f, value)) t.posY += value / height - placed.y;

    const auto setScale = [&](float scaleX, float scaleY) {
        const auto limit = [](float scale) { return std::fabs(scale) >= 0.005f ? scale : std::copysign(0.005f, scale); };
        TransformEdit::centerPivot(state, t);
        TransformEdit::setAround(t, center, limit(scaleX), limit(scaleY), t.rotation, aspect);
    };
    if (field("##TransformW", "En  %%%.1f", t.scaleX * 100.0f, 0.5f, -10000.0f, 10000.0f, value)) {
        const float scale = value / 100.0f;
        setScale(scale, edit.keepAspect && t.scaleX != 0.0f ? t.scaleY * scale / t.scaleX : t.scaleY);
    }
    ImGui::SetItemTooltip("Genişlik ölçeği");
    ImGui::SameLine(0.0f, spacing);
    if (field("##TransformH", "Boy  %%%.1f", t.scaleY * 100.0f, 0.5f, -10000.0f, 10000.0f, value)) {
        const float scale = value / 100.0f;
        setScale(edit.keepAspect && t.scaleY != 0.0f ? t.scaleX * scale / t.scaleY : t.scaleX, scale);
    }
    ImGui::SetItemTooltip("Yükseklik ölçeği");
    if (field("##TransformAngle", "Açı  %.1f°", t.rotation, 0.2f, -360.0f, 360.0f, value)) {
        TransformEdit::centerPivot(state, t);
        TransformEdit::setAround(t, center, t.scaleX, t.scaleY, value, aspect);
    }
    ImGui::SameLine(0.0f, spacing);
    if (ImGui::Button("-90°##Transform", ImVec2((column - spacing) * 0.5f, 0.0f))) TransformEdit::rotateBy(state, -90.0f);
    ImGui::SameLine(0.0f, spacing);
    if (ImGui::Button("+90°##Transform", ImVec2((column - spacing) * 0.5f, 0.0f))) TransformEdit::rotateBy(state, 90.0f);
    Kui::SircaWidgets::toggle("Oranı koru##Transform", &edit.keepAspect);

    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    ImGui::SetNextItemWidth(column);
    if (ImGui::BeginCombo("##WarpPreset", edit.warpPreset >= 0 ? TransformEdit::preset(edit.warpPreset).name : (t.warp.active ? "Özel bükme" : "Bükme yok"))) {
        if (ImGui::Selectable("Bükme yok", !t.warp.active)) {
            TransformEdit::removeWarp(state);
            edit.warpPreset = -1;
        }
        for (int i = 0; i < TransformEdit::PRESET_COUNT; ++i) {
            if (ImGui::Selectable(TransformEdit::preset(i).name, edit.warpPreset == i)) {
                edit.warpPreset = i;
                TransformEdit::applyWarpPreset(state, i, edit.warpAmount);
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine(0.0f, spacing);
    if (ImGui::Button(edit.warpMode ? "Ağı kapat##Transform" : "Ağı düzenle##Transform", ImVec2(column, 0.0f))) edit.warpMode = !edit.warpMode;
    if (edit.warpPreset >= 0) {
        float amount = edit.warpAmount * 100.0f;
        if (Kui::SircaWidgets::propertySlider("Miktar", "##WarpAmount", &amount, -100.0f, 100.0f, "%.0f%%")) {
            edit.warpAmount = amount / 100.0f;
            TransformEdit::applyWarpPreset(state, edit.warpPreset, edit.warpAmount);
        }
    }

    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    ImGui::BeginDisabled(t.isIdentity());
    if (ImGui::Button("Sıfırla##Transform", ImVec2(column, 0.0f))) {
        TransformEdit::reset(state);
        edit.warpPreset = -1;
    }
    ImGui::SameLine(0.0f, spacing);
    if (layer->type == Kdata::LayerType::PIXEL) {
        if (ImGui::Button("Piksellere işle##Transform", ImVec2(column, 0.0f))) edit.rasterizeRequested = true;
        ImGui::SetItemTooltip("Dönüşümü kalıcı yapar; tuvalin dışında kalan kısım silinir");
    }
    ImGui::EndDisabled();
}
