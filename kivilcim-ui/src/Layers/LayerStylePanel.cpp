#include "Layers/LayerStylePanel.h"

#include "Platform/Locale.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"
#include "imgui.h"

#include <cfloat>
#include <optional>
#include <string>

using Kcore::tr;
using Kutil::StyleEffect;
using Kutil::StyleKind;

namespace Kui {

namespace {

// Listedeki sıra: en çok kullanılan üstte.
constexpr StyleKind ORDER[] = {StyleKind::NEON, StyleKind::RIM, StyleKind::SHADOW, StyleKind::STROKE, StyleKind::GLOW, StyleKind::INNER_SHADOW,
                               StyleKind::INNER_GLOW, StyleKind::BEVEL, StyleKind::COLOR};

std::optional<Kutil::LayerStyles> copied;
std::optional<StyleKind> revealed;      // menüden açılan stil: panelde görünür yere kaydırılır

Kdata::Layer* target(Kdata::WorkspaceStateData& state) {
    if (!state.layers.hasActiveLayer()) return nullptr;
    Kdata::Layer& layer = state.layers.layers[state.layers.activeLayerIndex];
    return Kdata::canStyle(layer) && !layer.isLocked ? &layer : nullptr;
}

void slider(const char* label, const char* id, float& value, float minimum, float maximum, const char* format, float reset, bool logarithmic = false) {
    SircaWidgets::SliderOptions options;
    options.resetValue = reset;
    options.logarithmic = logarithmic;
    SircaWidgets::propertySlider(label, id, &value, minimum, maximum, format, options);
}

void percent(const char* label, const char* id, float& value, float reset, float maximum = 100.0f) {
    float shown = value * 100.0f;
    SircaWidgets::SliderOptions options;
    options.resetValue = reset * 100.0f;
    if (SircaWidgets::propertySlider(label, id, &shown, 0.0f, maximum, "%.0f%%", options)) value = shown / 100.0f;
}

void color(const char* label, const char* id, float (&value)[3]) {
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(label);
    ImGui::PopStyleColor();
    ImGui::SameLine(SircaWidgets::LABEL_COLUMN);
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::ColorEdit3(id, value, ImGuiColorEditFlags_DisplayHex | ImGuiColorEditFlags_NoLabel | ImGuiColorEditFlags_PickerHueWheel);
}

void choice(const char* label, const char* id, int& value, std::initializer_list<const char*> names) {
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(label);
    ImGui::PopStyleColor();
    ImGui::SameLine(SircaWidgets::LABEL_COLUMN);
    ImGui::SetNextItemWidth(-FLT_MIN);
    const int shown = value >= 0 && value < static_cast<int>(names.size()) ? value : 0;
    if (!ImGui::BeginCombo(id, names.begin()[shown])) return;
    for (int i = 0; i < static_cast<int>(names.size()); ++i) {
        if (ImGui::Selectable(names.begin()[i], i == shown)) value = i;
    }
    ImGui::EndCombo();
}

// Çizgiyle çizilmiş şekilde neon borusu çizginin kendisidir; kalınlığı şeklin kalınlığıdır.
bool drawnAsLine(const Kdata::Layer& layer) {
    return layer.type == Kdata::LayerType::SHAPE && layer.shape.type != Kdata::ShapeType::GRADIENT &&
           (layer.shape.type == Kdata::ShapeType::LINE || layer.shape.style.drawMode == Kdata::ShapeDrawMode::STROKE);
}

void controls(Kdata::Layer& layer, StyleKind kind, StyleEffect& effect) {
    const StyleEffect reset = Kutil::LayerStyles::defaults()[static_cast<std::size_t>(kind)];
    switch (kind) {
        case StyleKind::NEON: {
            color(tr("Renk"), "##Color", effect.color);
            percent(tr("Işık gücü"), "##Power", effect.opacity, reset.opacity, 300.0f);
            slider(tr("Yarıçap"), "##Size", effect.size, 1.0f, 1000.0f, "%.0f px", reset.size, true);
            const bool line = drawnAsLine(layer) && effect.mode == static_cast<int>(Kutil::NeonMode::LAYER);
            slider(tr("Kalınlık"), "##Thickness", line ? layer.shape.style.thickness : effect.distance, 0.5f, 100.0f, "%.1f px", reset.distance, true);
            percent(tr("Beyaz çekirdek"), "##Core", effect.amount, reset.amount);
            choice(tr("Işıyan"), "##Mode", effect.mode, {tr("Katmanın kendisi"), tr("Yalnız kenarı")});
            return;
        }
        case StyleKind::RIM:
            color(tr("Renk"), "##Color", effect.color);
            percent(tr("Işık gücü"), "##Power", effect.opacity, reset.opacity, 300.0f);
            slider(tr("Genişlik"), "##Size", effect.size, 1.0f, 500.0f, "%.0f px", reset.size, true);
            slider(tr("Işık yönü"), "##Angle", effect.angle, -180.0f, 180.0f, "%.0f°", reset.angle);
            percent(tr("Sarma"), "##Wrap", effect.amount, reset.amount);
            choice(tr("Nereden"), "##Mode", effect.mode, {tr("Tek yandan"), tr("İki yandan")});
            if (effect.mode == static_cast<int>(Kutil::RimMode::BOTH_SIDES)) color(tr("İkinci renk"), "##Color2", effect.color2);
            return;
        case StyleKind::STROKE:
            color(tr("Renk"), "##Color", effect.color);
            slider(tr("Kalınlık"), "##Size", effect.size, 0.5f, 200.0f, "%.1f px", reset.size, true);
            choice(tr("Yeri"), "##Mode", effect.mode, {tr("Dışında"), tr("İçinde"), tr("Ortada")});
            percent(tr("Opaklık"), "##Opacity", effect.opacity, reset.opacity);
            return;
        case StyleKind::COLOR:
            color(tr("Renk"), "##Color", effect.color);
            percent(tr("Opaklık"), "##Opacity", effect.opacity, reset.opacity);
            return;
        case StyleKind::BEVEL:
            slider(tr("Genişlik"), "##Size", effect.size, 1.0f, 200.0f, "%.0f px", reset.size, true);
            percent(tr("Derinlik"), "##Amount", effect.amount, reset.amount, 200.0f);
            slider(tr("Işık yönü"), "##Angle", effect.angle, -180.0f, 180.0f, "%.0f°", reset.angle);
            percent(tr("Opaklık"), "##Opacity", effect.opacity, reset.opacity);
            color(tr("Aydınlık"), "##Color", effect.color);
            color(tr("Gölge"), "##Color2", effect.color2);
            return;
        case StyleKind::GLOW:
        case StyleKind::INNER_GLOW:
            color(tr("Renk"), "##Color", effect.color);
            percent(tr("Güç"), "##Opacity", effect.opacity, reset.opacity);
            slider(tr("Yarıçap"), "##Size", effect.size, 1.0f, 500.0f, "%.0f px", reset.size, true);
            percent(tr("Yayılma"), "##Amount", effect.amount, reset.amount);
            return;
        case StyleKind::SHADOW:
        case StyleKind::INNER_SHADOW:
            color(tr("Renk"), "##Color", effect.color);
            percent(tr("Opaklık"), "##Opacity", effect.opacity, reset.opacity);
            slider(tr("Yumuşaklık"), "##Size", effect.size, 0.0f, 500.0f, "%.0f px", reset.size);
            slider(tr("Uzaklık"), "##Distance", effect.distance, 0.0f, 500.0f, "%.0f px", reset.distance);
            slider(tr("Işık yönü"), "##Angle", effect.angle, -180.0f, 180.0f, "%.0f°", reset.angle);
            percent(tr("Yayılma"), "##Amount", effect.amount, reset.amount);
            return;
    }
}

} // namespace

const char* LayerStylePanel::name(StyleKind kind) {
    switch (kind) {
        case StyleKind::SHADOW: return tr("Gölge");
        case StyleKind::INNER_SHADOW: return tr("İç gölge");
        case StyleKind::GLOW: return tr("Dış ışıma");
        case StyleKind::INNER_GLOW: return tr("İç ışıma");
        case StyleKind::STROKE: return tr("Kontur");
        case StyleKind::COLOR: return tr("Renk kaplama");
        case StyleKind::BEVEL: return tr("Kabartma");
        case StyleKind::NEON: return tr("Neon");
        case StyleKind::RIM: return tr("Kenar ışığı");
    }
    return "";
}

void LayerStylePanel::open(Kdata::WorkspaceStateData& state) {
    if (target(state) == nullptr) return;
    state.tools.layerStylePanel = true;
    state.tools.lightEffectsPanel = false;
    state.tools.activeCanvasTool = Kdata::CanvasTool::NONE;
    state.tools.activeAdjustment.clear();
    state.tools.activePluginPanel.clear();
    state.layers.activeAdjustmentId = -1;
}

void LayerStylePanel::open(Kdata::WorkspaceStateData& state, StyleKind kind) {
    Kdata::Layer* layer = target(state);
    if (layer == nullptr) return;
    enable(*layer, kind);
    revealed = kind;
    open(state);
}

void LayerStylePanel::enable(Kdata::Layer& layer, StyleKind kind) {
    StyleEffect& effect = layer.styles.at(kind);
    if (effect.enabled) return;
    // İlk açılışta neonun biçimi katmana göre seçilir; sonra kullanıcının seçimi korunur.
    if (kind == StyleKind::NEON && effect == Kutil::LayerStyles::defaults()[static_cast<std::size_t>(kind)]) {
        const bool self = drawnAsLine(layer) || layer.type == Kdata::LayerType::TEXT;
        effect.mode = static_cast<int>(self ? Kutil::NeonMode::LAYER : Kutil::NeonMode::CONTOUR);
    }
    effect.enabled = true;
}

void LayerStylePanel::panel(Kdata::WorkspaceStateData& state, Kdata::Layer& layer) {
    const ThemePalette& palette = SircaTheme::palette();
    SircaTheme::pushFont(FontRole::MEDIUM);
    ImGui::TextUnformatted(tr("Katman stilleri"));
    SircaTheme::popFont();
    ImGui::SameLine();
    const char* close = tr("Kapat");
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(close).x - ImGui::GetStyle().FramePadding.x * 2.0f);
    if (ImGui::Button(close)) state.tools.layerStylePanel = false;
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::TextUnformatted(layer.name.c_str());
    ImGui::PopStyleColor();

    ImGui::BeginDisabled(layer.isLocked);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::BeginChild("LayerStyles", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None);
    ImGui::PopStyleVar();
    for (const StyleKind kind : ORDER) {
        ImGui::PushID(static_cast<int>(kind));
        StyleEffect& effect = layer.styles.at(kind);
        bool enabled = effect.enabled;
        if (SircaWidgets::toggle(name(kind), &enabled)) {
            if (enabled) enable(layer, kind);
            else effect.enabled = false;
        }
        if (revealed == kind) {
            ImGui::SetScrollHereY(0.0f);
            revealed.reset();
        }
        if (effect.enabled) {
            controls(layer, kind, effect);
            ImGui::Dummy(ImVec2(0.0f, 4.0f));
        }
        ImGui::PopID();
    }
    if (layer.type != Kdata::LayerType::ADJUSTMENT) {
    ImGui::Separator();
    percent(tr("İçerik opaklığı"), "##Fill", layer.styles.fillOpacity, 1.0f);
    ImGui::SetItemTooltip(tr("Katmanın kendi görüntüsünü saydamlaştırır, stiller aynı kalır."));
    }
    ImGui::EndChild();
    ImGui::EndDisabled();
}

void LayerStylePanel::copy(const Kdata::Layer& layer) { copied = layer.styles; }
bool LayerStylePanel::canPaste() { return copied.has_value(); }

void LayerStylePanel::paste(Kdata::WorkspaceStateData& state) {
    if (Kdata::Layer* layer = target(state); layer != nullptr && copied) layer->styles = *copied;
}

void LayerStylePanel::clear(Kdata::WorkspaceStateData& state) {
    if (Kdata::Layer* layer = target(state); layer != nullptr) layer->styles = {};
}

} // namespace Kui
