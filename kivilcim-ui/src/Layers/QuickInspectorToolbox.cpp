#include "Layers/QuickInspectorToolbox.h"
#include "Platform/Locale.h"
#include "Layers/AdjustmentEditors.h"
#include "Plugins/PluginIcons.h"
#include "Plugins/PluginUi.h"
#include "Layers/QuickContextToolbox.h"
#include "Layers/QuickRetouchToolbox.h"
#include "Layers/QuickTransformToolbox.h"
#include "Layers/ToolboxIconButton.h"
#include "Data/ToolRegistry.h"
#include "Dialogs/DialogFrame.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/LightEffects.h"
#include "Processing/MaskOperations.h"
#include "Layers/GradientEditor.h"
#include "Layers/LayerStylePanel.h"
#include "Layers/LightEffectsPanel.h"
#include "Layers/LiquifyPanel.h"
#include "Layers/MaskMenu.h"
#include "Layers/QuickActions.h"
#include "Persistence/FileDialogs.h"
#include "Io/MaterialFile.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"
#include "imgui.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using Kcore::tr;

namespace {

constexpr float HISTOGRAM_HEIGHT = 72.0f;

// Başlık satırı: ikon + ad, altında açıklama.
void toolHeading(Icon icon, const std::string& title, const std::string& info, unsigned int customTexture = 0) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const float iconSide = 22.0f;

    if (customTexture != 0) {
        ImGui::ImageWithBg((ImTextureID)(intptr_t)customTexture, ImVec2(iconSide, iconSide), ImVec2(0.0f, 0.0f),
                           ImVec2(1.0f, 1.0f), ImVec4(0.0f, 0.0f, 0.0f, 0.0f), palette.accent);
    } else {
        ToolboxUI::iconImage(icon, ImVec2(iconSide, iconSide), palette.accent);
    }
    ImGui::SameLine(0.0f, 10.0f);

    Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
    const float textOffset = (iconSide - ImGui::GetTextLineHeight()) * 0.5f;
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + textOffset);
    ImGui::TextUnformatted(title.c_str());
    Kui::SircaTheme::popFont();

    if (!info.empty()) {
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextWrapped("%s", info.c_str());
        ImGui::PopStyleColor();
    }
    ImGui::Dummy(ImVec2(0.0f, 8.0f));
}

// Küçük, soluk açıklama metni.
void hintText(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().textFaint);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

void fieldLabel(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
}

// Büyük renk çarkı (ortada); alfa çubuğu istenirse opaklığı da taşır.
constexpr float COLOR_STAGE_SIDE = 196.0f;
constexpr float SCALE_SLIDER_WIDTH = Kui::SircaWidgets::VERTICAL_SLIDER_WIDTH;

void colorStage(const char* id, float* color, bool withAlpha) {
    ImGuiColorEditFlags flags = ImGuiColorEditFlags_PickerHueWheel | ImGuiColorEditFlags_NoSidePreview |
                                ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel;
    if (withAlpha) flags |= ImGuiColorEditFlags_AlphaBar;
    ImGui::BeginGroup();
    ImGui::SetNextItemWidth(COLOR_STAGE_SIDE);
    if (withAlpha) ImGui::ColorPicker4(id, color, flags);
    else ImGui::ColorPicker3(id, color, flags);
    ImGui::EndGroup();
}

// Silgi için çark yerine yarıçap önizlemesi.
void eraserStage(float radius) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const ImVec2 min = ImGui::GetCursorScreenPos();
    const ImVec2 max(min.x + COLOR_STAGE_SIDE, min.y + COLOR_STAGE_SIDE);
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(min, max, Kui::SircaTheme::u32(palette.thumbnailBg), 10.0f);
    const ImVec2 center((min.x + max.x) * 0.5f, (min.y + max.y) * 0.5f);
    const float shown = std::min(radius, COLOR_STAGE_SIDE * 0.45f);
    drawList->AddCircle(center, shown, Kui::SircaTheme::u32(palette.accent), 64, 2.0f);
    ImGui::Dummy(ImVec2(COLOR_STAGE_SIDE, COLOR_STAGE_SIDE));
}

// Sahnenin (renk çarkı / silgi önizlemesi) yanındaki ölçekli kaydırıcı sütunları.
// Kaydırıcılar sahneyle aynı üst kenara ve aynı yüksekliğe oturur, kalan
// genişliğe eşit aralıkla dağılır.
class StageColumns {
public:
    explicit StageColumns(int columnCount) : count(columnCount), top(ImGui::GetCursorPosY()) {}

    // Sahne çizildikten hemen sonra çağrılır.
    void stageDone() {
        height = ImGui::GetItemRectSize().y;
        ImGui::SameLine(0.0f, 8.0f);
        left = ImGui::GetCursorPosX();
        columnWidth = ImGui::GetContentRegionAvail().x / static_cast<float>(count);
    }

    // Sıradaki sütuna geçer; kaydırıcının yüksekliğini döndürür.
    float next() {
        ImGui::SetCursorPos(ImVec2(left + columnWidth * index + (columnWidth - SCALE_SLIDER_WIDTH) * 0.5f, top));
        ++index;
        return height;
    }

private:
    int count = 1;
    int index = 0;
    float top = 0.0f;
    float left = 0.0f;
    float columnWidth = 0.0f;
    float height = COLOR_STAGE_SIDE;
};

// Ölçekli dikey kaydırıcı (SircaWidgets); sahne panelinde tekerlek de çalışır.
bool scaleSlider(const char* label, const char* id, float* value, float minValue, float maxValue, float height,
                 const char* format, bool logarithmic = false, float resetValue = Kui::SircaWidgets::NO_RESET) {
    Kui::SircaWidgets::SliderOptions options;
    options.logarithmic = logarithmic;
    options.resetValue = resetValue;
    options.wheel = true;
    return Kui::SircaWidgets::verticalSlider(label, id, value, minValue, maxValue, height, format, options);
}

bool scalePercent(const char* label, const char* id, float* value, float height, float resetValue) {
    float percent = *value * 100.0f;
    const bool changed = scaleSlider(label, id, &percent, 0.0f, 100.0f, height, "%.0f%%", false, resetValue * 100.0f);
    if (changed) *value = percent / 100.0f;
    return changed;
}

// Ayar satırı: etiket + yatay kaydırıcı, çift tık varsayılan değer.
bool propertySlider(const char* label, const char* id, float* value, float minValue, float maxValue,
                    const char* format, float resetValue) {
    Kui::SircaWidgets::SliderOptions options;
    options.resetValue = resetValue;
    return Kui::SircaWidgets::propertySlider(label, id, value, minValue, maxValue, format, options);
}

// Materyal ayarı: adı uzun olabilir, bu yüzden etiket sütunu daha geniştir.
constexpr float VALUE_COLUMN = 170.0f;

bool exposedSlider(const char* label, float* value, float minimum, float maximum, float resetValue) {
    ImGui::AlignTextToFramePadding();
    fieldLabel(label);
    ImGui::SameLine(VALUE_COLUMN);
    ImGui::SetNextItemWidth(-FLT_MIN);
    Kui::SircaWidgets::SliderOptions options;
    options.resetValue = resetValue;
    return Kui::SircaWidgets::slider("##Exposed", value, minimum, maximum, maximum - minimum >= 50.0f ? "%.0f" : "%.2f", options);
}

// Hazır renkler: panel genişliğine eşit dağılır; tıklanınca rengi alır (alfa korunur).
void swatchRow(float* color) {
    static const ImVec4 presets[] = {
        {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {1.0f, 0.45f, 0.0f, 1.0f},
        {0.9f, 0.15f, 0.15f, 1.0f}, {1.0f, 0.85f, 0.1f, 1.0f}, {0.2f, 0.75f, 0.3f, 1.0f}, {0.1f, 0.75f, 0.85f, 1.0f},
        {0.2f, 0.4f, 0.95f, 1.0f}, {0.6f, 0.3f, 0.9f, 1.0f}, {0.95f, 0.4f, 0.7f, 1.0f}, {0.45f, 0.3f, 0.2f, 1.0f}
    };
    constexpr int COUNT = static_cast<int>(sizeof(presets) / sizeof(presets[0]));
    constexpr float GAP = 6.0f;
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    if (color == nullptr) return;

    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const float side = std::floor((ImGui::GetContentRegionAvail().x - GAP * (COUNT - 1)) / COUNT);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, side * 0.5f);
    for (int i = 0; i < COUNT; ++i) {
        ImGui::PushID(i);
        if (i > 0) ImGui::SameLine(0.0f, GAP);
        if (ImGui::ColorButton("##Preset", presets[i], ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoAlpha |
                               ImGuiColorEditFlags_NoBorder, ImVec2(side, side))) {
            color[0] = presets[i].x;
            color[1] = presets[i].y;
            color[2] = presets[i].z;
        }
        // Seçili renk halkayla gösterilir.
        if (std::fabs(color[0] - presets[i].x) < 0.01f && std::fabs(color[1] - presets[i].y) < 0.01f &&
            std::fabs(color[2] - presets[i].z) < 0.01f) {
            const ImVec2 min = ImGui::GetItemRectMin();
            const ImVec2 max = ImGui::GetItemRectMax();
            ImGui::GetWindowDrawList()->AddCircle(ImVec2((min.x + max.x) * 0.5f, (min.y + max.y) * 0.5f),
                                                  side * 0.5f + 2.5f, Kui::SircaTheme::u32(palette.accent), 24, 1.5f);
        }
        ImGui::PopID();
    }
    ImGui::PopStyleVar();
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
}

} // namespace

QuickInspectorToolbox::QuickInspectorToolbox() {}
QuickInspectorToolbox::~QuickInspectorToolbox() {}

float QuickInspectorToolbox::getPanelTop() {
    return ToolboxUI::PANEL_MARGIN;
}

void QuickInspectorToolbox::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    if (!state) return;
    (void)displayHeight;

    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    ImGui::SetCursorPos(ImVec2(displayWidth - getPanelWidth() - ToolboxUI::PANEL_MARGIN, getPanelTop()));
    ToolboxUI::pushDockedPanelStyle();

    ImGui::BeginChild("ContextPanel", ImVec2(getPanelWidth(), getPanelHeight()), ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::TextUnformatted(tr("ÖZELLİKLER"));
    ImGui::PopStyleColor();
    Kui::SircaTheme::popFont();
    Kui::AdjustmentEditors::compositeHistogram(state->colorTools.composite, ImVec2(0.0f, HISTOGRAM_HEIGHT));
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    Kdata::Layer* activeLayer = nullptr;
    if (state->layers.activeLayerIndex >= 0 && state->layers.activeLayerIndex < static_cast<int>(state->layers.layers.size())) {
        activeLayer = &state->layers.layers[state->layers.activeLayerIndex];
    }

    const bool paintsMask = Kui::MaskOperations::editing(state->layers) &&
                            (state->tools.activeCanvasTool == Kdata::CanvasTool::BRUSH ||
                             state->tools.activeCanvasTool == Kdata::CanvasTool::ERASE ||
                             state->tools.activeCanvasTool == Kdata::CanvasTool::GRADIENT);
    const Kplugin::UiItem* pluginPanel = Kui::PluginUi::find(state->tools.activePluginPanel);
    // Ayar, araç ya da eklenti paneli seçilince stil paneli kapanır.
    if (state->tools.isAdjustmentActive() || state->tools.activeCanvasTool != Kdata::CanvasTool::NONE || pluginPanel != nullptr) {
        state->tools.layerStylePanel = false;
        state->tools.lightEffectsPanel = false;
    }
    // Panel açıkken ya da bir efektin grubu seçiliyken (başka araç yokken) ışık efektleri görünür.
    const bool lightEffects = state->tools.lightEffectsPanel || (Kui::LightEffects::activeGroup(state->layers) != nullptr &&
                                                                 state->tools.activeCanvasTool == Kdata::CanvasTool::NONE && pluginPanel == nullptr);
    if (state->tools.isAdjustmentActive()) {
        renderAdjustment(state);
    } else if (paintsMask) {
        const bool gradient = state->tools.activeCanvasTool == Kdata::CanvasTool::GRADIENT;
        toolHeading(Icon::Mask, gradient ? tr("Maskede degrade") : tr("Maske fırçası"), std::string());
        Kui::MaskMenu::brushPanel(*state);
    } else if (lightEffects && !state->tools.layerStylePanel) {
        Kui::LightEffectsPanel::panel(*state);
    } else if (state->tools.layerStylePanel && activeLayer != nullptr && Kdata::canStyle(*activeLayer)) {
        Kui::LayerStylePanel::panel(*state, *activeLayer);
    } else if (pluginPanel != nullptr) {
        Kui::PluginUi::panel(*pluginPanel);
        ImGui::Dummy(ImVec2(0.0f, 4.0f));
        if (ImGui::Button(tr("Kapat##EklentiPaneli"))) state->tools.activePluginPanel.clear();
    } else if (activeLayer != nullptr && activeLayer->type == Kdata::LayerType::MATERIAL) {
        renderMaterialLayer(state, *activeLayer);
    } else if (activeLayer != nullptr && activeLayer->type == Kdata::LayerType::DEPTH) {
        renderDepthLayer(state, *activeLayer);
    } else {
        renderCanvasTool(state);
    }

    ImGui::EndChild();
    ToolboxUI::popDockedPanelStyle();
}

void QuickInspectorToolbox::renderAdjustment(Kdata::WorkspaceStateData* state) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const std::string activeAdjustment = state->tools.activeAdjustment;

    if (const UIRegistry::AdjustmentUI_Info* info = UIRegistry::ToolRegistry::findAdjustmentTool(activeAdjustment)) {
        // Açıklama başlığın ipucundadır: yer düzenleyiciye kalır.
        ImGui::BeginGroup();
        toolHeading(info->icon, info->tooltip, std::string(), Kui::PluginIcons::texture(info->iconFile));
        ImGui::EndGroup();
        if (!info->info.empty()) ImGui::SetItemTooltip("%s", info->info.c_str());
    }

    // Ayar seçili katmanın alt öğesidir; kaydırıcılar onu düzenler.
    Kdata::LayerAdjustment* layerAdjustment = Kui::LayerAdjustments::findActive(state->layers);
    if (layerAdjustment == nullptr) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextWrapped(Kui::LayerAdjustments::canAdjust(state->layers)
                               ? tr("Ayar seçili katmana eklenir. Sağdaki panelden bir ayar seçin.")
                               : tr("Seçili katmana ayar uygulanamaz (fiziksel veya kilitli katman)."));
        ImGui::PopStyleColor();
        return;
    }

    const Kdata::Layer& owner = state->layers.layers[state->layers.activeLayerIndex];
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::Text("%s · %s", owner.name.c_str(), layerAdjustment->pixelMask.exists() ? tr("maske") : (layerAdjustment->hasMask() ? tr("seçim") : tr("tüm katman")));
    ImGui::PopStyleColor();

    // Maske: aktif seçimden alınır veya kaldırılır (ayar tüm katmana döner).
    const bool hasSelection = state->selection.hasSelection();
    if (!layerAdjustment->hasMask()) {
        // Düğmeler sığıyorsa aynı satırda, uzun katman adında alt satırda.
        const float buttons = ImGui::CalcTextSize(tr("Maskeyi boya##AdjMask"), nullptr, true).x +
                              ImGui::CalcTextSize(tr("Seçime uygula##AdjMask"), nullptr, true).x +
                              ImGui::GetStyle().FramePadding.x * 4.0f + ImGui::GetStyle().ItemSpacing.x + 10.0f;
        if (ImGui::GetItemRectSize().x + buttons <= ImGui::GetContentRegionAvail().x) ImGui::SameLine(0.0f, 10.0f);
    }
    if (ImGui::SmallButton(tr("Maskeyi boya##AdjMask"))) Kui::MaskOperations::beginEditing(*state);
    ImGui::SetItemTooltip(tr("Ayarın nerede etkili olacağını fırçayla boya"));
    ImGui::SameLine();
    ImGui::BeginDisabled(!hasSelection);
    if (ImGui::SmallButton(layerAdjustment->hasMask() ? tr("Seçimle güncelle##AdjMask") : tr("Seçime uygula##AdjMask"))) {
        Kui::LayerAdjustments::setMaskFromSelection(*state);
    }
    ImGui::EndDisabled();
    if (!hasSelection) ImGui::SetItemTooltip(tr("Önce tuvalde bir alan seçin"));
    if (layerAdjustment->hasMask()) {
        ImGui::SameLine();
        if (ImGui::SmallButton(tr("Kaldır##AdjMask"))) {
            Kui::LayerAdjustments::clearMask(*state);
        }
    }
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    // Kaydırıcılar ayarın parametre tanımlarından üretilir (yerleşik ve eklenti ayarları aynı yoldan).
    const Krender::AdjustmentDefinition* definition = Kui::LayerAdjustments::definition(*layerAdjustment);
    if (definition == nullptr) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
        ImGui::TextWrapped(tr("Eklenti bulunamadı: %s"), layerAdjustment->kind.c_str());
        ImGui::PopStyleColor();
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextWrapped(tr("Ayar etkisiz geçer; değerleri proje kaydında korunur. Eklenti kurulunca yeniden etkinleşir."));
        ImGui::PopStyleColor();
    } else {
        // Uzun listeler kendi içinde kayar; alttaki düğmeler hep görünür.
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::BeginChild("AdjustmentParameters", ImVec2(0.0f, -(ImGui::GetFrameHeight() + 12.0f)));
        Kui::AdjustmentEditors::parameters(*state, *layerAdjustment, *definition);
        ImGui::EndChild();
        ImGui::PopStyleVar();
    }

    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    ImGui::BeginDisabled(definition == nullptr);
    if (ImGui::Button(tr("Sıfırla##Adjustment"))) {
        Kui::LayerAdjustments::reset(*layerAdjustment);
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button(tr("Kapat##Adjustment"))) {
        Kui::LayerAdjustments::deselect(*state);
    }
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
    if (ImGui::Button(tr("Ayarı sil##Adjustment"))) {
        Kui::LayerAdjustments::removeActive(*state);
    }
    ImGui::PopStyleColor();
}

void QuickInspectorToolbox::renderCanvasTool(Kdata::WorkspaceStateData* state) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    Kdata::ToolData& tools = state->tools;
    const Kdata::CanvasTool activeTool = tools.activeCanvasTool;

    // Silgi sol panelde fırça olarak görünür; başlık da fırçanınkini kullanır.
    const Kdata::CanvasTool registryTool =
        activeTool == Kdata::CanvasTool::ERASE         ? Kdata::CanvasTool::BRUSH
        : activeTool == Kdata::CanvasTool::CLONE_STAMP ? Kdata::CanvasTool::HEAL
                                                       : activeTool;
    const UIRegistry::ToolUI_Info* info = UIRegistry::ToolRegistry::findCanvasTool(registryTool);

    if (info == nullptr) {
        ImGui::Dummy(ImVec2(0.0f, 4.0f));
        Kui::QuickActions::render(*state);
        return;
    }

    // Renkli araçlarda açıklama satırı atlanır: yer büyük renk çarkına kalır.
    const bool colorTool = activeTool == Kdata::CanvasTool::BRUSH || activeTool == Kdata::CanvasTool::ERASE ||
                           activeTool == Kdata::CanvasTool::TEXT || activeTool == Kdata::CanvasTool::SHAPES;
    toolHeading(info->icon, info->tooltip, colorTool ? std::string() : info->info);

    switch (activeTool) {
        case Kdata::CanvasTool::BRUSH:
        case Kdata::CanvasTool::ERASE: {
            const bool erasing = activeTool == Kdata::CanvasTool::ERASE;
            float& radius = erasing ? tools.eraseCtx.radius : tools.brushCtx.radius;

            StageColumns columns(2);
            if (erasing) {
                // Silgide renk yok: çark yerine büyük önizleme, seçenekler yanında.
                eraserStage(radius);
                columns.stageDone();
                scaleSlider(tr("Boyut"), "##InsRadius", &radius, 1.0f, 300.0f, columns.next(), "%.0f px", true, 15.0f);
                scalePercent(tr("Opaklık"), "##InsEraseOpacity", &tools.eraseCtx.opacity, columns.next(), 1.0f);
            } else {
                colorStage("##InsBrushColor", tools.brushCtx.color, true);
                columns.stageDone();
                scaleSlider(tr("Boyut"), "##InsRadius", &radius, 1.0f, 300.0f, columns.next(), "%.0f px", true, 15.0f);
                scalePercent(tr("Sertlik"), "##InsHardness", &tools.brushCtx.hardness, columns.next(), 0.5f);
            }

            swatchRow(erasing ? nullptr : tools.brushCtx.color);
            if (ToolboxUI::toolButton("Firca##Ins", Icon::Brush, 18.0f, !erasing, tr("Fırça"))) tools.activeCanvasTool = Kdata::CanvasTool::BRUSH;
            ImGui::SameLine();
            if (ToolboxUI::toolButton("Silgi##Ins", Icon::Erase, 18.0f, erasing, tr("Silgi"))) tools.activeCanvasTool = Kdata::CanvasTool::ERASE;
            ImGui::SameLine(0.0f, 12.0f);
            hintText(erasing ? tr("Yalnızca piksel katmanında siler.") : tr("Opaklık çarkın altındaki alfa çubuğunda."));
            break;
        }

        case Kdata::CanvasTool::TEXT: {
            Kdata::TextStyle& text = tools.textCtx.style;
            float size = static_cast<float>(text.fontSize);
            StageColumns columns(2);
            colorStage("##InsTextColor", text.color, false);
            columns.stageDone();
            if (scaleSlider(tr("Boyut"), "##InsTextSize", &size, 6.0f, 2000.0f, columns.next(), "%.0f pt", true, 24.0f)) {
                text.fontSize = static_cast<int>(std::lround(size));
            }
            float letter = text.letterSpacing * 100.0f;
            if (scaleSlider(tr("Aralık"), "##InsLetterSpacing", &letter, -20.0f, 100.0f, columns.next(), "%.0f%%", false, 0.0f)) {
                text.letterSpacing = letter / 100.0f;
            }

            swatchRow(text.color);
            static const struct { Kdata::TextAlignment value; const char* id; Icon icon; const char* tip; } aligns[] = {
                { Kdata::TextAlignment::LEFT,   tr("Sola##InsText"), Icon::Align_Left,   tr("Sola hizala") },
                { Kdata::TextAlignment::CENTER, tr("Orta##InsText"), Icon::Align_Center, tr("Ortala") },
                { Kdata::TextAlignment::RIGHT,  "Saga##InsText", Icon::Align_Right,  tr("Sağa hizala") }
            };
            for (const auto& align : aligns) {
                if (ToolboxUI::toolButton(align.id, align.icon, 18.0f, text.alignment == align.value, align.tip)) text.alignment = align.value;
                ImGui::SameLine();
            }
            ImGui::SameLine(0.0f, 12.0f);
            if (ToolboxUI::toolButton("Kalin##InsText", Icon::Bold, 18.0f, text.isBold, tr("Kalın"))) text.isBold = !text.isBold;
            ImGui::SameLine();
            if (ToolboxUI::toolButton("Italik##InsText", Icon::Italic, 18.0f, text.isItalic, tr("İtalik"))) text.isItalic = !text.isItalic;
            ImGui::SameLine();
            if (ToolboxUI::toolButton("Alti##InsText", Icon::Text_Underline, 18.0f, text.isUnderline, tr("Altı çizili"))) text.isUnderline = !text.isUnderline;
            ImGui::SameLine();
            if (ToolboxUI::toolButton("Ustu##InsText", Icon::Text_Strike, 18.0f, text.isStrikethrough, tr("Üstü çizili"))) text.isStrikethrough = !text.isStrikethrough;
            break;
        }

        case Kdata::CanvasTool::GRADIENT:
            Kui::GradientEditor::panel(*state);
            break;

        case Kdata::CanvasTool::LIQUIFY:
            Kui::LiquifyPanel::panel(*state);
            break;

        case Kdata::CanvasTool::SHAPES: {
            Kdata::ShapeToolContext& shape = tools.shapeCtx;
            const bool isSquare = shape.currentShape == Kdata::ShapeType::SQUARE;
            StageColumns columns(isSquare ? 2 : 1);
            colorStage("##InsShapeColor", shape.style.color, true);
            columns.stageDone();
            ImGui::BeginDisabled(shape.style.drawMode == Kdata::ShapeDrawMode::FILL && shape.currentShape != Kdata::ShapeType::LINE);
            scaleSlider(tr("Kalınlık"), "##InsThickness", &shape.style.thickness, 0.5f, 300.0f, columns.next(), "%.1f px", true, 4.0f);
            ImGui::EndDisabled();
            if (isSquare) scaleSlider(tr("Köşe"), "##InsCorner", &shape.style.cornerRadius, 0.0f, 500.0f, columns.next(), "%.0f px", true, 0.0f);

            swatchRow(shape.style.color);
            for (const auto& option : UIRegistry::ToolRegistry::getShapeTools()) {
                const std::string id = option.name + "Ins";
                if (ToolboxUI::toolButton(id.c_str(), option.icon, 18.0f, shape.currentShape == option.id, option.tooltip.c_str())) {
                    shape.currentShape = option.id;
                }
                ImGui::SameLine();
            }
            ImGui::SameLine(0.0f, 12.0f);
            if (ToolboxUI::toolButton("Kontur##InsShape", Icon::Shape_Stroke, 18.0f, shape.style.drawMode == Kdata::ShapeDrawMode::STROKE, tr("Kontur"))) {
                shape.style.drawMode = Kdata::ShapeDrawMode::STROKE;
            }
            ImGui::SameLine();
            if (ToolboxUI::toolButton("Dolgu##InsShape", Icon::Shape_Fill, 18.0f, shape.style.drawMode == Kdata::ShapeDrawMode::FILL, tr("Dolgu"))) {
                shape.style.drawMode = Kdata::ShapeDrawMode::FILL;
            }
            if (shape.currentShape == Kdata::ShapeType::VECTOR) {
                ImGui::SameLine(0.0f, 12.0f);
                if (ToolboxUI::toolButton("Yumusak##InsShape", Icon::Curves, 18.0f, shape.style.smooth, tr("Yumuşak eğri"))) {
                    shape.style.smooth = !shape.style.smooth;
                }
            }
            break;
        }

        case Kdata::CanvasTool::SELECT_RECTANGLE:
        case Kdata::CanvasTool::SELECT_FREE:
        case Kdata::CanvasTool::SELECT_MAGNETIC:
        case Kdata::CanvasTool::SELECT_WAND: {
            Kdata::SelectionToolContext& selection = tools.selectionCtx;
            fieldLabel(tr("Birleştirme"));
            for (const auto& mode : UIRegistry::ToolRegistry::getSelectionModes()) {
                const std::string id = mode.name + "Ins";
                if (ToolboxUI::toolButton(id.c_str(), mode.icon, 22.0f, selection.mode == mode.id, mode.tooltip.c_str())) {
                    selection.mode = mode.id;
                }
                ImGui::SameLine();
            }
            ImGui::NewLine();
            ImGui::Dummy(ImVec2(0.0f, 4.0f));
            if (activeTool == Kdata::CanvasTool::SELECT_WAND) {
                Kdata::ColorSelectContext& color = tools.colorSelectCtx;
                propertySlider(tr("Tolerans"), "##InsTolerance", &color.tolerance, 0.0f, 100.0f, "%.0f", 12.0f);
                ImGui::BeginDisabled(color.range);
                Kui::SircaWidgets::toggle(tr("Yalnız bitişik alan"), &color.contiguous);
                ImGui::EndDisabled();
                ImGui::AlignTextToFramePadding();
                fieldLabel(tr("Örnek"));
                ImGui::SameLine(90.0f);
                QuickRetouchToolbox::scopeCombo("##InsColorScope", color.scope, -FLT_MIN);
            }
            propertySlider(tr("Yumuşatma"), "##InsFeather", &selection.feather, 0.0f, 250.0f, "%.0f px", 0.0f);
            ImGui::Dummy(ImVec2(0.0f, 6.0f));

            if (ImGui::Button(tr("Tümünü seç  Ctrl+A"))) state->selection.shapes.assign(1, Kutil::makeFullShape());
            ImGui::SameLine();
            ImGui::BeginDisabled(!state->selection.hasSelection());
            if (ImGui::Button(tr("Seçimi kaldır  Ctrl+D"))) state->selection.clear();
            ImGui::EndDisabled();
            ImGui::Dummy(ImVec2(0.0f, 4.0f));
            hintText(tr("Shift: ekle  ·  Alt: çıkar  ·  Shift+Alt: kesişim"));
            if (state->selection.hasSelection()) QuickRetouchToolbox::renderFill(*state);
            break;
        }

        case Kdata::CanvasTool::CLONE_STAMP:
        case Kdata::CanvasTool::HEAL:
            QuickRetouchToolbox::renderPanel(*state);
            break;

        case Kdata::CanvasTool::CROP: {
            Kdata::CropToolContext& crop = tools.cropCtx;
            fieldLabel(tr("Oran"));
            static const struct { const char* label; float x; float y; } presets[] = {
                { tr("Serbest"), 0.0f, 0.0f }, { "1:1", 1.0f, 1.0f }, { "4:3", 4.0f, 3.0f },
                { "3:2", 3.0f, 2.0f }, { "16:9", 16.0f, 9.0f }
            };
            for (const auto& preset : presets) {
                const bool selected = preset.x == 0.0f ? !crop.keepAspectRatio
                                                       : crop.keepAspectRatio && crop.aspectRatioX == preset.x && crop.aspectRatioY == preset.y;
                ImGui::PushStyleColor(ImGuiCol_Button, selected ? palette.accent : palette.button);
                ImGui::PushStyleColor(ImGuiCol_Text, selected ? palette.onAccent : palette.text);
                if (ImGui::Button(preset.label, ImVec2(64.0f, 0.0f))) {
                    crop.keepAspectRatio = preset.x != 0.0f;
                    if (crop.keepAspectRatio) {
                        crop.aspectRatioX = preset.x;
                        crop.aspectRatioY = preset.y;
                    }
                }
                ImGui::PopStyleColor(2);
                ImGui::SameLine();
            }
            ImGui::NewLine();
            ImGui::Dummy(ImVec2(0.0f, 8.0f));
            if (ImGui::Button(tr("Uygula  Enter"), ImVec2(150.0f, 0.0f))) tools.lastFiredAction = Kdata::InstantAction::ACCEPT_ACTION;
            ImGui::SameLine();
            if (ImGui::Button(tr("Vazgeç  Esc"), ImVec2(150.0f, 0.0f))) tools.lastFiredAction = Kdata::InstantAction::CANCEL_ACTION;
            ImGui::Dummy(ImVec2(0.0f, 4.0f));
            ImGui::BeginDisabled(!state->crop.isCropped());
            if (ImGui::Button(tr("Kırpmayı kaldır"))) state->crop.reset();
            ImGui::EndDisabled();
            break;
        }

        case Kdata::CanvasTool::TRANSFORM:
            QuickTransformToolbox::renderPanel(*state);
            break;

        default:
            hintText(tr("Orta tuş: kaydır  ·  Tekerlek: yakınlaştır  ·  Çift tık: sıfırla"));
            break;
    }
}

// Fiziksel katman tuvalde çizilmez: ne işe yaradığı ve sonraki adım burada gösterilir.
void QuickInspectorToolbox::renderDepthLayer(Kdata::WorkspaceStateData* state, const Kdata::Layer& layer) {
    toolHeading(Icon::Depth_Map, layer.name, tr("Derinlik hazır. Tuvalde görünmez; etkisini görmek için ışık ya da materyal ekleyin."));
    const ImVec2 size(-FLT_MIN, 0.0f);
    if (Kui::DialogFrame::accentButton(tr("Sanal ışık ekle...##Depth"), size)) {
        state->editors.lightingCtx.editingLayerId = -1;
        state->editors.activeEditor = Kdata::ExclusiveEditor::LIGHTING;
    }
    if (Kui::DialogFrame::secondaryButton(tr("Materyal ekle...##Depth"), size)) {
        state->editors.nodeGraphCtx.galleryLayerId = -1;
        state->editors.activeEditor = Kdata::ExclusiveEditor::MATERIAL_GALLERY;
    }
    if (Kui::DialogFrame::secondaryButton(tr("Derinliği düzenle...##Depth"), size)) {
        state->editors.isoDepthCtx.editingLayerId = layer.id;
        state->editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
    }
}

void QuickInspectorToolbox::renderMaterialLayer(Kdata::WorkspaceStateData* state, Kdata::Layer& layer) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    Kdata::MaterialLayerSettings& material = layer.material;

    // Grafik (yalnızca metin değişince okunur)
    std::uint64_t hash = 1469598103934665603ULL;
    for (const char c : material.graphText) hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
    if (layer.id != materialLayerId || hash != materialTextHash) {
        materialLayerId = layer.id;
        materialTextHash = hash;
        materialGraph = Knode::NodeGraph();
        std::vector<std::string> errors;
        materialParsed = Knode::MaterialFile::read(material.graphText, materialGraph, errors);
        fileCheckTime = -10.0;
    }

    // Bağlı dosya: kopyadan farklıysa güncelleme önerilir.
    const double now = ImGui::GetTime();
    if (!material.filePath.empty() && now - fileCheckTime > 1.0) {
        fileCheckTime = now;
        std::ifstream file(Kui::FileDialogs::fromUtf8(material.filePath), std::ios::binary);
        std::ostringstream text;
        if (file) text << file.rdbuf();
        fileText = file ? text.str() : std::string();
    }
    const bool fileDiffers = !material.filePath.empty() && !fileText.empty() && fileText != material.graphText;

    const std::string source = material.filePath.empty()
        ? std::string()
        : Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(material.filePath).filename());
    toolHeading(Icon::Material, materialParsed ? tr(materialGraph.name) : layer.name, source);

    const std::string& status = state->editors.nodeGraphCtx.activeLayerStatus;
    if (!status.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, (status.find("hata") != std::string::npos || status.find("okunamadı") != std::string::npos) ? palette.danger : palette.accent);
        ImGui::TextWrapped("%s", tr(status).c_str());
        ImGui::PopStyleColor();
    }

    ImGui::BeginChild("##MaterialLayerBody", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None);

    if (ImGui::Button(tr("Materyali değiştir...##Mat"))) {
        state->editors.nodeGraphCtx.galleryLayerId = layer.id;
        state->editors.activeEditor = Kdata::ExclusiveEditor::MATERIAL_GALLERY;
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("Gelişmiş düzenle##Mat"))) {
        state->editors.nodeGraphCtx.editingMaterialLayerId = layer.id;
        state->editors.activeEditor = Kdata::ExclusiveEditor::NODE_GRAPH;
    }
    if (fileDiffers) {
        ImGui::SameLine();
        if (ImGui::Button(tr("Dosyadan güncelle##Mat"))) {
            material.graphText = fileText;
            // Dosyada artık dışarı açık olmayan değerler atılır (bir sonraki karede grafik yeniden okunur).
            Knode::NodeGraph updated;
            std::vector<std::string> errors;
            if (Knode::MaterialFile::read(fileText, updated, errors)) {
                std::vector<Kdata::MaterialValue> kept;
                for (const Kdata::MaterialValue& value : material.values) {
                    const Knode::Node* node = updated.find(value.node);
                    const int input = node != nullptr ? node->definition()->inputIndex(value.input) : -1;
                    if (input >= 0 && updated.isExposed(value.node, input)) kept.push_back(value);
                }
                material.values = std::move(kept);
            }
        }
        ImGui::SetItemTooltip(tr("Materyal dosyası değişmiş; katmandaki kopyayı dosyadakiyle değiştirir."));
    }

    // Dışarı açık değerler (grafikte girişe sağ tık › Dışarı aç)
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    Kui::DialogFrame::sectionHeader(tr("Ayarlar"));
    if (!materialParsed) {
        hintText(tr("Materyal okunamadı."));
    } else if (materialGraph.exposed().empty()) {
        hintText(tr("Bu materyalin ayarı yok. Gelişmiş düzenlemede bir değerin yanındaki düğmeyle buraya eklenebilir."));
    }
    const std::vector<Knode::ExposedInput> exposedInputs = materialParsed ? materialGraph.exposed() : std::vector<Knode::ExposedInput>{};
    for (const Knode::ExposedInput& exposedInput : exposedInputs) {
        const Knode::Node* node = materialGraph.find(exposedInput.node);
        if (node == nullptr) continue;
        const Knode::NodeDefinition* definition = node->definition();
        if (exposedInput.input < 0 || exposedInput.input >= static_cast<int>(definition->inputs.size())) continue;
        const Knode::PortDefinition& port = definition->inputs[exposedInput.input];

        Kdata::MaterialValue* stored = nullptr;
        for (Kdata::MaterialValue& value : material.values) {
            if (value.node == exposedInput.node && value.input == port.id) stored = &value;
        }
        const Knode::NodeValue graphValue = node->values[exposedInput.input];
        float xyz[3] = {stored ? stored->x : graphValue.x, stored ? stored->y : graphValue.y, stored ? stored->z : graphValue.z};

        ImGui::PushID(exposedInput.node * 64 + exposedInput.input);
        const Knode::Language nodeLanguage = Kcore::Locale::english() ? Knode::Language::ENGLISH : Knode::Language::TURKISH;
        const std::string label = !exposedInput.label.empty() ? tr(exposedInput.label)
            : std::string(definition->name(nodeLanguage)) + " · " + Knode::portName(port, nodeLanguage);
        bool changed = false;
        switch (port.type) {
            case Knode::PortType::NUMBER: {
                float minimum = port.maximum > port.minimum ? port.minimum : -10.0f;
                float maximum = port.maximum > port.minimum ? port.maximum : 10.0f;
                if (exposedInput.maximum > exposedInput.minimum) {
                    minimum = exposedInput.minimum;
                    maximum = exposedInput.maximum;
                }
                changed = exposedSlider(label.c_str(), &xyz[0], minimum, maximum, graphValue.x);
                break;
            }
            case Knode::PortType::COLOR:
                fieldLabel(label.c_str());
                ImGui::SameLine(VALUE_COLUMN);
                ImGui::SetNextItemWidth(-FLT_MIN);
                changed = ImGui::ColorEdit3("##Exposed", xyz, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_PickerHueWheel);
                break;
            default:
                fieldLabel(label.c_str());
                ImGui::SameLine(VALUE_COLUMN);
                ImGui::SetNextItemWidth(-FLT_MIN);
                changed = ImGui::DragFloat3("##Exposed", xyz, 0.01f, 0.0f, 0.0f, "%.2f");
                break;
        }
        if (changed) {
            if (stored == nullptr) {
                material.values.push_back(Kdata::MaterialValue{exposedInput.node, port.id, xyz[0], xyz[1], xyz[2]});
            } else {
                stored->x = xyz[0];
                stored->y = xyz[1];
                stored->z = xyz[2];
            }
        }
        if (stored != nullptr && ImGui::BeginPopupContextItem("##ExposedMenu")) {
            if (ImGui::MenuItem(tr("Materyaldeki değere döndür"))) {
                for (auto it = material.values.begin(); it != material.values.end(); ++it) {
                    if (&*it == stored) { material.values.erase(it); break; }
                }
            }
            ImGui::EndPopup();
        }
        ImGui::PopID();
    }

    // Desenin yerleşimi
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    Kui::DialogFrame::sectionHeader(tr("Yerleşim"));
    propertySlider(tr("Ölçek"), "##MatScale", &material.scale, 0.1f, 10.0f, "%.2f", 1.0f);
    propertySlider(tr("Döndürme"), "##MatRotation", &material.rotation, -180.0f, 180.0f, "%.0f°", 0.0f);
    propertySlider(tr("Kaydır X"), "##MatOffsetX", &material.offsetX, -2.0f, 2.0f, "%.2f", 0.0f);
    propertySlider(tr("Kaydır Y"), "##MatOffsetY", &material.offsetY, -2.0f, 2.0f, "%.2f", 0.0f);
    const bool usesTime = std::any_of(materialGraph.nodes().begin(), materialGraph.nodes().end(),
                                      [](const Knode::Node& node) { return node.type == "zaman"; });
    if (usesTime) propertySlider(tr("Zaman"), "##MatTime", &material.time, 0.0f, 60.0f, "%.1f s", 0.0f);

    // İzdüşüm: düz veya fiziksel katmanın derinliğine sarılı
    std::vector<const Kdata::Layer*> depthLayers;
    for (const Kdata::Layer& candidate : state->layers.layers) {
        if (candidate.type == Kdata::LayerType::DEPTH) depthLayers.push_back(&candidate);
    }
    fieldLabel(tr("Yüzey"));
    ImGui::SameLine(110.0f);
    int projection = static_cast<int>(material.projection);
    if (ImGui::RadioButton(tr("Düz##MatProj"), projection == 0)) projection = 0;
    ImGui::SameLine();
    ImGui::BeginDisabled(depthLayers.empty());
    if (ImGui::RadioButton(tr("Derinliği izle##MatProj"), projection == 1)) projection = 1;
    ImGui::EndDisabled();
    if (depthLayers.empty()) {
        ImGui::SameLine();
        if (ImGui::SmallButton(tr("Derinlik oluştur...##Mat"))) {
            state->editors.isoDepthCtx.editingLayerId = -1;
            state->editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
        }
        ImGui::SetItemTooltip(tr("Materyalin görüntüdeki biçime uyması için önce fiziksel derinlik katmanı gerekir."));
    }
    if (projection != static_cast<int>(material.projection)) {
        material.projection = static_cast<Kdata::MaterialProjection>(projection);
        if (material.projection == Kdata::MaterialProjection::DEPTH && material.depthLayerId < 0 && !depthLayers.empty()) {
            material.depthLayerId = depthLayers.front()->id;
        }
    }
    if (material.projection == Kdata::MaterialProjection::DEPTH) {
        const Kdata::Layer* current = nullptr;
        for (const Kdata::Layer* candidate : depthLayers) {
            if (candidate->id == material.depthLayerId) current = candidate;
        }
        fieldLabel(tr("Derinlik"));
        ImGui::SameLine(110.0f);
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::BeginCombo("##MatDepth", current != nullptr ? current->name.c_str() : tr("(yok)"))) {
            for (const Kdata::Layer* candidate : depthLayers) {
                if (ImGui::Selectable(candidate->name.c_str(), candidate == current)) material.depthLayerId = candidate->id;
            }
            ImGui::EndCombo();
        }
        propertySlider(tr("Kabartma"), "##MatRelief", &material.relief, 0.0f, 0.3f, "%.3f", 0.06f);
    }

    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    Kui::DialogFrame::sectionHeader(tr("Alan"));
    // Maske
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::Text(tr("Alan: %s"), material.maskShapes.empty() ? tr("tüm görüntü") : tr("seçim (maskeli)"));
    ImGui::PopStyleColor();
    const bool hasSelection = state->selection.hasSelection();
    ImGui::BeginDisabled(!hasSelection);
    if (ImGui::SmallButton(material.maskShapes.empty() ? tr("Seçime uygula##MatMask") : tr("Maskeyi seçimle güncelle##MatMask"))) {
        material.maskShapes = state->selection.shapes;
        material.maskFeather = state->tools.selectionCtx.feather;
    }
    ImGui::EndDisabled();
    if (!hasSelection) ImGui::SetItemTooltip(tr("Önce tuvalde bir alan seçin"));
    if (!material.maskShapes.empty()) {
        ImGui::SameLine();
        if (ImGui::SmallButton(tr("Maskeyi kaldır##MatMask"))) {
            material.maskShapes.clear();
            material.maskFeather = 0.0f;
        }
    }
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    ImGui::EndChild();
}
