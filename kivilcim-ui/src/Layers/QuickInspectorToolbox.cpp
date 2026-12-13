#include "Layers/QuickInspectorToolbox.h"
#include "Layers/QuickContextToolbox.h"
#include "Layers/ToolboxIconButton.h"
#include "Data/ToolRegistry.h"
#include "Processing/LayerAdjustments.h"
#include "Theme/SircaTheme.h"
#include "imgui.h"

#include <algorithm>
#include <cfloat>
#include <string>

namespace {

constexpr float LABEL_COLUMN = 120.0f;

// Sol sütunda etiket, sağda tam genişlik kaydırıcı.
bool propertySlider(const char* label, const char* id, float* value, float minValue, float maxValue,
                    const char* format) {
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(label);
    ImGui::PopStyleColor();
    ImGui::SameLine(LABEL_COLUMN);
    ImGui::SetNextItemWidth(-FLT_MIN);
    return ImGui::SliderFloat(id, value, minValue, maxValue, format, ImGuiSliderFlags_AlwaysClamp);
}

// Başlık satırı: ikon + ad, altında açıklama.
void toolHeading(Icon icon, const std::string& title, const std::string& info) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const float iconSide = 22.0f;

    ToolboxUI::iconImage(icon, ImVec2(iconSide, iconSide), palette.accent);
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
constexpr float VERTICAL_SLIDER_HEIGHT = 176.0f;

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

// Dikey kaydırıcı: üstte etiket, altta değer; çarkın yanında durur.
bool verticalOption(const char* label, const char* id, float* value, float minValue, float maxValue, const char* format) {
    ImGui::BeginGroup();
    fieldLabel(label);
    const bool changed = ImGui::VSliderFloat(id, ImVec2(44.0f, VERTICAL_SLIDER_HEIGHT), value, minValue, maxValue, format,
                                             ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndGroup();
    return changed;
}

bool verticalPercent(const char* label, const char* id, float* value) {
    float percent = *value * 100.0f;
    const bool changed = verticalOption(label, id, &percent, 0.0f, 100.0f, "%.0f%%");
    if (changed) *value = percent / 100.0f;
    return changed;
}

// Hazır renkler: tıklanınca rengi alır (alfa korunur).
void swatchRow(float* color) {
    static const ImVec4 presets[] = {
        {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {1.0f, 0.45f, 0.0f, 1.0f},
        {0.9f, 0.15f, 0.15f, 1.0f}, {1.0f, 0.85f, 0.1f, 1.0f}, {0.2f, 0.75f, 0.3f, 1.0f}, {0.1f, 0.75f, 0.85f, 1.0f},
        {0.2f, 0.4f, 0.95f, 1.0f}, {0.6f, 0.3f, 0.9f, 1.0f}, {0.95f, 0.4f, 0.7f, 1.0f}, {0.45f, 0.3f, 0.2f, 1.0f}
    };
    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    if (color == nullptr) return;
    for (int i = 0; i < static_cast<int>(sizeof(presets) / sizeof(presets[0])); ++i) {
        ImGui::PushID(i);
        if (ImGui::ColorButton("##Preset", presets[i], ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoAlpha,
                               ImVec2(22.0f, 22.0f))) {
            color[0] = presets[i].x;
            color[1] = presets[i].y;
            color[2] = presets[i].z;
        }
        ImGui::PopID();
        ImGui::SameLine(0.0f, 5.0f);
    }
    ImGui::NewLine();
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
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
    ImGui::TextUnformatted("ÖZELLİKLER");
    ImGui::PopStyleColor();
    Kui::SircaTheme::popFont();
    ImGui::Separator();
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    if (state->tools.isAdjustmentActive()) {
        renderAdjustment(state);
    } else {
        renderCanvasTool(state);
    }

    ImGui::EndChild();
    ToolboxUI::popDockedPanelStyle();
}

void QuickInspectorToolbox::renderAdjustment(Kdata::WorkspaceStateData* state) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const Kdata::AdjustmentTool activeAdjustment = state->tools.activeAdjustment;

    if (const UIRegistry::AdjustmentUI_Info* info = UIRegistry::ToolRegistry::findAdjustmentTool(activeAdjustment)) {
        toolHeading(info->icon, info->tooltip, info->info);
    }

    // Ayar seçili katmanın alt öğesidir; kaydırıcılar onu düzenler.
    Kdata::LayerAdjustment* layerAdjustment = Kui::LayerAdjustments::findActive(state->layers);
    if (layerAdjustment == nullptr) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextWrapped(Kui::LayerAdjustments::canAdjust(state->layers)
                               ? "Ayar seçili katmana eklenir. Sağdaki panelden bir ayar seçin."
                               : "Seçili katmana ayar uygulanamaz (fiziksel veya kilitli katman).");
        ImGui::PopStyleColor();
        return;
    }

    const Kdata::Layer& owner = state->layers.layers[state->layers.activeLayerIndex];
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::Text("Katman: %s", owner.name.c_str());
    ImGui::Text("Alan: %s", layerAdjustment->hasMask() ? "seçim (maskeli)" : "tüm katman");
    ImGui::PopStyleColor();

    // Maske: aktif seçimden alınır veya kaldırılır (ayar tüm katmana döner).
    const bool hasSelection = state->selection.hasSelection();
    ImGui::BeginDisabled(!hasSelection);
    if (ImGui::SmallButton(layerAdjustment->hasMask() ? "Maskeyi seçimle güncelle##AdjMask" : "Seçime uygula##AdjMask")) {
        Kui::LayerAdjustments::setMaskFromSelection(*state);
    }
    ImGui::EndDisabled();
    if (!hasSelection) ImGui::SetItemTooltip("Önce tuvalde bir alan seçin");
    if (layerAdjustment->hasMask()) {
        ImGui::SameLine();
        if (ImGui::SmallButton("Maskeyi kaldır##AdjMask")) {
            Kui::LayerAdjustments::clearMask(*state);
        }
    }
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    Kdata::AdjustmentContext& adjustment = layerAdjustment->params;
    const Kdata::AdjustmentContext defaults{};

    switch (activeAdjustment) {
        case Kdata::AdjustmentTool::BRIGHTNESS_CONTRAST:
            propertySlider("Parlaklık", "##AdjBrightness", &adjustment.brightness, -1.0f, 1.0f, "%.2f");
            propertySlider("Kontrast", "##AdjContrast", &adjustment.contrast, 0.0f, 2.0f, "%.2f");
            break;

        case Kdata::AdjustmentTool::COLOR_BALANCE:
            propertySlider("Sıcaklık", "##AdjTemperature", &adjustment.temperature, -100.0f, 100.0f, "%.0f");
            propertySlider("Ton", "##AdjTint", &adjustment.tint, -100.0f, 100.0f, "%.0f");
            break;

        case Kdata::AdjustmentTool::HUE_SATURATION:
            propertySlider("Ton açısı", "##AdjHue", &adjustment.hue, -180.0f, 180.0f, "%.0f°");
            propertySlider("Doygunluk", "##AdjSaturation", &adjustment.saturation, 0.0f, 2.0f, "%.2f");
            propertySlider("Açıklık", "##AdjLightness", &adjustment.lightness, 0.0f, 2.0f, "%.2f");
            break;

        case Kdata::AdjustmentTool::EXPOSURE_GAMMA:
            propertySlider("Pozlama", "##AdjExposure", &adjustment.exposure, -5.0f, 5.0f, "%.2f EV");
            propertySlider("Gama", "##AdjGamma", &adjustment.gamma, 0.1f, 3.0f, "%.2f");
            break;

        case Kdata::AdjustmentTool::SHADOWS_HIGHLIGHTS:
            propertySlider("Gölgeler", "##AdjShadows", &adjustment.shadows, -1.0f, 1.0f, "%.2f");
            propertySlider("Işıklar", "##AdjHighlights", &adjustment.highlights, -1.0f, 1.0f, "%.2f");
            break;

        case Kdata::AdjustmentTool::BLUR_SHARPEN:
            propertySlider("Bulanıklık", "##AdjBlur", &adjustment.blur, 0.0f, 20.0f, "%.0f px");
            propertySlider("Netlik", "##AdjSharpen", &adjustment.sharpen, 0.0f, 2.0f, "%.2f");
            break;

        default:
            break;
    }

    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    if (ImGui::Button("Sıfırla##Adjustment")) {
        switch (activeAdjustment) {
            case Kdata::AdjustmentTool::BRIGHTNESS_CONTRAST:
                adjustment.brightness = defaults.brightness;
                adjustment.contrast = defaults.contrast;
                break;
            case Kdata::AdjustmentTool::COLOR_BALANCE:
                adjustment.temperature = defaults.temperature;
                adjustment.tint = defaults.tint;
                break;
            case Kdata::AdjustmentTool::HUE_SATURATION:
                adjustment.hue = defaults.hue;
                adjustment.saturation = defaults.saturation;
                adjustment.lightness = defaults.lightness;
                break;
            case Kdata::AdjustmentTool::EXPOSURE_GAMMA:
                adjustment.exposure = defaults.exposure;
                adjustment.gamma = defaults.gamma;
                break;
            case Kdata::AdjustmentTool::SHADOWS_HIGHLIGHTS:
                adjustment.shadows = defaults.shadows;
                adjustment.highlights = defaults.highlights;
                break;
            case Kdata::AdjustmentTool::BLUR_SHARPEN:
                adjustment.blur = defaults.blur;
                adjustment.sharpen = defaults.sharpen;
                break;
            default:
                break;
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Kapat##Adjustment")) {
        Kui::LayerAdjustments::deselect(*state);
    }
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
    if (ImGui::Button("Ayarı sil##Adjustment")) {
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
        activeTool == Kdata::CanvasTool::ERASE ? Kdata::CanvasTool::BRUSH : activeTool;
    const UIRegistry::ToolUI_Info* info = UIRegistry::ToolRegistry::findCanvasTool(registryTool);

    if (info == nullptr) {
        ImGui::Dummy(ImVec2(0.0f, 16.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextWrapped("Soldaki panelden bir araç veya sağdaki panelden bir ayar seçin.");
        ImGui::PopStyleColor();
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

            if (erasing) {
                // Silgide renk yok: çark yerine büyük önizleme, seçenekler yanında.
                eraserStage(radius);
                ImGui::SameLine(0.0f, 14.0f);
                verticalOption("Boyut", "##InsRadius", &radius, 1.0f, 300.0f, "%.0f");
                ImGui::SameLine(0.0f, 10.0f);
                verticalPercent("Opaklık", "##InsEraseOpacity", &tools.eraseCtx.opacity);
            } else {
                colorStage("##InsBrushColor", tools.brushCtx.color, true);
                ImGui::SameLine(0.0f, 14.0f);
                verticalOption("Boyut", "##InsRadius", &radius, 1.0f, 300.0f, "%.0f");
                ImGui::SameLine(0.0f, 10.0f);
                verticalPercent("Sertlik", "##InsHardness", &tools.brushCtx.hardness);
            }

            swatchRow(erasing ? nullptr : tools.brushCtx.color);
            if (ToolboxUI::toolButton("Firca##Ins", Icon::Brush, 18.0f, !erasing, "Fırça")) tools.activeCanvasTool = Kdata::CanvasTool::BRUSH;
            ImGui::SameLine();
            if (ToolboxUI::toolButton("Silgi##Ins", Icon::Erase, 18.0f, erasing, "Silgi")) tools.activeCanvasTool = Kdata::CanvasTool::ERASE;
            ImGui::SameLine(0.0f, 12.0f);
            hintText(erasing ? "Yalnızca piksel katmanında siler." : "Opaklık çarkın altındaki alfa çubuğunda.");
            break;
        }

        case Kdata::CanvasTool::TEXT: {
            Kdata::TextStyle& text = tools.textCtx.style;
            float size = static_cast<float>(text.fontSize);
            colorStage("##InsTextColor", text.color, false);
            ImGui::SameLine(0.0f, 14.0f);
            if (verticalOption("Boyut", "##InsTextSize", &size, 6.0f, 400.0f, "%.0f")) text.fontSize = static_cast<int>(size);

            swatchRow(text.color);
            static const struct { Kdata::TextAlignment value; const char* id; Icon icon; const char* tip; } aligns[] = {
                { Kdata::TextAlignment::LEFT,   "Sola##InsText", Icon::Align_Left,   "Sola hizala" },
                { Kdata::TextAlignment::CENTER, "Orta##InsText", Icon::Align_Center, "Ortala" },
                { Kdata::TextAlignment::RIGHT,  "Saga##InsText", Icon::Align_Right,  "Sağa hizala" }
            };
            for (const auto& align : aligns) {
                if (ToolboxUI::toolButton(align.id, align.icon, 18.0f, text.alignment == align.value, align.tip)) text.alignment = align.value;
                ImGui::SameLine();
            }
            ImGui::SameLine(0.0f, 12.0f);
            if (ToolboxUI::toolButton("Kalin##InsText", Icon::Bold, 18.0f, text.isBold, "Kalın")) text.isBold = !text.isBold;
            ImGui::SameLine();
            if (ToolboxUI::toolButton("Italik##InsText", Icon::Italic, 18.0f, text.isItalic, "İtalik")) text.isItalic = !text.isItalic;
            break;
        }

        case Kdata::CanvasTool::SHAPES: {
            Kdata::ShapeToolContext& shape = tools.shapeCtx;
            colorStage("##InsShapeColor", shape.color, true);
            ImGui::SameLine(0.0f, 14.0f);
            verticalOption("Kalınlık", "##InsThickness", &shape.thickness, 0.5f, 64.0f, "%.1f");

            swatchRow(shape.color);
            for (const auto& option : UIRegistry::ToolRegistry::getShapeTools()) {
                const std::string id = option.name + "Ins";
                if (ToolboxUI::toolButton(id.c_str(), option.icon, 18.0f, shape.currentShape == option.id, option.tooltip.c_str())) {
                    shape.currentShape = option.id;
                }
                ImGui::SameLine();
            }
            ImGui::SameLine(0.0f, 12.0f);
            if (ToolboxUI::toolButton("Kontur##InsShape", Icon::Shape_Stroke, 18.0f, shape.drawMode == Kdata::ShapeDrawMode::STROKE, "Kontur")) {
                shape.drawMode = Kdata::ShapeDrawMode::STROKE;
            }
            ImGui::SameLine();
            if (ToolboxUI::toolButton("Dolgu##InsShape", Icon::Shape_Fill, 18.0f, shape.drawMode == Kdata::ShapeDrawMode::FILL, "Dolgu")) {
                shape.drawMode = Kdata::ShapeDrawMode::FILL;
            }
            break;
        }

        case Kdata::CanvasTool::SELECT_RECTANGLE:
        case Kdata::CanvasTool::SELECT_FREE:
        case Kdata::CanvasTool::SELECT_MAGNETIC: {
            Kdata::SelectionToolContext& selection = tools.selectionCtx;
            fieldLabel("Birleştirme");
            for (const auto& mode : UIRegistry::ToolRegistry::getSelectionModes()) {
                const std::string id = mode.name + "Ins";
                if (ToolboxUI::toolButton(id.c_str(), mode.icon, 22.0f, selection.mode == mode.id, mode.tooltip.c_str())) {
                    selection.mode = mode.id;
                }
                ImGui::SameLine();
            }
            ImGui::NewLine();
            ImGui::Dummy(ImVec2(0.0f, 4.0f));
            propertySlider("Yumuşatma", "##InsFeather", &selection.feather, 0.0f, 250.0f, "%.0f px");
            ImGui::Dummy(ImVec2(0.0f, 6.0f));

            if (ImGui::Button("Tümünü seç  Ctrl+A")) state->selection.shapes.assign(1, Kutil::makeFullShape());
            ImGui::SameLine();
            ImGui::BeginDisabled(!state->selection.hasSelection());
            if (ImGui::Button("Seçimi kaldır  Ctrl+D")) state->selection.clear();
            ImGui::EndDisabled();
            ImGui::Dummy(ImVec2(0.0f, 4.0f));
            hintText("Shift: ekle  ·  Alt: çıkar  ·  Shift+Alt: kesişim");
            break;
        }

        case Kdata::CanvasTool::CROP: {
            Kdata::CropToolContext& crop = tools.cropCtx;
            fieldLabel("Oran");
            static const struct { const char* label; float x; float y; } presets[] = {
                { "Serbest", 0.0f, 0.0f }, { "1:1", 1.0f, 1.0f }, { "4:3", 4.0f, 3.0f },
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
            if (ImGui::Button("Uygula  Enter", ImVec2(150.0f, 0.0f))) tools.lastFiredAction = Kdata::InstantAction::ACCEPT_ACTION;
            ImGui::SameLine();
            if (ImGui::Button("Vazgeç  Esc", ImVec2(150.0f, 0.0f))) tools.lastFiredAction = Kdata::InstantAction::CANCEL_ACTION;
            ImGui::Dummy(ImVec2(0.0f, 4.0f));
            ImGui::BeginDisabled(!state->crop.isCropped());
            if (ImGui::Button("Kırpmayı kaldır")) state->crop.reset();
            ImGui::EndDisabled();
            break;
        }

        default:
            hintText("Orta tuş: kaydır  ·  Tekerlek: yakınlaştır  ·  Çift tık: sıfırla");
            break;
    }
}
