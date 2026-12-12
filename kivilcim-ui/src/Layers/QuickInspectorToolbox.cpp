#include "Layers/QuickInspectorToolbox.h"
#include "Layers/QuickContextToolbox.h"
#include "Layers/ToolboxIconButton.h"
#include "Data/ToolRegistry.h"
#include "Theme/SircaTheme.h"
#include "imgui.h"

#include <cfloat>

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
    Kdata::AdjustmentContext& adjustment = state->tools.adjustmentCtx;
    const Kdata::AdjustmentContext defaults{};
    const Kdata::AdjustmentTool activeAdjustment = state->tools.activeAdjustment;

    if (const UIRegistry::AdjustmentUI_Info* info = UIRegistry::ToolRegistry::findAdjustmentTool(activeAdjustment)) {
        toolHeading(info->icon, info->tooltip, info->info);
    }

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
        state->tools.activeAdjustment = Kdata::AdjustmentTool::NONE;
    }
}

void QuickInspectorToolbox::renderCanvasTool(Kdata::WorkspaceStateData* state) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const Kdata::CanvasTool activeTool = state->tools.activeCanvasTool;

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

    toolHeading(info->icon, info->tooltip, info->info);

    if (activeTool == Kdata::CanvasTool::SELECT_FREE) {
        // Serbest seçimde imlecin çevresini büyüten önizleme (henüz bağlı değil).
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextUnformatted("Hassasiyet büyüteci");
        ImGui::PopStyleColor();

        const float magnifierHeight = 140.0f;
        const ImVec2 min = ImGui::GetCursorScreenPos();
        const ImVec2 max(min.x + ImGui::GetContentRegionAvail().x, min.y + magnifierHeight);
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        drawList->AddRectFilled(min, max, Kui::SircaTheme::u32(palette.canvasBg), 6.0f);
        drawList->AddRect(min, max, Kui::SircaTheme::u32(palette.border), 6.0f);

        const char* placeholder = "4x büyüteç";
        const ImVec2 textSize = ImGui::CalcTextSize(placeholder);
        drawList->AddText(
            ImVec2((min.x + max.x - textSize.x) * 0.5f, (min.y + max.y - textSize.y) * 0.5f),
            Kui::SircaTheme::u32(palette.textFaint), placeholder
        );
        ImGui::Dummy(ImVec2(0.0f, magnifierHeight));
        ImGui::Dummy(ImVec2(0.0f, 6.0f));
    }

    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    if (QuickContextToolbox::hasBar(activeTool)) {
        ImGui::TextWrapped("Aracın ayarları sol üstteki barda.");
    } else if (activeTool == Kdata::CanvasTool::MOVE) {
        ImGui::TextWrapped("Orta tuş: kaydır  ·  Tekerlek: yakınlaştır  ·  Çift tık: sıfırla");
    }
    ImGui::PopStyleColor();
}
