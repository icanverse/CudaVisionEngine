#include "Layers/QuickCropToolbox.h"
#include "Platform/Locale.h"
#include "Layers/ToolboxIconButton.h"

#include <cmath>

using Kcore::tr;

namespace {

struct AspectPreset {
    const char* label;
    float x;
    float y;
};

// x == 0: serbest oran. Son eleman "Özel": kullanıcı değerleri girer.
constexpr AspectPreset ASPECT_PRESETS[] = {
    { "Serbest", 0.0f, 0.0f },
    { "1:1", 1.0f, 1.0f },
    { "4:3", 4.0f, 3.0f },
    { "3:2", 3.0f, 2.0f },
    { "16:9", 16.0f, 9.0f },
    { "Özel", -1.0f, -1.0f }
};
constexpr int PRESET_COUNT = static_cast<int>(sizeof(ASPECT_PRESETS) / sizeof(ASPECT_PRESETS[0]));
constexpr int CUSTOM_PRESET = PRESET_COUNT - 1;

int findPreset(const Kdata::CropToolContext& crop) {
    if (!crop.keepAspectRatio) return 0;
    for (int i = 1; i < CUSTOM_PRESET; ++i) {
        if (std::fabs(crop.aspectRatioX - ASPECT_PRESETS[i].x) < 0.001f &&
            std::fabs(crop.aspectRatioY - ASPECT_PRESETS[i].y) < 0.001f) {
            return i;
        }
    }
    return CUSTOM_PRESET;
}

} // namespace

void QuickCropToolbox::render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide) {
    if (!state) return;

    Kdata::CropToolContext& crop = state->tools.cropCtx;

    ToolboxUI::beginBar("Kirpma Bar", position, iconSide);

    ToolboxUI::barLabel(tr("Oran"), iconSide);
    ToolboxUI::barNext();

    ToolboxUI::pushInlineFieldStyle(iconSide);

    const int currentPreset = findPreset(crop);
    ImGui::SetNextItemWidth(96.0f);
    if (ImGui::BeginCombo("##CropAspect", tr(ASPECT_PRESETS[currentPreset].label))) {
        for (int i = 0; i < PRESET_COUNT; ++i) {
            if (ImGui::Selectable(tr(ASPECT_PRESETS[i].label), i == currentPreset)) {
                if (i == 0) {
                    crop.keepAspectRatio = false;
                } else if (i == CUSTOM_PRESET) {
                    crop.keepAspectRatio = true;
                    // Özel seçildiğinde mevcut oran korunur; hazır oranla çakışmasın diye kaydırılır.
                    if (findPreset(crop) != CUSTOM_PRESET) crop.aspectRatioX += 0.5f;
                } else {
                    crop.keepAspectRatio = true;
                    crop.aspectRatioX = ASPECT_PRESETS[i].x;
                    crop.aspectRatioY = ASPECT_PRESETS[i].y;
                }
            }
        }
        ImGui::EndCombo();
    }

    if (crop.keepAspectRatio) {
        ToolboxUI::barNext();
        ImGui::SetNextItemWidth(52.0f);
        ImGui::DragFloat("##CropRatioX", &crop.aspectRatioX, 0.05f, 0.1f, 100.0f, "%.1f",
                         ImGuiSliderFlags_AlwaysClamp);
        ToolboxUI::barNext(2.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(":");
        ToolboxUI::barNext(2.0f);
        ImGui::SetNextItemWidth(52.0f);
        ImGui::DragFloat("##CropRatioY", &crop.aspectRatioY, 0.05f, 0.1f, 100.0f, "%.1f",
                         ImGuiSliderFlags_AlwaysClamp);
    }

    ToolboxUI::popInlineFieldStyle();

    ToolboxUI::barSeparator(iconSide);

    if (ToolboxUI::toolButton("Onayla##Crop", Icon::Accept, iconSide, false, tr("Kırpmayı uygula (Enter)"))) {
        state->tools.lastFiredAction = Kdata::InstantAction::ACCEPT_ACTION;
    }
    ToolboxUI::barNext();
    if (ToolboxUI::toolButton("Iptal##Crop", Icon::Cancel, iconSide, false, tr("Vazgeç (Esc)"))) {
        state->tools.lastFiredAction = Kdata::InstantAction::CANCEL_ACTION;
    }

    ToolboxUI::endBar();
}
