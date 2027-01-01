#include "Tools/ColorRangeTool.h"
#include "Platform/Locale.h"

#include "Processing/LayerAdjustments.h"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using Kcore::tr;

namespace Kui {

namespace {

// Açık grubun aralık parametreleri (8 tane; değilse boş).
std::vector<const Krender::ParameterDefinition*> rangeParameters(const Krender::AdjustmentDefinition& definition, int group) {
    std::vector<const Krender::ParameterDefinition*> result;
    for (const Krender::ParameterDefinition& parameter : definition.parameters) {
        if (parameter.group == group) result.push_back(&parameter);
    }
    if (result.size() != static_cast<std::size_t>(Krender::ColorRanges::COUNT)) result.clear();
    return result;
}

// Ayarın girişinde (uygulanmadan önceki görüntü) imlecin altındaki renk. 3×3 ortalama: gürültü yanlış renk seçmesin.
bool sampleInput(const Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, float (&color)[3]) {
    const Kdata::AdjustmentInput* input = state.colorTools.input;
    if (input == nullptr || input->image.width <= 0) return false;
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const Kutil::RoiPoint point = transform.screenToNormalized({mouse.x, mouse.y});
    if (point.x < 0.0f || point.x >= 1.0f || point.y < 0.0f || point.y >= 1.0f) return false;
    const Krender::SmallCopy& image = input->image;   // satır 0 alt kenar
    const int x = static_cast<int>(point.x * static_cast<float>(image.width));
    const int y = static_cast<int>((1.0f - point.y) * static_cast<float>(image.height));
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int sx = std::clamp(x + dx, 0, image.width - 1);
            const int sy = std::clamp(y + dy, 0, image.height - 1);
            for (int c = 0; c < 3; ++c) sum[c] += image.rgb[(static_cast<std::size_t>(sy) * image.width + sx) * 3 + c];
        }
    }
    for (int c = 0; c < 3; ++c) color[c] = sum[c] / 9.0f;
    return true;
}

// İmlecin altındaki derinlik (derinlikli ayar açıkken).
bool sampleDepth(const Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, float& depth) {
    const Kdata::AdjustmentInput* input = state.colorTools.input;
    if (input == nullptr || input->depth.empty()) return false;
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const Kutil::RoiPoint point = transform.screenToNormalized({mouse.x, mouse.y});
    if (point.x < 0.0f || point.x >= 1.0f || point.y < 0.0f || point.y >= 1.0f) return false;
    const int x = static_cast<int>(point.x * static_cast<float>(input->depthWidth));
    const int y = static_cast<int>((1.0f - point.y) * static_cast<float>(input->depthHeight));
    float sum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const int sx = std::clamp(x + dx, 0, input->depthWidth - 1), sy = std::clamp(y + dy, 0, input->depthHeight - 1);
            sum += input->depth[static_cast<std::size_t>(sy) * input->depthWidth + sx];
        }
    }
    depth = sum / 25.0f;
    return true;
}

} // namespace

bool ColorRangeTool::pickParameter(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, bool hovered, bool activated) {
    std::string& key = state.colorTools.pickKey;
    if (key.empty()) return false;
    Kdata::LayerAdjustment* adjustment = LayerAdjustments::findActive(state.layers);
    if (adjustment == nullptr || adjustment->id != state.colorTools.pickAdjustmentId || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        key.clear();
        return false;
    }
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    const Krender::AdjustmentDefinition* definition = LayerAdjustments::definition(*adjustment);
    const int index = definition != nullptr ? definition->parameterIndex(key) : -1;
    if (index >= 0 && !definition->parameters[index].isText()) {
        float depth = 0.0f;
        if (activated && sampleDepth(state, transform, depth)) {
            adjustment->setValue(key, std::clamp(depth, definition->parameters[index].minimum, definition->parameters[index].maximum));
            key.clear();
        }
        return true;
    }
    float picked[3];
    if (activated && sampleInput(state, transform, picked)) {
        const auto byte = [](float channel) { return static_cast<int>(std::lround(std::clamp(channel, 0.0f, 1.0f) * 255.0f)); };
        char code[8];
        std::snprintf(code, sizeof(code), "#%02x%02x%02x", byte(picked[0]), byte(picked[1]), byte(picked[2]));
        adjustment->setText(key, code);
        key.clear();
    }
    return true;
}

bool ColorRangeTool::enabled(const Kdata::WorkspaceStateData& state) {
    if (!state.colorTools.rangeDrag || !state.layers.hasActiveLayer() || state.tools.activeCanvasTool != Kdata::CanvasTool::NONE) return false;
    for (const Kdata::LayerAdjustment& adjustment : state.layers.layers[state.layers.activeLayerIndex].adjustments) {
        if (adjustment.id != state.layers.activeAdjustmentId) continue;
        const Krender::AdjustmentDefinition* definition = LayerAdjustments::definition(adjustment);
        return definition != nullptr && definition->view == Krender::AdjustmentView::RANGES;
    }
    return false;
}

void ColorRangeTool::update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, bool hovered, bool activated,
                            bool active) {
    if (!enabled(state)) {
        dragging = false;
        return;
    }
    if (hovered || dragging) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    Kdata::LayerAdjustment* adjustment = LayerAdjustments::findActive(state.layers);
    const std::vector<const Krender::ParameterDefinition*> parameters =
        rangeParameters(*LayerAdjustments::definition(*adjustment), state.colorTools.rangeGroup);
    if (parameters.empty()) return;
    const ImVec2 mouse = ImGui::GetIO().MousePos;

    if (activated && state.colorTools.input != nullptr) {
        if (!sampleInput(state, transform, color)) return;
        dragging = true;
        start = mouse;
        const float hue = Krender::ColorRanges::hueOf(color[0], color[1], color[2]);
        if (hue < 0.0f) weights.fill(0.0f);
        else weights = Krender::ColorRanges::weights(hue);
        for (std::size_t i = 0; i < parameters.size(); ++i) startValues[i] = adjustment->value(parameters[i]->key, parameters[i]->neutral);
    }
    if (!active) dragging = false;
    if (!dragging) return;

    label.clear();
    const float strongest = *std::max_element(weights.begin(), weights.end());
    if (strongest <= 0.0f) {
        label = tr("Bu nokta renksiz");
        return;
    }
    const float travel = mouse.x - start.x;
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (weights[i] < 0.05f) continue;
        // 300 pikselde aralığın yarısı.
        const Krender::ParameterDefinition& parameter = *parameters[i];
        const float reach = (parameter.maximum - parameter.minimum) * 0.5f;
        const float value = std::clamp(startValues[i] + travel / 300.0f * reach * weights[i] / strongest, parameter.minimum, parameter.maximum);
        if (value != adjustment->value(parameter.key, parameter.neutral)) adjustment->setValue(parameter.key, value);
        char number[32];
        std::snprintf(number, sizeof(number), parameter.format.c_str(), value);
        label += (label.empty() ? "" : "   ") + parameter.displayName() + " " + number;
    }
}

void ColorRangeTool::draw(ImDrawList* drawList) const {
    if (!dragging) return;
    const ThemePalette& palette = SircaTheme::palette();
    const ImU32 fill = ImGui::ColorConvertFloat4ToU32(ImVec4(color[0], color[1], color[2], 1.0f));
    drawList->AddCircleFilled(start, 9.0f, fill);
    drawList->AddCircle(start, 9.0f, IM_COL32_WHITE, 0, 2.0f);
    drawList->AddCircle(start, 10.5f, IM_COL32(0, 0, 0, 140), 0, 1.0f);
    const ImVec2 size = ImGui::CalcTextSize(label.c_str());
    const ImVec2 min(start.x + 18.0f, start.y - size.y * 0.5f - 6.0f);
    const ImVec2 max(min.x + size.x + 18.0f, min.y + size.y + 12.0f);
    drawList->AddRectFilled(min, max, SircaTheme::u32(palette.popupBg), 7.0f);
    drawList->AddRect(min, max, SircaTheme::u32(palette.border), 7.0f);
    drawList->AddText(ImVec2(min.x + 9.0f, min.y + 6.0f), SircaTheme::u32(palette.text), label.c_str());
}

} // namespace Kui
