#include "Theme/SircaWidgets.h"
#include "Platform/Locale.h"
#include "Theme/SircaTheme.h"
#include "imgui_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

using Kcore::tr;

namespace Kui {
namespace SircaWidgets {

namespace {

constexpr float TRACK_THICKNESS = 4.0f;
constexpr float KNOB_RADIUS = 7.0f;
constexpr float VALUE_GAP = 8.0f;

struct Mapping {
    float minValue;
    float maxValue;
    bool logarithmic;

    float toRatio(float v) const {
        v = std::clamp(v, minValue, maxValue);
        if (maxValue <= minValue) return 0.0f;
        if (logarithmic) return std::log(v / minValue) / std::log(maxValue / minValue);
        return (v - minValue) / (maxValue - minValue);
    }

    float fromRatio(float t) const {
        t = std::clamp(t, 0.0f, 1.0f);
        if (logarithmic) return minValue * std::pow(maxValue / minValue, t);
        return minValue + (maxValue - minValue) * t;
    }
};

ImU32 color(const ImVec4& value) { return ImGui::GetColorU32(value); }   // devre dışıyken soluklaşır

ImU32 withAlpha(const ImVec4& value, float alpha) {
    return ImGui::GetColorU32(SircaTheme::withAlpha(value, alpha));
}

// Değer kutusunun sabit genişliği: aralığın iki ucunun en genişi (değer değişince kaymasın).
float valueBoxWidth(const char* format, float minValue, float maxValue) {
    char text[48];
    std::snprintf(text, sizeof(text), format, minValue);
    float width = ImGui::CalcTextSize(text).x;
    std::snprintf(text, sizeof(text), format, maxValue);
    width = std::max(width, ImGui::CalcTextSize(text).x);
    return std::max(48.0f, width + 18.0f);
}

void drawKnob(ImDrawList* drawList, const ImVec2& center, bool lit, bool active) {
    const ThemePalette& palette = SircaTheme::palette();
    const float radius = lit ? KNOB_RADIUS + 1.0f : KNOB_RADIUS;
    if (lit) drawList->AddCircleFilled(center, radius + 4.0f, withAlpha(palette.accent, active ? 0.35f : 0.22f), 24);
    drawList->AddCircleFilled(center, radius, color(palette.accent), 24);
    drawList->AddCircleFilled(center, radius - 2.5f, color(palette.text), 24);
}

} // namespace

bool slider(const char* id, float* value, float minValue, float maxValue, const char* format,
            const SliderOptions& options) {
    const ThemePalette& palette = SircaTheme::palette();
    const Mapping mapping{minValue, maxValue, options.logarithmic && minValue > 0.0f};

    const float width = std::max(80.0f, ImGui::CalcItemWidth());
    const float height = ImGui::GetFrameHeight();
    const float boxWidth = valueBoxWidth(format, minValue, maxValue);
    const float trackWidth = width - boxWidth - VALUE_GAP;

    ImGui::PushID(id);
    ImGui::BeginGroup();
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    bool changed = false;

    // ---------------------------------------------------------------- ray
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##Track", ImVec2(trackWidth, height));
    const bool trackHovered = ImGui::IsItemHovered();
    const bool trackActive = ImGui::IsItemActive();
    const float railLeft = origin.x + KNOB_RADIUS + 1.0f;
    const float railRight = origin.x + trackWidth - KNOB_RADIUS - 1.0f;
    const float railLength = std::max(1.0f, railRight - railLeft);
    const float centerY = origin.y + height * 0.5f;

    if (trackActive) {
        const float newValue = mapping.fromRatio((ImGui::GetIO().MousePos.x - railLeft) / railLength);
        if (newValue != *value) {
            *value = newValue;
            changed = true;
        }
    }
    if (trackHovered && options.resetValue != NO_RESET && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
        *value = options.resetValue;
        changed = true;
    }
    if (trackHovered && options.wheel && ImGui::GetIO().MouseWheel != 0.0f) {
        *value = mapping.fromRatio(mapping.toRatio(*value) + ImGui::GetIO().MouseWheel * 0.02f);
        changed = true;
    }

    // ---------------------------------------------------------------- değer kutusu
    ImGui::SameLine(0.0f, VALUE_GAP);
    const ImVec2 boxMin = ImGui::GetCursorScreenPos();
    const ImVec2 boxMax(boxMin.x + boxWidth, boxMin.y + height);
    ImGuiStorage* storage = ImGui::GetStateStorage();
    const ImGuiID editKey = ImGui::GetID("##Editing");
    const ImGuiID focusKey = ImGui::GetID("##EditFocus");
    bool boxHovered = false;
    bool boxActive = false;

    if (storage->GetBool(editKey, false)) {
        // Klavyeyle giriş
        if (!storage->GetBool(focusKey, false)) {
            ImGui::SetKeyboardFocusHere();
            storage->SetBool(focusKey, true);
        }
        ImGui::SetNextItemWidth(boxWidth);
        float typed = *value;
        if (ImGui::InputFloat("##Input", &typed, 0.0f, 0.0f, "%g")) {
            *value = std::clamp(typed, minValue, maxValue);
            changed = true;
        }
        if (ImGui::IsItemDeactivated() || (!ImGui::IsItemActive() && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
                                           !ImGui::IsItemHovered())) {
            storage->SetBool(editKey, false);
            storage->SetBool(focusKey, false);
        }
    } else {
        ImGui::InvisibleButton("##Value", ImVec2(boxWidth, height));
        boxHovered = ImGui::IsItemHovered();
        boxActive = ImGui::IsItemActive();
        if (boxHovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            storage->SetBool(editKey, true);
        } else if (boxActive && ImGui::GetIO().MouseDelta.x != 0.0f) {
            // İnce ayar: kutu boyunca sürükleme aralığın ~1/4'ü
            const float step = ImGui::GetIO().MouseDelta.x / (trackWidth * 4.0f);
            *value = mapping.fromRatio(mapping.toRatio(*value) + step);
            changed = true;
        }
        if (boxHovered || boxActive) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        if (boxHovered && !boxActive) ImGui::SetItemTooltip(tr("Sürükle: ince ayar  ·  Çift tık: değer yaz"));

        char text[48];
        std::snprintf(text, sizeof(text), format, *value);
        const ImVec2 textSize = ImGui::CalcTextSize(text);
        drawList->AddRectFilled(boxMin, boxMax, color(boxActive ? palette.frameBgActive
                                                      : boxHovered ? palette.frameBgHovered : palette.frameBg), 6.0f);
        drawList->AddText(ImVec2(boxMin.x + (boxWidth - textSize.x) * 0.5f, boxMin.y + (height - textSize.y) * 0.5f),
                          color(palette.text), text);
    }
    ImGui::EndGroup();
    ImGui::PopID();

    // ---------------------------------------------------------------- çizim
    const float ratio = mapping.toRatio(*value);
    const float knobX = railLeft + railLength * ratio;
    const float zeroRatio = (minValue < 0.0f && maxValue > 0.0f && !mapping.logarithmic) ? mapping.toRatio(0.0f) : 0.0f;
    const float zeroX = railLeft + railLength * zeroRatio;
    const float half = TRACK_THICKNESS * 0.5f;
    const bool lit = trackHovered || trackActive;

    drawList->AddRectFilled(ImVec2(railLeft - half, centerY - half), ImVec2(railRight + half, centerY + half),
                            color(lit ? palette.frameBgHovered : palette.frameBg), half);
    drawList->AddRectFilled(ImVec2(std::min(zeroX, knobX) - half, centerY - half),
                            ImVec2(std::max(zeroX, knobX) + half, centerY + half), color(palette.accent), half);
    if (zeroRatio > 0.0f) {
        drawList->AddLine(ImVec2(zeroX, centerY - 5.0f), ImVec2(zeroX, centerY + 5.0f), color(palette.textFaint), 1.0f);
    }
    drawKnob(drawList, ImVec2(knobX, centerY), lit, trackActive);
    if (lit) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return changed;
}

bool sliderInt(const char* id, int* value, int minValue, int maxValue, const char* format, const SliderOptions& options) {
    // Biçim tamsayıdır ("%d"); kayan sürüme çevrilir.
    char floatFormat[48];
    std::snprintf(floatFormat, sizeof(floatFormat), "%s", format);
    for (char* c = floatFormat; *c != '\0'; ++c) {
        if (c[0] == '%' && c[1] == 'd') {
            // "%d" → "%.0f": bir karakter daha gerekir
            const std::size_t tail = std::char_traits<char>::length(c + 2);
            if (static_cast<std::size_t>(c - floatFormat) + 4 + tail >= sizeof(floatFormat)) break;
            std::memmove(c + 4, c + 2, tail + 1);
            c[1] = '.';
            c[2] = '0';
            c[3] = 'f';
            break;
        }
    }
    float temporary = static_cast<float>(*value);
    SliderOptions intOptions = options;
    const bool changed = slider(id, &temporary, static_cast<float>(minValue), static_cast<float>(maxValue), floatFormat, intOptions);
    const int rounded = static_cast<int>(std::lround(temporary));
    if (changed && rounded != *value) {
        *value = rounded;
        return true;
    }
    return false;
}

bool percentSlider(const char* id, float* value, const SliderOptions& options) {
    float percent = *value * 100.0f;
    SliderOptions percentOptions = options;
    if (percentOptions.resetValue != NO_RESET) percentOptions.resetValue *= 100.0f;
    const bool changed = slider(id, &percent, 0.0f, 100.0f, "%.0f%%", percentOptions);
    if (changed) *value = percent / 100.0f;
    return changed;
}

bool propertySlider(const char* label, const char* id, float* value, float minValue, float maxValue,
                    const char* format, const SliderOptions& options) {
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(label);
    ImGui::PopStyleColor();
    ImGui::SameLine(LABEL_COLUMN);
    ImGui::SetNextItemWidth(-FLT_MIN);
    return slider(id, value, minValue, maxValue, format, options);
}

bool verticalSlider(const char* label, const char* id, float* value, float minValue, float maxValue, float height,
                    const char* format, const SliderOptions& options) {
    const ThemePalette& palette = SircaTheme::palette();
    const Mapping mapping{minValue, maxValue, options.logarithmic && minValue > 0.0f};
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    const float width = VERTICAL_SLIDER_WIDTH;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float pillHeight = ImGui::GetTextLineHeight() + 8.0f;
    const float labelHeight = ImGui::GetTextLineHeight();
    const float trackTop = origin.y + pillHeight + 14.0f;
    const float trackBottom = origin.y + height - labelHeight - 14.0f;
    const float trackLength = std::max(1.0f, trackBottom - trackTop);
    const float trackX = origin.x + width * 0.5f + 7.0f;

    ImGui::PushID(id);
    ImGui::InvisibleButton("##VerticalSlider", ImVec2(width, height));
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    bool changed = false;

    if (active) {
        const float newValue = mapping.fromRatio((trackBottom - ImGui::GetIO().MousePos.y) / trackLength);
        if (newValue != *value) {
            *value = newValue;
            changed = true;
        }
    } else if (hovered && options.wheel && ImGui::GetIO().MouseWheel != 0.0f) {
        *value = mapping.fromRatio(mapping.toRatio(*value) + ImGui::GetIO().MouseWheel * 0.02f);
        changed = true;
    }
    if (hovered && options.resetValue != NO_RESET && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
        *value = options.resetValue;
        changed = true;
    }
    if (hovered || active) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
    if (hovered && !active && options.resetValue != NO_RESET) ImGui::SetItemTooltip(tr("Çift tık: varsayılana döndür"));
    ImGui::PopID();

    const float ratio = mapping.toRatio(*value);
    const bool lit = hovered || active;

    // Değer etiketi
    char text[48];
    std::snprintf(text, sizeof(text), format, *value);
    const ImVec2 textSize = ImGui::CalcTextSize(text);
    const float pillWidth = std::max(width - 6.0f, textSize.x + 14.0f);
    const ImVec2 pillMin(origin.x + (width - pillWidth) * 0.5f, origin.y);
    const ImVec2 pillMax(pillMin.x + pillWidth, origin.y + pillHeight);
    drawList->AddRectFilled(pillMin, pillMax,
                            active ? color(palette.accent) : color(lit ? palette.frameBgHovered : palette.frameBg),
                            pillHeight * 0.5f);
    drawList->AddText(ImVec2(pillMin.x + (pillWidth - textSize.x) * 0.5f, pillMin.y + 4.0f),
                      color(active ? palette.onAccent : palette.text), text);

    // Ölçek: 10 aralık, uçlarda ve ortada uzun çizgi; dolgu altındakiler vurgulu.
    for (int i = 0; i <= 10; ++i) {
        const float tickRatio = static_cast<float>(i) / 10.0f;
        const float y = std::round(trackBottom - trackLength * tickRatio) + 0.5f;
        const bool major = i % 5 == 0;
        const float right = trackX - 9.0f;
        const float left = right - (major ? 9.0f : 5.0f);
        drawList->AddLine(ImVec2(left, y), ImVec2(right, y),
                          color(tickRatio <= ratio + 1e-4f ? palette.textMuted : palette.textFaint), major ? 1.5f : 1.0f);
    }

    // Ray, dolgu, tutamak
    const float knobY = trackBottom - trackLength * ratio;
    const float half = 3.0f;
    drawList->AddRectFilled(ImVec2(trackX - half, trackTop), ImVec2(trackX + half, trackBottom), color(palette.frameBg), half);
    drawList->AddRectFilled(ImVec2(trackX - half, knobY), ImVec2(trackX + half, trackBottom), color(palette.accent), half);
    drawKnob(drawList, ImVec2(trackX, knobY), lit, active);

    // Ad
    const ImVec2 labelSize = ImGui::CalcTextSize(label);
    drawList->AddText(ImVec2(origin.x + (width - labelSize.x) * 0.5f, origin.y + height - labelHeight),
                      color(lit ? palette.text : palette.textMuted), label);
    return changed;
}

bool toggle(const char* label, bool* value) {
    const ThemePalette& palette = SircaTheme::palette();
    const float height = ImGui::GetFrameHeight();
    const float switchHeight = std::round(height * 0.62f);
    const float switchWidth = std::round(switchHeight * 1.8f);
    const ImVec2 labelSize = ImGui::CalcTextSize(label, nullptr, true);
    const float spacing = ImGui::GetStyle().ItemInnerSpacing.x + 2.0f;

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const bool pressed = ImGui::InvisibleButton(label, ImVec2(switchWidth + (labelSize.x > 0.0f ? spacing + labelSize.x : 0.0f), height));
    if (pressed) *value = !*value;
    const bool hovered = ImGui::IsItemHovered();

    // Yumuşak kayma (durum ImGui deposunda)
    ImGuiStorage* storage = ImGui::GetStateStorage();
    const ImGuiID animationKey = ImGui::GetItemID();
    float position = storage->GetFloat(animationKey, *value ? 1.0f : 0.0f);
    const float target = *value ? 1.0f : 0.0f;
    position += (target - position) * std::min(1.0f, ImGui::GetIO().DeltaTime * 16.0f);
    if (std::fabs(position - target) < 0.01f) position = target;
    storage->SetFloat(animationKey, position);

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec2 switchMin(origin.x, origin.y + (height - switchHeight) * 0.5f);
    const ImVec2 switchMax(switchMin.x + switchWidth, switchMin.y + switchHeight);
    const ImVec4 offColor = hovered ? palette.frameBgHovered : palette.frameBg;
    const ImVec4 onColor = hovered ? palette.accentHover : palette.accent;
    const ImVec4 fill(offColor.x + (onColor.x - offColor.x) * position, offColor.y + (onColor.y - offColor.y) * position,
                      offColor.z + (onColor.z - offColor.z) * position, offColor.w + (onColor.w - offColor.w) * position);
    drawList->AddRectFilled(switchMin, switchMax, color(fill), switchHeight * 0.5f);
    const float knobRadius = switchHeight * 0.5f - 2.5f;
    const float knobX = switchMin.x + switchHeight * 0.5f + (switchWidth - switchHeight) * position;
    drawList->AddCircleFilled(ImVec2(knobX, switchMin.y + switchHeight * 0.5f), knobRadius, color(palette.text), 20);

    if (labelSize.x > 0.0f) {
        drawList->AddText(ImVec2(switchMax.x + spacing, origin.y + (height - labelSize.y) * 0.5f),
                          color(palette.text), label, ImGui::FindRenderedTextEnd(label));
    }
    return pressed;
}

} // namespace SircaWidgets
} // namespace Kui
