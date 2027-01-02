#include "Layers/AdjustmentEditors.h"
#include "Platform/Locale.h"

#include "Dialogs/DialogFrame.h"
#include "Dialogs/SubjectDialog.h"
#include "Layers/ToolboxIconButton.h"
#include "Render/ColorRanges.h"
#include "Import/PhotoInfo.h"
#include "Render/LensLibrary.h"
#include "Render/CubeLut.h"
#include "Render/ToneCurve.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using Kcore::tr;

namespace Kui {

namespace {

using Krender::CurveKind;
using Krender::ImageHistogram;
using Krender::ToneCurve;

constexpr int ALL_CHANNELS = -1;
constexpr ImU32 CHANNEL_COLORS[] = {IM_COL32(232, 72, 66, 255), IM_COL32(62, 186, 92, 255), IM_COL32(72, 128, 240, 255),
                                    IM_COL32(170, 170, 170, 255)};

ImU32 withAlpha(ImU32 color, int alpha) {
    return (color & ~IM_COL32_A_MASK) | (static_cast<ImU32>(alpha) << IM_COL32_A_SHIFT);
}

// Panelde açık olan sekme ve sürüklenen öğe. Tek Özellikler paneli var; başka ayar açılınca sıfırlanır.
struct EditorState {
    int adjustmentId = -1;
    int tab = 0;
    int point = -1;            // eğride seçili nokta
    std::string curveKey;      // seçimin ait olduğu eğri parametresi (bir ayarda birden çok eğri çizilebilir)
    std::string curveText;     // o eğrinin metni; dışarıdan değişirse seçim düşer:
                               // seçimin ait olduğu eğri (geri al / Sıfırla değiştirirse seçim düşer)
    bool dragging = false;     // nokta sürükleniyor
    bool leaving = false;      // nokta grafiğin dışına çekildi: bırakınca silinir
    int handle = -1;           // seviyelerde sürüklenen tutamak
    char search[96] = {};      // lens listesinde aranan
    bool everyMount = false;   // lens listesi: yalnızca makineye uyanlar yerine hepsi
};
EditorState editor;

// Parametre anahtarının başındaki kanal adı ("kirmizi_siyah", "mavi").
int channelOf(const std::string& key) {
    if (key.rfind("kirmizi", 0) == 0) return ImageHistogram::RED;
    if (key.rfind("yesil", 0) == 0) return ImageHistogram::GREEN;
    if (key.rfind("mavi", 0) == 0) return ImageHistogram::BLUE;
    if (key.rfind("parlaklik", 0) == 0) return ImageHistogram::LUMINANCE;
    return ALL_CHANNELS;
}

// Yalnızca verilen dikdörtgene çizer. channel ALL_CHANNELS ise üç renk toplamalı karışımla üst üste biner.
void drawHistogram(ImDrawList* drawList, const ImageHistogram& histogram, int channel, const ImVec2& min, const ImVec2& max, int alpha) {
    if (histogram.total == 0) return;
    const int columns = std::max(1, static_cast<int>(max.x - min.x));
    const float height = max.y - min.y;

    // Ölçek uçlardaki (kırpılmış) kutulara göre seçilmez; yoksa düz beyaz zemin tüm dağılımı ezer.
    std::uint32_t peak = 1;
    for (int c = 0; c < 3; ++c) {
        const auto& bins = histogram.bins[channel == ALL_CHANNELS ? c : channel];
        for (int i = 2; i < ImageHistogram::BINS - 2; ++i) peak = std::max(peak, bins[i]);
    }
    const auto level = [&](int c, int column) {
        const float from = static_cast<float>(column) / columns * ImageHistogram::BINS;
        const float to = static_cast<float>(column + 1) / columns * ImageHistogram::BINS;
        float sum = 0.0f;
        int count = 0;
        for (int i = static_cast<int>(from); i < ImageHistogram::BINS && (count == 0 || i < static_cast<int>(to)); ++i, ++count) {
            sum += static_cast<float>(histogram.bins[c][i]);
        }
        // Karekök: küçük tepeler de görünür.
        return std::min(std::sqrt(sum / static_cast<float>(count) / static_cast<float>(peak)), 1.0f) * height;
    };
    for (int x = 0; x < columns; ++x) {
        const float left = min.x + static_cast<float>(x);
        const auto bar = [&](float from, float to, ImU32 color) {
            if (to > from) drawList->AddRectFilled(ImVec2(left, max.y - to), ImVec2(left + 1.0f, max.y - from), withAlpha(color, alpha));
        };
        if (channel != ALL_CHANNELS) {
            bar(0.0f, level(channel, x), CHANNEL_COLORS[channel]);
            continue;
        }
        std::array<std::pair<float, int>, 3> levels = {{{level(0, x), 0}, {level(1, x), 1}, {level(2, x), 2}}};
        std::sort(levels.begin(), levels.end());
        const auto mixed = [](int missing) {   // eksik kanal dışındaki ikisinin karışımı
            return missing == 0 ? IM_COL32(60, 180, 190, 255) : missing == 1 ? IM_COL32(200, 90, 200, 255) : IM_COL32(214, 176, 60, 255);
        };
        bar(0.0f, levels[0].first, CHANNEL_COLORS[3]);
        bar(levels[0].first, levels[1].first, mixed(levels[0].second));
        bar(levels[1].first, levels[2].first, CHANNEL_COLORS[levels[2].second]);
    }
}

void frame(ImDrawList* drawList, const ImVec2& min, const ImVec2& max) {
    drawList->AddRectFilled(min, max, SircaTheme::u32(SircaTheme::palette().canvasBg), 6.0f);
}

ImU32 hueColor(float hue) {
    float r, g, b;
    ImGui::ColorConvertHSVtoRGB(hue - std::floor(hue), 0.75f, 0.9f, r, g, b);
    return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, 1.0f));
}

void hueStrip(ImDrawList* drawList, const ImVec2& min, const ImVec2& max) {
    constexpr int STEPS = 24;
    for (int i = 0; i < STEPS; ++i) {
        const float a = static_cast<float>(i) / STEPS;
        const float b = static_cast<float>(i + 1) / STEPS;
        drawList->AddRectFilledMultiColor(ImVec2(min.x + (max.x - min.x) * a, min.y), ImVec2(min.x + (max.x - min.x) * b, max.y),
                                          hueColor(a), hueColor(b), hueColor(b), hueColor(a));
    }
}

// Gruplar / eğriler arası sekme. Adlar sığmıyorsa açılır liste.
void tabs(const char* id, const std::vector<std::string>& names) {
    const int count = static_cast<int>(names.size());
    editor.tab = std::clamp(editor.tab, 0, std::max(0, count - 1));
    if (count < 2) return;
    const float width = ImGui::GetContentRegionAvail().x;
    bool fits = true;
    std::vector<const char*> labels;
    for (const std::string& name : names) {
        labels.push_back(name.c_str());
        if (ImGui::CalcTextSize(name.c_str()).x + 10.0f > width / static_cast<float>(count)) fits = false;
    }
    int selected = editor.tab;
    if (fits) {
        DialogFrame::segmented(id, &selected, labels.data(), count);
    } else {
        ImGui::SetNextItemWidth(-FLT_MIN);
        ImGui::Combo(id, &selected, labels.data(), count);
    }
    if (selected != editor.tab) {
        editor.tab = selected;
        editor.point = -1;
        editor.dragging = false;
    }
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
}

void setNumber(Kdata::LayerAdjustment& adjustment, const Krender::ParameterDefinition& parameter, float value) {
    adjustment.setValue(parameter.key, std::clamp(value, parameter.minimum, parameter.maximum));
}

void numberSlider(Kdata::LayerAdjustment& adjustment, const Krender::ParameterDefinition& parameter, const char* label) {
    float value = adjustment.value(parameter.key, parameter.neutral);
    SircaWidgets::SliderOptions options;
    options.resetValue = parameter.neutral;
    const std::string id = "##Adj_" + parameter.key;
    // 0-1 arası tam sayı: açma kapama düğmesi.
    if (parameter.minimum == 0.0f && parameter.maximum == 1.0f && parameter.format == "%.0f") {
        bool on = value > 0.5f;
        if (SircaWidgets::toggle((std::string(label) + id).c_str(), &on)) adjustment.setValue(parameter.key, on ? 1.0f : 0.0f);
        return;
    }
    if (SircaWidgets::propertySlider(label, id.c_str(), &value, parameter.minimum, parameter.maximum, parameter.format.c_str(), options)) {
        adjustment.setValue(parameter.key, value);
    }
}

// ------------------------------------------------------------------ eğri
// Seçili noktanın sayıları: ton eğrisinde 0-255, renk eğrisinde derece ve yüzde.
void curveFields(ToneCurve& curve, bool& changed) {
    const bool selected = editor.point >= 0 && editor.point < static_cast<int>(curve.points().size());
    const Krender::CurvePoint point = selected ? curve.points()[editor.point] : Krender::CurvePoint{};
    const bool tone = curve.kind() == CurveKind::TONE;
    const float scaleX = tone ? 255.0f : curve.kind() == CurveKind::HUE ? 360.0f : 100.0f;
    float x = point.x * scaleX;
    float y = tone ? point.y * 255.0f : (point.y - 0.5f) * 200.0f;

    ImGui::BeginDisabled(!selected);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(tone ? tr("Giriş") : curve.kind() == CurveKind::HUE ? tr("Renk") : tr("Yer"));
    ImGui::SameLine();
    ImGui::SetNextItemWidth(62.0f);
    const char* formatX = curve.kind() == CurveKind::HUE ? "%.0f°" : "%.0f";
    if (ImGui::DragFloat("##CurveX", &x, 0.5f, 0.0f, scaleX, selected ? formatX : "–", ImGuiSliderFlags_AlwaysClamp)) {
        curve.move(editor.point, x / scaleX, point.y);
        changed = true;
    }
    ImGui::SameLine();
    ImGui::TextUnformatted(tone ? tr("Çıkış") : tr("Etki"));
    ImGui::SameLine();
    ImGui::SetNextItemWidth(62.0f);
    if (ImGui::DragFloat("##CurveY", &y, 0.5f, tone ? 0.0f : -100.0f, tone ? 255.0f : 100.0f, selected ? (tone ? "%.0f" : "%+.0f") : "–",
                         ImGuiSliderFlags_AlwaysClamp)) {
        curve.move(editor.point, point.x, tone ? y / 255.0f : y / 200.0f + 0.5f);
        changed = true;
    }
    ImGui::SameLine();
    if (ImGui::Button(tr("Noktayı sil##Curve"))) {
        curve.remove(editor.point);
        editor.point = -1;
        changed = true;
    }
    ImGui::EndDisabled();
}

void curveEditor(const Kdata::WorkspaceStateData& state, Kdata::LayerAdjustment& adjustment,
                 const Krender::ParameterDefinition& parameter, float height) {
    const ThemePalette& palette = SircaTheme::palette();
    ToneCurve curve(parameter.curve);
    if (const std::string* text = adjustment.text(parameter.key)) {
        std::string ignored;
        ToneCurve::parse(*text, parameter.curve, curve, ignored);
    }
    // Seçim başka eğrideyse bu eğri seçimsiz çizilir; tıklanmazsa ötekinin seçimi geri konur.
    const EditorState previous = editor;
    const bool owner = editor.curveKey == parameter.key;
    if (!owner || (editor.point >= 0 && curve.text() != editor.curveText)) {
        editor.point = -1;
        editor.dragging = false;
    }
    bool changed = false;

    const ImVec2 min = ImGui::GetCursorScreenPos();
    const ImVec2 size(ImGui::GetContentRegionAvail().x, height);
    const ImVec2 max(min.x + size.x, min.y + size.y);
    // Uçtaki noktalar da tutulabilsin diye grafik çerçeveden biraz içeridedir.
    constexpr float MARGIN = 7.0f;
    const ImVec2 inner(min.x + MARGIN, min.y + MARGIN);
    const ImVec2 innerSize(size.x - MARGIN * 2.0f, size.y - MARGIN * 2.0f);
    const auto toScreen = [&](float x, float y) { return ImVec2(inner.x + x * innerSize.x, inner.y + (1.0f - y) * innerSize.y); };
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const float mouseX = std::clamp((mouse.x - inner.x) / innerSize.x, 0.0f, 1.0f);
    const float mouseY = std::clamp(1.0f - (mouse.y - inner.y) / innerSize.y, 0.0f, 1.0f);

    ImGui::InvisibleButton("##Curve", size, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    const bool hovered = ImGui::IsItemHovered();
    int nearest = -1;
    if (hovered || editor.dragging) {
        float best = 11.0f;
        for (int i = 0; i < static_cast<int>(curve.points().size()); ++i) {
            const ImVec2 p = toScreen(curve.points()[i].x, curve.points()[i].y);
            const float distance = std::hypot(p.x - mouse.x, p.y - mouse.y);
            if (distance < best) {
                best = distance;
                nearest = i;
            }
        }
    }
    if (hovered && nearest >= 0 && (ImGui::IsMouseClicked(ImGuiMouseButton_Right) || ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))) {
        curve.remove(nearest);
        editor.point = -1;
        editor.dragging = false;
        changed = true;
    } else if (ImGui::IsItemActivated() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        if (nearest < 0) {
            // Eğrinin üstüne tıklandıysa nokta eğride kalır; değilse tıklanan yere gelir.
            const float onCurve = curve.evaluate(mouseX);
            const bool near = std::fabs(onCurve - mouseY) * innerSize.y < 10.0f;
            nearest = curve.add(mouseX, near ? onCurve : mouseY);
            changed = nearest >= 0;
        }
        editor.point = nearest;
        editor.dragging = nearest >= 0;
        editor.leaving = false;
    } else if (editor.dragging && ImGui::IsItemActive()) {
        const float delta = std::fabs(ImGui::GetIO().MouseDelta.x) + std::fabs(ImGui::GetIO().MouseDelta.y);
        if (delta > 0.0f) {
            curve.move(editor.point, mouseX, mouseY);
            changed = true;
        }
        constexpr float OUTSIDE = 36.0f;
        editor.leaving = mouse.x < min.x - OUTSIDE || mouse.x > max.x + OUTSIDE || mouse.y < min.y - OUTSIDE || mouse.y > max.y + OUTSIDE;
    } else if (editor.dragging) {
        if (editor.leaving) {
            curve.remove(editor.point);
            editor.point = -1;
            changed = true;
        }
        editor.dragging = false;
    }

    // ---- çizim
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->PushClipRect(min, max, true);
    frame(drawList, min, max);
    const int channel = channelOf(parameter.key);
    if (parameter.curve == CurveKind::TONE) {
        if (state.colorTools.input != nullptr) {
            drawHistogram(drawList, state.colorTools.input->histogram, channel, inner, ImVec2(inner.x + innerSize.x, inner.y + innerSize.y), 90);
        }
    } else if (parameter.curve == CurveKind::HUE) {
        hueStrip(drawList, ImVec2(inner.x, max.y - 9.0f), ImVec2(inner.x + innerSize.x, max.y - 3.0f));
    } else {
        const bool saturation = parameter.key.rfind("doygunluk", 0) == 0;
        const ImU32 from = saturation ? IM_COL32(140, 140, 140, 255) : IM_COL32(20, 20, 20, 255);
        const ImU32 to = saturation ? SircaTheme::u32(palette.accent) : IM_COL32(245, 245, 245, 255);
        drawList->AddRectFilledMultiColor(ImVec2(inner.x, max.y - 9.0f), ImVec2(inner.x + innerSize.x, max.y - 3.0f), from, to, to, from);
    }
    const ImU32 grid = SircaTheme::u32(palette.border);
    for (int i = 1; i < 4; ++i) {
        const float t = static_cast<float>(i) / 4.0f;
        drawList->AddLine(toScreen(t, 0.0f), toScreen(t, 1.0f), grid);
        drawList->AddLine(toScreen(0.0f, t), toScreen(1.0f, t), grid);
    }
    const ImU32 faint = SircaTheme::u32(palette.textFaint);
    if (parameter.curve == CurveKind::TONE) drawList->AddLine(toScreen(0.0f, 0.0f), toScreen(1.0f, 1.0f), withAlpha(faint, 110));
    else drawList->AddLine(toScreen(0.0f, 0.5f), toScreen(1.0f, 0.5f), withAlpha(faint, 160));

    const ImU32 line = channel >= 0 && channel < 3 && parameter.curve == CurveKind::TONE ? CHANNEL_COLORS[channel] : SircaTheme::u32(palette.text);
    std::vector<ImVec2> path;
    const int steps = std::max(2, static_cast<int>(innerSize.x / 2.0f));
    path.reserve(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i <= steps; ++i) {
        const float x = static_cast<float>(i) / static_cast<float>(steps);
        path.push_back(toScreen(x, curve.evaluate(x)));
    }
    drawList->AddPolyline(path.data(), static_cast<int>(path.size()), line, 0, 2.0f);
    for (int i = 0; i < static_cast<int>(curve.points().size()); ++i) {
        const Krender::CurvePoint& point = curve.points()[i];
        const ImVec2 center = toScreen(point.x, point.y);
        const bool selected = i == editor.point;
        const ImU32 fill = parameter.curve == CurveKind::HUE ? hueColor(point.x) : SircaTheme::u32(selected ? palette.accent : palette.surface);
        drawList->AddCircleFilled(center, selected ? 5.5f : 4.5f, editor.leaving && selected ? withAlpha(fill, 60) : fill);
        drawList->AddCircle(center, selected ? 5.5f : 4.5f, selected ? SircaTheme::u32(palette.accent) : line, 0, selected ? 2.0f : 1.5f);
    }
    drawList->PopClipRect();
    drawList->AddRect(min, max, SircaTheme::u32(palette.border), 6.0f);
    if (hovered && !editor.dragging && nearest < 0) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    curveFields(curve, changed);
    if (changed) adjustment.setText(parameter.key, curve.text());
    if (editor.point >= 0) {
        editor.curveKey = parameter.key;
        editor.curveText = curve.text();
    } else if (!owner) {
        editor = previous;
    }
}

// ------------------------------------------------------------------ seviyeler
// Grubun 5 parametresi: siyah, orta ton (gama), beyaz, çıkış siyahı, çıkış beyazı.
void levelsEditor(const Kdata::WorkspaceStateData& state, Kdata::LayerAdjustment& adjustment,
                  const Krender::AdjustmentDefinition& definition) {
    const ThemePalette& palette = SircaTheme::palette();
    std::vector<std::string> names;
    for (const Krender::ParameterGroup& group : definition.groups) names.push_back(group.displayName());
    tabs("##LevelGroups", names);

    std::array<const Krender::ParameterDefinition*, 5> p{};
    int found = 0;
    for (const Krender::ParameterDefinition& parameter : definition.parameters) {
        if (parameter.group == editor.tab && found < 5) p[found++] = &parameter;
    }
    if (found < 5) return;
    std::array<float, 5> v{};
    for (int i = 0; i < 5; ++i) v[i] = adjustment.value(p[i]->key, p[i]->neutral);

    constexpr float HISTOGRAM = 72.0f;
    constexpr float HANDLES = 15.0f;
    constexpr float BAR = 10.0f;
    constexpr float MARGIN = 7.0f;
    const ImVec2 min = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const float left = min.x + MARGIN;
    const float span = width - MARGIN * 2.0f;
    const auto screenX = [&](float value) { return left + value / 255.0f * span; };
    const float mouseValue = std::clamp((ImGui::GetIO().MousePos.x - left) / span, 0.0f, 1.0f) * 255.0f;
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    // Giriş: histogram ve altında üç tutamak. Orta tonun yeri, çıkışı yarı olan giriştir.
    const auto midPosition = [&] { return v[0] + (v[2] - v[0]) * std::pow(0.5f, v[1]); };
    ImGui::InvisibleButton("##LevelsInput", ImVec2(width, HISTOGRAM + HANDLES));
    if (ImGui::IsItemActivated()) {
        const float positions[3] = {v[0], midPosition(), v[2]};
        editor.handle = 0;
        for (int i = 1; i < 3; ++i) {
            if (std::fabs(positions[i] - mouseValue) < std::fabs(positions[editor.handle] - mouseValue)) editor.handle = i;
        }
        // Üst üste binen tutamaklarda sürükleme yönüne açık olanı seç.
        if (positions[0] == positions[2]) editor.handle = mouseValue <= positions[0] ? 0 : 2;
    }
    if (ImGui::IsItemActive() && editor.handle >= 0) {
        if (editor.handle == 0) setNumber(adjustment, *p[0], std::min(std::round(mouseValue), v[2] - 1.0f));
        else if (editor.handle == 2) setNumber(adjustment, *p[2], std::max(std::round(mouseValue), v[0] + 1.0f));
        else {
            const float t = std::clamp((mouseValue - v[0]) / std::max(v[2] - v[0], 1.0f), 0.001f, 0.999f);
            setNumber(adjustment, *p[1], std::log(t) / std::log(0.5f));
        }
        for (int i = 0; i < 3; ++i) v[i] = adjustment.value(p[i]->key, p[i]->neutral);
    }
    const ImVec2 histogramMax(min.x + width, min.y + HISTOGRAM);
    frame(drawList, min, histogramMax);
    const int channel = channelOf(p[0]->key);
    if (state.colorTools.input != nullptr) {
        drawHistogram(drawList, state.colorTools.input->histogram, channel, ImVec2(left, min.y + 4.0f), ImVec2(left + span, histogramMax.y), 200);
    }
    // Kırpılan uçlar karartılır.
    const ImU32 cut = withAlpha(SircaTheme::u32(palette.canvasBg), 170);
    drawList->AddRectFilled(ImVec2(left, min.y), ImVec2(screenX(v[0]), histogramMax.y), cut);
    drawList->AddRectFilled(ImVec2(screenX(v[2]), min.y), ImVec2(left + span, histogramMax.y), cut);
    drawList->AddRect(min, histogramMax, SircaTheme::u32(palette.border), 6.0f);
    const auto handle = [&](float value, float top, ImU32 color) {
        const float x = screenX(value);
        drawList->AddTriangleFilled(ImVec2(x, top), ImVec2(x - 6.0f, top + 11.0f), ImVec2(x + 6.0f, top + 11.0f), color);
        drawList->AddTriangle(ImVec2(x, top), ImVec2(x - 6.0f, top + 11.0f), ImVec2(x + 6.0f, top + 11.0f), SircaTheme::u32(palette.textMuted));
    };
    handle(v[0], histogramMax.y + 2.0f, IM_COL32(20, 20, 20, 255));
    handle(midPosition(), histogramMax.y + 2.0f, IM_COL32(128, 128, 128, 255));
    handle(v[2], histogramMax.y + 2.0f, IM_COL32(245, 245, 245, 255));

    // Çıkış: gradyan ve iki tutamak.
    const ImVec2 bar = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##LevelsOutput", ImVec2(width, BAR + HANDLES));
    if (ImGui::IsItemActivated()) editor.handle = std::fabs(v[3] - mouseValue) <= std::fabs(v[4] - mouseValue) ? 3 : 4;
    if (ImGui::IsItemActive() && editor.handle >= 3) {
        setNumber(adjustment, *p[editor.handle], std::round(mouseValue));
        v[editor.handle] = adjustment.value(p[editor.handle]->key, p[editor.handle]->neutral);
    }
    const ImU32 bright = channel >= 0 && channel < 3 ? CHANNEL_COLORS[channel] : IM_COL32_WHITE;
    drawList->AddRectFilledMultiColor(ImVec2(left, bar.y), ImVec2(left + span, bar.y + BAR), IM_COL32_BLACK, bright, bright, IM_COL32_BLACK);
    handle(v[3], bar.y + BAR + 1.0f, IM_COL32(20, 20, 20, 255));
    handle(v[4], bar.y + BAR + 1.0f, IM_COL32(245, 245, 245, 255));

    // Sayılar
    const auto field = [&](int index, const char* id, float fieldWidth, float speed) {
        float value = v[index];
        ImGui::SetNextItemWidth(fieldWidth);
        if (ImGui::DragFloat(id, &value, speed, p[index]->minimum, p[index]->maximum, p[index]->format.c_str(), ImGuiSliderFlags_AlwaysClamp)) {
            if (index == 0) value = std::min(value, v[2] - 1.0f);
            if (index == 2) value = std::max(value, v[0] + 1.0f);
            setNumber(adjustment, *p[index], index == 1 ? value : std::round(value));
        }
        ImGui::SetItemTooltip("%s", p[index]->displayName().c_str());
    };
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    const float fieldWidth = std::floor((width - ImGui::GetStyle().ItemSpacing.x * 4.0f) / 5.0f);
    field(0, "##Black", fieldWidth, 0.5f);
    ImGui::SameLine();
    field(1, "##Mid", fieldWidth, 0.01f);
    ImGui::SameLine();
    field(2, "##White", fieldWidth, 0.5f);
    ImGui::SameLine();
    field(3, "##OutBlack", fieldWidth, 0.5f);
    ImGui::SameLine();
    field(4, "##OutWhite", fieldWidth, 0.5f);

    // Otomatik: siyah ve beyaz histogramdan. Tek grup (RGB) renk dengesini korur; kanal kanal sapmayı giderir.
    const auto automatic = [&](bool perChannel) {
        const auto ranges = Krender::AutoLevels::find(state.colorTools.input->histogram, perChannel);
        for (const Krender::ParameterDefinition& parameter : definition.parameters) {
            const int target = channelOf(parameter.key);
            const bool used = perChannel ? target >= 0 && target < 3 : target == ALL_CHANNELS;
            const int slot = static_cast<int>(&parameter - definition.parameters.data()) % 5;
            if (slot != 0 && slot != 2) continue;
            const Krender::AutoLevels::Range range = used ? ranges[perChannel ? target : 0] : Krender::AutoLevels::Range{};
            setNumber(adjustment, parameter, std::round((slot == 0 ? range.black : range.white) * 255.0f));
        }
    };
    ImGui::BeginDisabled(state.colorTools.input == nullptr);
    if (ImGui::Button(tr("Otomatik##Levels"))) automatic(false);
    ImGui::SetItemTooltip(tr("En koyu ve en açık tonu siyah ve beyaza çeker; renkler değişmez."));
    ImGui::SameLine();
    if (ImGui::Button(tr("Otomatik (renk düzelt)##Levels"))) automatic(true);
    ImGui::SetItemTooltip(tr("Her kanalı ayrı gerer; görüntüdeki renk sapmasını da giderir."));
    ImGui::EndDisabled();
}

// ------------------------------------------------------------------ renk aralıkları
void rangesEditor(Kdata::WorkspaceStateData& state, Kdata::LayerAdjustment& adjustment, const Krender::AdjustmentDefinition& definition) {
    std::vector<std::string> names;
    for (const Krender::ParameterGroup& group : definition.groups) names.push_back(group.displayName());
    tabs("##RangeGroups", names);
    state.colorTools.rangeGroup = editor.tab;

    SircaWidgets::toggle(tr("Görüntüden sürükle"), &state.colorTools.rangeDrag);
    ImGui::SetItemTooltip(tr("Tuvalde bir renge basıp sağa ya da sola sürükleyin; o rengin ayarı değişir."));
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    int index = 0;
    for (const Krender::ParameterDefinition& parameter : definition.parameters) {
        if (parameter.group != editor.tab) continue;
        const ImVec2 cursor = ImGui::GetCursorScreenPos();
        numberSlider(adjustment, parameter, ("      " + parameter.displayName()).c_str());
        const float hue = Krender::ColorRanges::ALL[index % Krender::ColorRanges::COUNT].hue;
        drawList->AddCircleFilled(ImVec2(cursor.x + 7.0f, cursor.y + ImGui::GetFrameHeight() * 0.5f), 5.5f, hueColor(hue / 360.0f));
        ++index;
    }
}

// ------------------------------------------------------------------ LUT ve renk
void lutRow(Kdata::WorkspaceStateData& state, Kdata::LayerAdjustment& adjustment, const Krender::ParameterDefinition& parameter) {
    const ThemePalette& palette = SircaTheme::palette();
    const std::string* stored = adjustment.text(parameter.key);
    const std::string reference = stored != nullptr ? *stored : std::string();
    const auto openGallery = [&] {
        state.colorTools.galleryOpen = true;
        state.colorTools.galleryAdjustmentId = adjustment.id;
        state.colorTools.galleryKey = parameter.key;
    };
    if (reference.empty()) {
        if (DialogFrame::accentButton((tr("Galeriden seç...##") + parameter.key).c_str(), ImVec2(-FLT_MIN, 34.0f))) openGallery();
        return;
    }

    ImGui::PushID(parameter.key.c_str());
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::TextUnformatted(parameter.displayName().c_str());
    ImGui::PopStyleColor();
    ImGui::SameLine(SircaWidgets::LABEL_COLUMN);
    // Oklar listedeki komşu LUT'a geçer.
    const auto step = [&](int direction) {
        const std::vector<Krender::LutItem> items = Krender::LutLibrary::list();
        if (items.empty()) return;
        const auto current = std::find_if(items.begin(), items.end(), [&](const Krender::LutItem& item) { return item.reference == reference; });
        const int count = static_cast<int>(items.size());
        const int index = current == items.end() ? (direction > 0 ? 0 : count - 1)
                                                 : (static_cast<int>(current - items.begin()) + direction + count) % count;
        adjustment.setText(parameter.key, items[index].reference);
    };
    const float arrow = ImGui::GetFrameHeight();
    if (ImGui::ArrowButton("##Previous", ImGuiDir_Left)) step(-1);
    ImGui::SameLine(0.0f, 4.0f);
    const float nameWidth = ImGui::GetContentRegionAvail().x - arrow - 4.0f;
    if (DialogFrame::secondaryButton((Krender::LutLibrary::displayName(reference) + "###Lut").c_str(), ImVec2(nameWidth, 0.0f))) openGallery();
    ImGui::SetItemTooltip(tr("Galeriyi aç"));
    ImGui::SameLine(0.0f, 4.0f);
    if (ImGui::ArrowButton("##Next", ImGuiDir_Right)) step(1);
    ImGui::PopID();

    std::string error;
    if (Krender::LutLibrary::load(reference, error) == nullptr) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
        ImGui::TextWrapped(tr("%s. Ayar bu LUT bulunana kadar etkisiz."), tr(error).c_str());
        ImGui::PopStyleColor();
    }
}

void colorRow(Kdata::WorkspaceStateData& state, Kdata::LayerAdjustment& adjustment, const Krender::ParameterDefinition& parameter) {
    const std::string* stored = adjustment.text(parameter.key);
    const std::string& text = stored != nullptr && !stored->empty() ? *stored : parameter.neutralText;
    unsigned value = 0;
    std::sscanf(text.c_str() + (!text.empty() && text.front() == '#' ? 1 : 0), "%6x", &value);
    float color[3] = {static_cast<float>((value >> 16) & 0xFF) / 255.0f, static_cast<float>((value >> 8) & 0xFF) / 255.0f,
                      static_cast<float>(value & 0xFF) / 255.0f};
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(parameter.displayName().c_str());
    ImGui::PopStyleColor();
    ImGui::SameLine(SircaWidgets::LABEL_COLUMN);
    const float pickSide = ImGui::GetFrameHeight();
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - pickSide - 6.0f);
    if (ImGui::ColorEdit3(("##Adj_" + parameter.key).c_str(), color, ImGuiColorEditFlags_DisplayHex | ImGuiColorEditFlags_NoOptions)) {
        const auto byte = [](float channel) { return static_cast<int>(std::lround(std::clamp(channel, 0.0f, 1.0f) * 255.0f)); };
        char buffer[8];
        std::snprintf(buffer, sizeof(buffer), "#%02x%02x%02x", byte(color[0]), byte(color[1]), byte(color[2]));
        adjustment.setText(parameter.key, buffer);
    }
    ImGui::SameLine(0.0f, 6.0f);
    Kdata::ColorToolData& tools = state.colorTools;
    const bool picking = tools.pickKey == parameter.key && tools.pickAdjustmentId == adjustment.id;
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3.0f, 3.0f));
    if (ToolboxUI::toolButton(("Damlalik##" + parameter.key).c_str(), Icon::Color, pickSide - 6.0f, picking,
                              tr("Görüntüden seç: düğmeye, sonra görüntüdeki renge tıkla"))) {
        tools.pickKey = picking ? "" : parameter.key;
        tools.pickAdjustmentId = adjustment.id;
    }
    ImGui::PopStyleVar();
}

// Derinlikli ayarın odağı: kaydırıcı ve "görüntüde odak noktasına tıkla" düğmesi.
void focusRow(Kdata::WorkspaceStateData& state, Kdata::LayerAdjustment& adjustment, const Krender::ParameterDefinition& parameter) {
    numberSlider(adjustment, parameter, parameter.displayName().c_str());
    Kdata::ColorToolData& tools = state.colorTools;
    const bool picking = tools.pickKey == parameter.key && tools.pickAdjustmentId == adjustment.id;
    const char* label = picking ? tr("Görüntüde odak noktasına tıkla") : tr("Odağı görüntüden seç");
    if (ImGui::Button((std::string(label) + "###FocusPick").c_str(), ImVec2(-1.0f, 0.0f))) {
        tools.pickKey = picking ? "" : parameter.key;
        tools.pickAdjustmentId = adjustment.id;
    }
    ImGui::SetItemTooltip("%s", tr("Net kalacak yere tıkla; Esc vazgeçer."));
}

// ------------------------------------------------------------------ lens profili
constexpr const char* LENS_KEY = "mercek";      // seçili lens (LensLibrary::Lens::id); parametre değil, yalnızca saklanır
constexpr std::size_t MAX_LENS_ROWS = 200;

// Projenin fotoğrafının çekim bilgisi (dosya değişince yeniden okunur).
const Krender::LensLibrary::Shot& photoShot(const std::string& path) {
    static std::string current;
    static Krender::LensLibrary::Shot shot;
    if (path != current) {
        current = path;
        const Kio::PhotoInfo info = path.empty() ? Kio::PhotoInfo{} : Kio::PhotoInfoReader::read(path);
        shot = {info.cameraMaker, info.cameraModel, info.lensModel, info.focalLength, info.focalLength35, info.aperture, info.distance};
    }
    return shot;
}

// Seçili lensin katsayılarını odak, diyafram ve kırpma çarpanına göre yazar.
void updateLens(Kdata::LayerAdjustment& adjustment, const Krender::LensLibrary::Lens* lens, float distance) {
    if (lens == nullptr) return;
    for (const auto& [key, value] : Krender::LensLibrary::coefficients(*lens, adjustment.value("carpan", 0.0f), adjustment.value("odak", 0.0f),
                                                                       adjustment.value("diyafram", 0.0f), distance)) {
        adjustment.setValue(key, value);
    }
}

void chooseLens(Kdata::LayerAdjustment& adjustment, const Krender::LensLibrary::Lens& lens, const Krender::LensLibrary::Match& match,
                const Krender::LensLibrary::Shot& shot) {
    adjustment.setText(LENS_KEY, lens.id);
    const bool sensorKnown = match.camera != nullptr || shot.focal35 > 0.0f;
    adjustment.setValue("carpan", sensorKnown ? match.cropFactor : lens.cropFactor);
    const float focal = shot.focal > 0.0f ? shot.focal : adjustment.value("odak", 0.0f);
    adjustment.setValue("odak", lens.maxFocal > 0.0f ? std::clamp(focal, lens.minFocal, lens.maxFocal) : focal);
    adjustment.setValue("diyafram", shot.aperture > 0.0f ? shot.aperture : std::max(adjustment.value("diyafram", 0.0f), lens.minAperture));
    updateLens(adjustment, &lens, shot.distance);
}

void lensEditor(Kdata::WorkspaceStateData& state, Kdata::LayerAdjustment& adjustment, const Krender::AdjustmentDefinition& definition) {
    using Krender::LensLibrary;
    const ThemePalette& palette = SircaTheme::palette();
    const LensLibrary::Shot& shot = photoShot(state.project.imagePath);
    static const LensLibrary::Shot* matchedShot = nullptr;
    static std::string matchedPath;
    static LensLibrary::Match match;
    if (matchedShot == nullptr || matchedPath != state.project.imagePath) {
        matchedShot = &shot;
        matchedPath = state.project.imagePath;
        match = LensLibrary::match(shot);
    }
    const auto muted = [&](const std::string& text) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextWrapped("%s", text.c_str());
        ImGui::PopStyleColor();
    };

    // Ayar yeni eklendi: fotoğraftan bulunan lens kendiliğinden seçilir.
    if (adjustment.text(LENS_KEY) == nullptr) {
        if (match.lens != nullptr) chooseLens(adjustment, *match.lens, match, shot);
        else adjustment.setText(LENS_KEY, "-");
    }
    static std::string lensId;
    static const LensLibrary::Lens* lens = nullptr;
    if (const std::string* id = adjustment.text(LENS_KEY); id != nullptr && *id != lensId) {
        lensId = *id;
        lens = LensLibrary::find(lensId);
    }

    if (shot.cameraModel.empty()) muted(tr("Bu görselde çekim bilgisi yok; lensi listeden seçin."));
    else if (match.lens == nullptr) {
        muted(shot.cameraModel + (shot.lensModel.empty() ? tr(": lens bilgisi yok, listeden seçin.") : " · " + shot.lensModel + tr(" veritabanında bulunamadı.")));
    } else {
        muted(tr("Fotoğraftan: ") + shot.cameraModel);
    }

    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, 0.0f), ImVec2(FLT_MAX, 340.0f));
    if (ImGui::BeginCombo("##Lens", lens != nullptr ? lens->displayName().c_str() : tr("Lens seçin..."), ImGuiComboFlags_HeightLarge)) {
        if (ImGui::IsWindowAppearing()) {
            editor.search[0] = '\0';
            ImGui::SetKeyboardFocusHere();
        }
        ImGui::SetNextItemWidth(-FLT_MIN);
        ImGui::InputTextWithHint("##LensSearch", tr("Ara: marka, model, 24-70..."), editor.search, sizeof(editor.search));
        if (match.camera != nullptr) SircaWidgets::toggle(tr("Tüm lensler"), &editor.everyMount);
        const std::vector<const LensLibrary::Lens*> rows =
            LensLibrary::search(editor.search, editor.everyMount ? nullptr : match.camera, MAX_LENS_ROWS);
        ImGui::BeginChild("##LensRows", ImVec2(0.0f, 230.0f));
        for (const LensLibrary::Lens* row : rows) {
            ImGui::PushID(row);
            if (ImGui::Selectable(row->displayName().c_str(), row == lens)) {
                chooseLens(adjustment, *row, match, row == match.lens ? shot : LensLibrary::Shot{{}, {}, {}, shot.focal, shot.focal35, shot.aperture, shot.distance});
                ImGui::CloseCurrentPopup();
            }
            ImGui::SetItemTooltip(tr("Ölçüldüğü algılayıcı: %.2fx\nBozulma: %s · Renk sapması: %s · Köşe kararması: %s"), row->cropFactor,
                                  row->distortion.empty() ? "yok" : "var", row->fringing.empty() ? "yok" : "var",
                                  row->vignetting.empty() ? "yok" : "var");
            ImGui::PopID();
        }
        if (rows.empty()) muted(tr("Eşleşen lens yok."));
        else if (rows.size() == MAX_LENS_ROWS) muted(tr("İlk 200 lens; daraltmak için arayın."));
        ImGui::EndChild();
        ImGui::EndCombo();
    }
    if (match.lens != nullptr && match.lens != lens && DialogFrame::secondaryButton(tr("Fotoğraftan bul"), ImVec2(-FLT_MIN, 0.0f))) {
        chooseLens(adjustment, *match.lens, match, shot);
    }
    if (lens == nullptr) return;

    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    const auto parameter = [&](const char* key) -> const Krender::ParameterDefinition* {
        const int index = definition.parameterIndex(key);
        return index < 0 ? nullptr : &definition.parameters[index];
    };
    const auto row = [&](const char* key, bool available) {
        const Krender::ParameterDefinition* found = parameter(key);
        if (found == nullptr) return;
        ImGui::BeginDisabled(!available);
        numberSlider(adjustment, *found, found->displayName().c_str());
        ImGui::EndDisabled();
    };
    row("siddet_bozulma", !lens->distortion.empty());
    row("siddet_sapma", !lens->fringing.empty());
    row("siddet_kararma", !lens->vignetting.empty());
    row("kirp", !lens->distortion.empty());

    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    bool changed = false;
    if (lens->maxFocal > lens->minFocal) {
        float focal = adjustment.value("odak", lens->minFocal);
        if (SircaWidgets::propertySlider(tr("Odak"), "##LensFocal", &focal, lens->minFocal, lens->maxFocal, "%.0f mm", SircaWidgets::SliderOptions{})) {
            adjustment.setValue("odak", focal);
            changed = true;
        }
    }
    if (!lens->vignetting.empty()) {
        float aperture = adjustment.value("diyafram", lens->minAperture);
        if (SircaWidgets::propertySlider(tr("Diyafram"), "##LensAperture", &aperture, std::max(lens->minAperture, 0.9f), 32.0f, "f/%.1f",
                                         SircaWidgets::SliderOptions{true})) {
            adjustment.setValue("diyafram", aperture);
            changed = true;
        }
    }
    if (changed) updateLens(adjustment, lens, shot.distance);
    muted(tr("Makine JPEG'i kendisi düzelttiyse profili kapatın. Ölçümler: Lensfun, CC BY-SA 3.0."));
}

} // namespace

void AdjustmentEditors::compositeHistogram(const ImageHistogram* histogram, const ImVec2& size) {
    const ThemePalette& palette = SircaTheme::palette();
    const ImVec2 min = ImGui::GetCursorScreenPos();
    const float width = size.x > 0.0f ? size.x : ImGui::GetContentRegionAvail().x;
    const ImVec2 max(min.x + width, min.y + size.y);
    ImGui::InvisibleButton("##CompositeHistogram", ImVec2(width, size.y));
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    frame(drawList, min, max);
    if (histogram != nullptr) drawHistogram(drawList, *histogram, ALL_CHANNELS, ImVec2(min.x + 1.0f, min.y + 4.0f), ImVec2(max.x - 1.0f, max.y), 210);
    drawList->AddRect(min, max, SircaTheme::u32(palette.border), 6.0f);
    if (histogram == nullptr || histogram->total == 0 || !ImGui::IsItemHovered()) return;

    const float x = ImGui::GetIO().MousePos.x;
    const int bin = std::clamp(static_cast<int>((x - min.x) / width * ImageHistogram::BINS), 0, ImageHistogram::BINS - 1);
    drawList->AddLine(ImVec2(x, min.y), ImVec2(x, max.y), SircaTheme::u32(palette.textMuted));
    const auto percent = [&](int channel) { return 100.0 * histogram->bins[channel][bin] / static_cast<double>(histogram->total); };
    ImGui::SetTooltip(tr("Ton %d\nKırmızı %%%.2f\nYeşil %%%.2f\nMavi %%%.2f\nParlaklık %%%.2f\nOrtalama parlaklık %.0f"), bin,
                      percent(ImageHistogram::RED), percent(ImageHistogram::GREEN), percent(ImageHistogram::BLUE),
                      percent(ImageHistogram::LUMINANCE), histogram->mean(ImageHistogram::LUMINANCE) * 255.0f);
}

void AdjustmentEditors::parameters(Kdata::WorkspaceStateData& state, Kdata::LayerAdjustment& adjustment,
                                   const Krender::AdjustmentDefinition& definition) {
    if (editor.adjustmentId != adjustment.id) {
        editor = EditorState{};
        editor.adjustmentId = adjustment.id;
    }
    if (definition.view == Krender::AdjustmentView::LEVELS) {
        levelsEditor(state, adjustment, definition);
        return;
    }
    if (definition.view == Krender::AdjustmentView::RANGES) {
        rangesEditor(state, adjustment, definition);
        return;
    }
    if (definition.view == Krender::AdjustmentView::LENS) {
        lensEditor(state, adjustment, definition);
        return;
    }

    // Yalnızca eğrilerden oluşan ayar: her eğri bir sekme. Karışık ayarda eğriler sırayla dizilir.
    const std::vector<Krender::ParameterDefinition>& parameters = definition.parameters;
    const bool onlyCurves = parameters.size() > 1 && definition.groups.empty() &&
                            std::all_of(parameters.begin(), parameters.end(), [](const Krender::ParameterDefinition& parameter) {
                                return parameter.type == Krender::ParameterType::CURVE;
                            });
    if (onlyCurves) {
        std::vector<std::string> names;
        for (const Krender::ParameterDefinition& parameter : parameters) names.push_back(parameter.displayName());
        tabs("##Curves", names);
        const float fields = ImGui::GetFrameHeightWithSpacing() + 10.0f;
        curveEditor(state, adjustment, parameters[editor.tab], std::max(150.0f, ImGui::GetContentRegionAvail().y - fields));
        return;
    }
    if (!definition.groups.empty()) {
        std::vector<std::string> names;
        for (const Krender::ParameterGroup& group : definition.groups) names.push_back(group.displayName());
        tabs("##Groups", names);
    }
    for (const Krender::ParameterDefinition& parameter : parameters) {
        if (parameter.group >= 0 && parameter.group != editor.tab) continue;
        switch (parameter.type) {
            case Krender::ParameterType::NUMBER:
                if (definition.usesDepth() && parameter.key == "odak") focusRow(state, adjustment, parameter);
                else numberSlider(adjustment, parameter, parameter.displayName().c_str());
                break;
            case Krender::ParameterType::COLOR:  colorRow(state, adjustment, parameter); break;
            case Krender::ParameterType::LUT:    lutRow(state, adjustment, parameter); break;
            case Krender::ParameterType::CURVE:
                ImGui::PushID(parameter.key.c_str());
                ImGui::TextUnformatted(parameter.displayName().c_str());
                curveEditor(state, adjustment, parameter, 150.0f);
                ImGui::PopID();
                break;
        }
    }
    if (definition.usesDepth()) SubjectDialog::depthOffer(state);
}

} // namespace Kui
