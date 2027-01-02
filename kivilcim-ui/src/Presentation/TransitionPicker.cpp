#include "Presentation/TransitionPicker.h"
#include "Platform/Locale.h"

#include "Data/WorkspaceStateData.h"
#include "Dialogs/DialogFrame.h"
#include "Plugin/PluginRegistry.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"
#include "Tools/NodeGraphEditor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float PREVIEW_HEIGHT = 200.0f;
constexpr double PREVIEW_PAUSE = 0.7;   // iki oynatma arasında yeni sayfada bekleme (sn)
constexpr int COLUMNS = 3;

unsigned int pageTexture(const Kdata::WorkspaceStateData& state, int index) {
    if (index == state.pages.activeIndex && state.project.proxyID != 0) return state.project.proxyID;
    return state.pages.pages[index].thumbnail;
}

Kdata::PageTransition defaultsOf(const Krender::TransitionDefinition& definition, const Kdata::PageTransition& previous) {
    Kdata::PageTransition transition;
    transition.id = definition.id;
    transition.duration = definition.duration;
    transition.direction = previous.direction;   // yön, geçiş değişince korunur
    return transition;
}

} // namespace

void TransitionPicker::close() {
    if (!captured && capturedPage < 0) return;
    player.release();
    captured = false;
    capturedPage = -1;
    capturedFrom = capturedTo = 0;
    playingId.clear();
    hoveredId.clear();
}

void TransitionPicker::renderPreview(Kdata::WorkspaceStateData& state, int pageIndex,
                                     const Krender::TransitionDefinition* definition, const Kdata::PageTransition& settings) {
    const Kdata::PagesData& pages = state.pages;
    const Kdata::PageData& page = pages.pages[pageIndex];
    const unsigned int from = pageIndex > 0 ? pageTexture(state, pageIndex - 1) : 0u;
    const unsigned int to = pageTexture(state, pageIndex);
    if (!captured || capturedPage != page.id || capturedFrom != from || capturedTo != to) {
        const auto capture = [&](TransitionPlayer::Slot slot, int index, unsigned int texture) {
            if (index < 0 || texture == 0) return player.captureBlack(slot);
            const Kdata::PageData& source = pages.pages[index];
            // Küçük resim kırpılmamış sayfadır; etkin sayfanın kırpması ekrandan okunur.
            return player.capture(slot, texture, static_cast<float>(source.width), static_cast<float>(source.height),
                                  index == pages.activeIndex ? &state.crop : nullptr);
        };
        const bool fromReady = capture(TransitionPlayer::Slot::FROM, pageIndex - 1, from);
        captured = capture(TransitionPlayer::Slot::TO, pageIndex, to) && fromReady;
        capturedPage = page.id;
        capturedFrom = from;
        capturedTo = to;
        previewStart = ImGui::GetTime();
    }
    const std::string id = definition != nullptr ? definition->id : std::string();
    if (id != playingId) {
        playingId = id;
        previewStart = ImGui::GetTime();
    }

    const float width = ImGui::GetContentRegionAvail().x;
    ImGui::Dummy(ImVec2(width, PREVIEW_HEIGHT));
    const ImVec2 min = ImGui::GetItemRectMin();
    const ImVec2 max = ImGui::GetItemRectMax();
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(min, max, IM_COL32(0, 0, 0, 255), 8.0f);
    if (!captured) return;

    // Geçiş yoksa yeni sayfanın kendisi (çizim için herhangi bir geçişin son karesi).
    const std::vector<const Krender::TransitionDefinition*> all = Krender::TransitionRegistry::all();
    const Krender::TransitionDefinition* shown = definition != nullptr ? definition : all.empty() ? nullptr : all.front();
    if (shown == nullptr) return;
    const double duration = std::max(static_cast<double>(settings.duration), 0.05);
    const double time = std::fmod(ImGui::GetTime() - previewStart, duration + PREVIEW_PAUSE);
    const float progress = definition != nullptr ? static_cast<float>(std::min(time / duration, 1.0)) : 1.0f;
    const unsigned int texture = player.render(*shown, settings, progress, static_cast<int>(width), static_cast<int>(PREVIEW_HEIGHT));
    if (texture != 0) {
        drawList->AddImageRounded((ImTextureID)(intptr_t)texture, min, max, ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f), IM_COL32_WHITE, 8.0f);
    }
}

void TransitionPicker::render(Kdata::WorkspaceStateData& state, int pageIndex) {
    Kdata::PagesData& pages = state.pages;
    if (!pages.valid(pageIndex)) return;
    Kdata::PageData& page = pages.pages[pageIndex];
    const Kdata::PageTransition before = page.transition;
    Kdata::PageTransition& transition = page.transition;
    const std::vector<const Krender::TransitionDefinition*> all = Krender::TransitionRegistry::all();
    const ThemePalette& palette = SircaTheme::palette();
    ImGui::PushID("gecis_secici");

    if (pageIndex > 0) ImGui::TextColored(palette.textMuted, tr("%d. sayfadan %d. sayfaya geçiş"), pageIndex, pageIndex + 1);
    else ImGui::TextColored(palette.textMuted, tr("1. sayfanın açılışı (siyahtan)"));

    // Üzerinde durulan geçiş kendi varsayılanlarıyla önizlenir; durulmuyorsa seçili olan.
    const Krender::TransitionDefinition* hoveredDefinition = hoveredId.empty() ? nullptr : Krender::TransitionRegistry::find(hoveredId);
    const Krender::TransitionDefinition* selected = transitionOf(page);
    if (hoveredDefinition != nullptr && hoveredDefinition != selected) {
        renderPreview(state, pageIndex, hoveredDefinition, defaultsOf(*hoveredDefinition, transition));
    } else {
        renderPreview(state, pageIndex, selected, transition);
    }
    hoveredId.clear();
    ImGui::Dummy(ImVec2(0.0f, 2.0f));

    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float cell = (ImGui::GetContentRegionAvail().x - spacing * (COLUMNS - 1)) / COLUMNS;
    int column = 0;
    const auto choice = [&](const char* label, const char* id, bool active) {
        if (column > 0) ImGui::SameLine();
        column = (column + 1) % COLUMNS;
        ImGui::PushID(id);
        ImGui::PushStyleColor(ImGuiCol_Button, active ? palette.surfaceSelected : palette.button);
        ImGui::PushStyleColor(ImGuiCol_Text, active ? palette.accent : palette.text);
        const bool pressed = ImGui::Button(label, ImVec2(cell, 0.0f));
        ImGui::PopStyleColor(2);
        ImGui::PopID();
        return pressed;
    };
    if (choice(tr("Yok"), "yok", transition.id.empty())) transition = Kdata::PageTransition{};
    for (const Krender::TransitionDefinition* definition : all) {
        if (choice(definition->displayName().c_str(), definition->id.c_str(), transition.id == definition->id) &&
            transition.id != definition->id) {
            transition = defaultsOf(*definition, transition);
            previewStart = ImGui::GetTime();
        }
        if (ImGui::IsItemHovered()) hoveredId = definition->id;
        if (!definition->description().empty()) ImGui::SetItemTooltip("%s", definition->description().c_str());
    }

    // Ayar alanı en çok ayarlı geçişe göre sabit yükseklikte: pencere aşağıdan demirli olduğundan, uzasaydı
    // düğmeler farenin altından kayardı.
    std::size_t rows = 1;
    for (const Krender::TransitionDefinition* definition : all) {
        rows = std::max(rows, 1 + definition->parameters.size() + (definition->directional ? 1 : 0));
    }
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    const float settingsTop = ImGui::GetCursorPosY();
    const float settingsHeight = static_cast<float>(std::min<std::size_t>(rows, 5)) * ImGui::GetFrameHeightWithSpacing();

    selected = transitionOf(page);
    if (!transition.id.empty() && selected == nullptr) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
        ImGui::TextWrapped(tr("\"%s\" geçişinin eklentisi kurulu değil. Gösterimde atlanır, seçim korunur."), transition.id.c_str());
        ImGui::PopStyleColor();
    }
    if (selected != nullptr) {
        // Çalışırken bozulan (ör. derlenemeyen) eklenti
        const std::optional<Kplugin::PluginInfo> plugin = Kplugin::PluginRegistry::find(selected->pluginId);
        if (plugin && plugin->status == Kplugin::Status::FAILED) {
            ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
            ImGui::TextWrapped(tr("Geçiş çalışmadı: %s"), tr(plugin->message).c_str());
            ImGui::PopStyleColor();
        }
        SircaWidgets::SliderOptions durationOptions;
        durationOptions.resetValue = selected->duration;
        SircaWidgets::propertySlider(tr("Süre"), "##sure", &transition.duration, 0.2f, 5.0f, tr("%.1f sn"), durationOptions);
        if (selected->directional) {
            const char* const labels[] = {tr("Sola"), tr("Sağa"), tr("Yukarı"), tr("Aşağı")};
            DialogFrame::segmented("##yon", &transition.direction, labels, 4);
        }
        for (const Krender::ParameterDefinition& parameter : selected->parameters) {
            const auto found = transition.values.find(parameter.key);
            float value = found != transition.values.end() ? found->second : parameter.neutral;
            SircaWidgets::SliderOptions options;
            options.resetValue = parameter.neutral;
            const std::string id = "##" + parameter.key;
            if (SircaWidgets::propertySlider(parameter.displayName().c_str(), id.c_str(), &value, parameter.minimum,
                                             parameter.maximum, parameter.format.c_str(), options)) {
                transition.values[parameter.key] = value;
            }
        }
    }
    if (const float used = ImGui::GetCursorPosY() - settingsTop; used < settingsHeight) {
        ImGui::Dummy(ImVec2(0.0f, std::max(settingsHeight - used - ImGui::GetStyle().ItemSpacing.y, 0.0f)));
    }
    if (!(transition == before)) pages.structureModified = true;

    // Kendi geçişi: düğüm editöründe yeni ya da (orada yapılmışsa) seçili olan.
    const auto openEditor = [&](const std::string& pluginId) {
        state.editors.activeEditor = Kdata::ExclusiveEditor::NODE_GRAPH;
        state.editors.nodeGraphCtx.request = Kdata::NodeGraphContext::Request::TRANSITION;
        state.editors.nodeGraphCtx.transitionPluginId = pluginId;
        ImGui::CloseCurrentPopup();
    };
    const bool editable = selected != nullptr && selected->pluginId.starts_with(NodeGraphEditor::USER_TRANSITION_PREFIX);
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    const float editWidth = ImGui::GetContentRegionAvail().x;
    const float half = editable ? (editWidth - ImGui::GetStyle().ItemSpacing.x) * 0.5f : editWidth;
    if (DialogFrame::secondaryButton(tr("Kendi geçişini oluştur"), ImVec2(half, 0.0f))) openEditor({});
    if (editable) {
        ImGui::SameLine();
        if (DialogFrame::secondaryButton(tr("Düğümlerde düzenle"), ImVec2(half, 0.0f))) openEditor(selected->pluginId);
    }

    if (pages.count() > 2) {
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
        if (DialogFrame::secondaryButton(tr("Tüm sayfa aralarına uygula"), ImVec2(ImGui::GetContentRegionAvail().x, 0.0f))) {
            const Kdata::PageTransition chosen = transition;
            for (int i = 1; i < pages.count(); ++i) {
                if (pages.pages[i].transition == chosen) continue;
                pages.pages[i].transition = chosen;
                pages.structureModified = true;
            }
        }
    }
    ImGui::PopID();
}

} // namespace Kui
