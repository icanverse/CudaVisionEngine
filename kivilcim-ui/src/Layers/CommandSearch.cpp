#include "Layers/CommandSearch.h"

#include "Assistant/FeatureCatalog.h"
#include "Data/ToolRegistry.h"
#include "Layers/ToolboxIconButton.h"
#include "Platform/Locale.h"
#include "Processing/LayerAdjustments.h"
#include "Theme/SircaTheme.h"
#include "WorkspaceMenus.h"

#include <algorithm>
#include <functional>
#include <sstream>
#include <utility>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float WIDTH = 560.0f;
constexpr float ROW_HEIGHT = 34.0f;
constexpr int VISIBLE_ROWS = 9;
constexpr std::size_t MAX_RECENT = 5;
constexpr const char* TOOL_KEY = "arac/";

// Küçük harf ve Türkçe harfsiz: "Arka Planı" = "arka plani"
std::string folded(const std::string& text) {
    static constexpr std::pair<const char*, char> LETTERS[] = {{"ç", 'c'}, {"ğ", 'g'}, {"ı", 'i'}, {"ö", 'o'}, {"ş", 's'}, {"ü", 'u'}, {"â", 'a'}, {"î", 'i'}};
    std::string result = Kassist::FeatureCatalog::lower(text);
    for (const auto& [letter, plain] : LETTERS) {
        for (std::size_t at = 0; (at = result.find(letter, at)) != std::string::npos;) result.replace(at, 2, 1, plain);
    }
    return result;
}

std::vector<std::string> words(const std::string& text) {
    std::istringstream stream(text);
    std::vector<std::string> result;
    for (std::string word; stream >> word;) result.push_back(std::move(word));
    return result;
}

bool startsWord(const std::string& text, const std::string& word) {
    for (std::size_t at = 0; (at = text.find(word, at)) != std::string::npos; ++at) {
        if (at == 0 || text[at - 1] == ' ' || text[at - 1] == '(') return true;
    }
    return false;
}

// Küçük sayı daha iyi; uymuyorsa -1.
int wordScore(const std::string& word, const std::string& label, const std::string& path, const std::string& info) {
    if (label.starts_with(word)) return 0;
    if (startsWord(label, word)) return 1;
    if (label.find(word) != std::string::npos) return 4;
    if (startsWord(path, word)) return 6;
    if (startsWord(info, word)) return 8;
    return -1;
}

struct Root {
    const char* label;
    std::function<void()> items;
};

std::vector<Root> roots(Kdata::WorkspaceStateData& state, bool& close) {
    return {{tr("Dosya"), [&] { close = WorkspaceMenus::file(state) || close; }},
            {tr("Düzen"), [&] { WorkspaceMenus::edit(state); }},
            {tr("Görünüm##menu"), [&] { WorkspaceMenus::view(state); }},
            {tr("Katman"), [&] { WorkspaceMenus::layer(state); }},
            {tr("Filtreler"), [&] { WorkspaceMenus::filters(state); }},
            {tr("Araçlar"), [&] { WorkspaceMenus::tools(state); }}};
}

} // namespace

std::vector<Menu::Command> CommandSearch::collect(Kdata::WorkspaceStateData& state) {
    std::vector<Menu::Command> result;
    for (const UIRegistry::ToolUI_Info& tool : UIRegistry::ToolRegistry::getCanvasTools()) {
        result.push_back({TOOL_KEY + tool.name, tool.tooltip, tr("Sol araç paneli"), {}, tool.info, true, state.tools.activeCanvasTool == tool.id});
    }
    bool close = false;
    for (const Root& root : roots(state, close)) {
        std::vector<Menu::Command> items = Menu::collect(root.label, root.items);
        std::move(items.begin(), items.end(), std::back_inserter(result));
    }
    return result;
}

bool CommandSearch::run(Kdata::WorkspaceStateData& state, const std::string& key) {
    for (const UIRegistry::ToolUI_Info& tool : UIRegistry::ToolRegistry::getCanvasTools()) {
        if (key != TOOL_KEY + tool.name) continue;
        LayerAdjustments::deselect(state);      // aracın değerleri Özellikler'de görünsün
        state.tools.activePluginPanel.clear();
        state.tools.activeCanvasTool = tool.id;
        return false;
    }
    bool close = false;
    for (const Root& root : roots(state, close)) Menu::run(root.label, key, root.items);
    return close;
}

std::vector<Menu::Command> CommandSearch::filter(const std::vector<Menu::Command>& all, const std::string& query) {
    const std::vector<std::string> wanted = words(folded(query));
    if (wanted.empty()) return all;
    std::vector<std::pair<int, const Menu::Command*>> exact, partial;
    for (const Menu::Command& command : all) {
        const std::string label = folded(command.label), path = folded(command.path), info = folded(command.info);
        int score = command.enabled ? 0 : 3;
        int matched = 0;
        bool complete = true;
        for (const std::string& word : wanted) {
            const int value = wordScore(word, label, path, info);
            complete = complete && value >= 0;
            score += std::max(value, 0);
            if (word.size() > 2 && value >= 0 && value <= 1) ++matched;
        }
        if (complete) exact.emplace_back(score, &command);
        else if (matched > 0) partial.emplace_back(-matched, &command);
    }
    // Bütün sözcükler tutmuyorsa adı en çok benzeyenler: "arka planı kaldır" → Arka planı sil
    std::vector<std::pair<int, const Menu::Command*>>& found = exact.empty() ? partial : exact;
    std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<Menu::Command> result;
    for (const auto& [score, command] : found) {
        if (exact.empty() && score > found.front().first) break;
        result.push_back(*command);
    }
    return result;
}

bool CommandSearch::render(Kdata::WorkspaceStateData& state, const ImVec2& top) {
    if (state.editors.commandSearchRequested) {
        state.editors.commandSearchRequested = false;
        query[0] = '\0';
        all = collect(state);
        // Son kullanılanlar başa gelir.
        for (auto key = recent.rbegin(); key != recent.rend(); ++key) {
            const auto found = std::find_if(all.begin(), all.end(), [&](const Menu::Command& command) { return command.key == *key; });
            if (found != all.end()) std::rotate(all.begin(), found, found + 1);
        }
        results = all;
        filtered.clear();
        selected = 0;
        scrollToSelected = true;
        ImGui::OpenPopup(POPUP_ID);
    }
    if (!ImGui::IsPopupOpen(POPUP_ID)) return false;

    const ThemePalette& palette = SircaTheme::palette();
    ImGui::SetNextWindowPos(top, ImGuiCond_Always, ImVec2(0.5f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(std::min(WIDTH, ImGui::GetWindowWidth() - 24.0f), 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, 14.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_PopupBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 10.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 6.0f));
    ImGui::PushStyleColor(ImGuiCol_PopupBg, palette.popupBg);
    ImGui::PushStyleColor(ImGuiCol_Border, palette.borderStrong);

    std::string chosen;
    bool ask = false;
    if (ImGui::BeginPopup(POPUP_ID, ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove)) {
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(12.0f, 9.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 9.0f);
        if (!ImGui::IsAnyItemActive() && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(-1.0f);
        const bool entered = ImGui::InputTextWithHint("##CommandQuery", tr("Ne yapmak istiyorsunuz? Örnek: arka plan"), query, sizeof(query),
                                                      ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::PopStyleVar(2);

        if (filtered != query) {
            filtered = query;
            results = filter(all, filtered);
            selected = 0;
            scrollToSelected = true;
        }
        // Yazı varken son satır isteği kuşa iletir.
        const bool canAsk = filtered.find_first_not_of(' ') != std::string::npos;
        const int count = static_cast<int>(results.size()) + (canAsk ? 1 : 0);
        const int step = (ImGui::IsKeyPressed(ImGuiKey_DownArrow) ? 1 : 0) - (ImGui::IsKeyPressed(ImGuiKey_UpArrow) ? 1 : 0);
        if (step != 0 && count > 0) {
            selected = (selected + step + count) % count;
            scrollToSelected = true;
        }

        int pressed = entered ? selected : -1;
        const float height = ROW_HEIGHT * static_cast<float>(std::clamp(count, 1, VISIBLE_ROWS));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::BeginChild("CommandResults", ImVec2(0.0f, height), ImGuiChildFlags_None, ImGuiWindowFlags_NoNav);
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const bool mouseMoved = ImGui::GetIO().MouseDelta.x != 0.0f || ImGui::GetIO().MouseDelta.y != 0.0f;
        for (int i = 0; i < count; ++i) {
            ImGui::PushID(i);
            if (ImGui::InvisibleButton("##CommandRow", ImVec2(ImGui::GetContentRegionAvail().x, ROW_HEIGHT))) pressed = i;
            if (ImGui::IsItemHovered() && mouseMoved) selected = i;
            if (i == selected && scrollToSelected) ImGui::SetScrollHereY(0.5f);
            const ImVec2 min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
            const float textY = (min.y + max.y - ImGui::GetTextLineHeight()) * 0.5f;
            if (i == selected) drawList->AddRectFilled(min, max, SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.22f)), 8.0f);
            if (i == static_cast<int>(results.size())) {
                const std::string text = tr("Sırça'ya sor: ") + ("“" + filtered + "”");
                ImGui::PushClipRect(min, max, true);
                drawList->AddText(ImVec2(min.x + 12.0f, textY), SircaTheme::u32(palette.accent), text.c_str());
                ImGui::PopClipRect();
                ImGui::PopID();
                continue;
            }
            const Menu::Command& command = results[static_cast<std::size_t>(i)];
            if (!command.info.empty()) ImGui::SetItemTooltip("%s", command.info.c_str());
            // Sağda kısayol, solunda menüdeki yeri; ad sığmazsa kırpılır.
            float right = max.x - 12.0f;
            SircaTheme::pushFont(FontRole::SMALL);
            const float smallY = (min.y + max.y - ImGui::GetTextLineHeight()) * 0.5f;
            if (!command.shortcut.empty()) {
                right -= ImGui::CalcTextSize(command.shortcut.c_str()).x;
                drawList->AddText(ImVec2(right, smallY), SircaTheme::u32(palette.textMuted), command.shortcut.c_str());
                right -= 14.0f;
            }
            right -= ImGui::CalcTextSize(command.path.c_str()).x;
            drawList->AddText(ImVec2(right, smallY), SircaTheme::u32(palette.textFaint), command.path.c_str());
            SircaTheme::popFont();
            ImGui::PushClipRect(min, ImVec2(right - 10.0f, max.y), true);
            const std::string label = command.selected ? command.label + "  ✓" : command.label;
            drawList->AddText(ImVec2(min.x + 12.0f, textY), SircaTheme::u32(command.enabled ? palette.text : palette.textFaint), label.c_str());
            ImGui::PopClipRect();
            ImGui::PopID();
        }
        if (count == 0) ImGui::TextDisabled("%s", tr("Komut bulunamadı."));
        scrollToSelected = false;
        ImGui::EndChild();
        ImGui::PopStyleColor();
        ImGui::PopStyleVar();

        if (pressed >= 0 && pressed < count) {
            if (pressed == static_cast<int>(results.size())) ask = true;
            else if (results[static_cast<std::size_t>(pressed)].enabled) chosen = results[static_cast<std::size_t>(pressed)].key;
        }
        if (ask || !chosen.empty() || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar(4);

    if (ask) {
        state.assistant.askRequest = filtered;
        state.assistant.openRequested = true;
    }
    if (chosen.empty()) return false;
    std::erase(recent, chosen);
    recent.insert(recent.begin(), chosen);
    if (recent.size() > MAX_RECENT) recent.pop_back();
    return run(state, chosen);
}

} // namespace Kui
