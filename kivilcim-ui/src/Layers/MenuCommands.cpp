#include "Layers/MenuCommands.h"

#include "imgui.h"

#include <cstdarg>
#include <cstdio>

namespace Kui::Menu {

namespace {

enum class Mode { DRAW, COLLECT, RUN };

struct Level {
    std::string label;
    bool enabled;
};

Mode mode = Mode::DRAW;
std::vector<Level> levels;
std::vector<Command> commands;
std::string target;
bool lastIsItem = false;            // ipucu son komuta mı ait

std::string visible(const char* label) {
    const std::string text = label;
    return text.substr(0, text.find("##"));
}

std::string path() {
    std::string text;
    for (const Level& level : levels) text += (text.empty() ? "" : " › ") + level.label;
    return text;
}

bool visit(const char* label, const char* shortcut, bool selected, bool enabled) {
    enabled = enabled && (levels.empty() || levels.back().enabled);
    std::string key = path() + "/" + label;
    if (mode == Mode::RUN) return enabled && key == target;
    commands.push_back({std::move(key), visible(label), path(), shortcut != nullptr ? shortcut : "", {}, enabled, selected});
    lastIsItem = true;
    return false;
}

void walk(Mode value, const char* root, const std::function<void()>& items) {
    mode = value;
    levels.assign(1, {visible(root), true});
    lastIsItem = false;
    try {
        items();
    } catch (...) {
        mode = Mode::DRAW;
        levels.clear();
        throw;
    }
    mode = Mode::DRAW;
    levels.clear();
}

} // namespace

bool begin(const char* label, bool enabled) {
    if (mode == Mode::DRAW) return ImGui::BeginMenu(label, enabled);
    levels.push_back({visible(label), enabled && (levels.empty() || levels.back().enabled)});
    lastIsItem = false;
    return true;
}

void end() {
    if (mode == Mode::DRAW) {
        ImGui::EndMenu();
        return;
    }
    levels.pop_back();
    lastIsItem = false;
}

bool item(const char* label, const char* shortcut, bool selected, bool enabled) {
    if (mode == Mode::DRAW) return ImGui::MenuItem(label, shortcut, selected, enabled);
    return visit(label, shortcut, selected, enabled);
}

bool item(const char* label, const char* shortcut, bool* selected, bool enabled) {
    if (mode == Mode::DRAW) return ImGui::MenuItem(label, shortcut, selected, enabled);
    if (!visit(label, shortcut, *selected, enabled)) return false;
    *selected = !*selected;
    return true;
}

void tooltip(const char* format, ...) {
    va_list arguments;
    va_start(arguments, format);
    if (mode == Mode::DRAW) {
        ImGui::SetItemTooltipV(format, arguments);
    } else if (mode == Mode::COLLECT && lastIsItem && !commands.empty()) {
        char text[512];
        std::vsnprintf(text, sizeof(text), format, arguments);
        commands.back().info = text;
    }
    va_end(arguments);
}

void separator() {
    if (mode == Mode::DRAW) ImGui::Separator();
}

bool drawing() { return mode == Mode::DRAW; }

std::vector<Command> collect(const char* root, const std::function<void()>& items) {
    commands.clear();
    walk(Mode::COLLECT, root, items);
    return std::move(commands);
}

void run(const char* root, const std::string& key, const std::function<void()>& items) {
    target = key;
    walk(Mode::RUN, root, items);
}

} // namespace Kui::Menu
