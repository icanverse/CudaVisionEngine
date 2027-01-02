#include "Plugin/ContentRegistry.h"

#include "Plugin/PluginRegistry.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <system_error>

namespace Kplugin {

namespace {

struct ContentState {
    std::mutex mutex;
    std::vector<ContentItem> items;
};

ContentState& state() {
    static ContentState instance;
    return instance;
}

constexpr std::array KNOWN_KINDS = {ContentKinds::PRESET, ContentKinds::LUT, ContentKinds::SCRIPT,
                                    ContentKinds::MATERIAL, ContentKinds::BRUSH, ContentKinds::PRESENTATION_TEMPLATE,
                                    ContentKinds::ASSISTANT, ContentKinds::LIGHT_EFFECT};

bool applyContent(const PluginInfo& plugin, const Contribution& contribution, std::string& error) {
    const std::vector<std::string>& args = contribution.arguments;
    if (args.size() < 4 || args.size() > 5) {
        error = "biçim: ICERIK <tür> <kimlik> <dosya> \"Ad\" [\"Name\"]";
        return false;
    }
    const std::string& kind = args[0];
    if (std::none_of(KNOWN_KINDS.begin(), KNOWN_KINDS.end(), [&](const char* known) { return kind == known; })) {
        error = "bilinmeyen içerik türü '" + kind + "' (on_ayar, lut, betik, materyal, firca, sunum_sablonu, kus, isik_efekti)";
        return false;
    }
    if (!isValidLocalId(args[1])) {
        error = "geçersiz içerik kimliği '" + args[1] + "' (küçük harf, rakam, _)";
        return false;
    }
    if (!isSafeRelativePath(args[2])) {
        error = "dosya yolu paketin içinde ve göreli olmalı: " + args[2];
        return false;
    }

    ContentItem item;
    item.pluginId = plugin.manifest.id;
    item.kind = kind;
    item.id = plugin.manifest.id + "/" + args[1];
    item.nameTr = args[3];
    if (args.size() > 4) item.nameEn = args[4];
    item.file = plugin.file(args[2]);
    std::error_code code;
    if (!plugin.folder.empty() && !std::filesystem::is_regular_file(item.file, code)) {
        error = "dosya bulunamadı: " + args[2];
        return false;
    }

    ContentState& content = state();
    std::lock_guard lock(content.mutex);
    if (std::any_of(content.items.begin(), content.items.end(), [&](const ContentItem& other) { return other.id == item.id; })) {
        error = "aynı içerik kimliği iki kez: " + args[1];
        return false;
    }
    content.items.push_back(std::move(item));
    return true;
}

void revertContent(const PluginInfo& plugin, const Contribution& contribution) {
    if (contribution.arguments.size() < 2) return;
    const std::string id = plugin.manifest.id + "/" + contribution.arguments[1];
    ContentState& content = state();
    std::lock_guard lock(content.mutex);
    std::erase_if(content.items, [&](const ContentItem& item) { return item.id == id; });
}

} // namespace

void ContentRegistry::install() {
    PluginRegistry::registerHandler("ICERIK", {applyContent, revertContent});
}

std::vector<ContentItem> ContentRegistry::all() {
    ContentState& content = state();
    std::lock_guard lock(content.mutex);
    return content.items;
}

std::vector<ContentItem> ContentRegistry::ofKind(const std::string& kind) {
    std::vector<ContentItem> items = all();
    std::erase_if(items, [&](const ContentItem& item) { return item.kind != kind; });
    return items;
}

} // namespace Kplugin
