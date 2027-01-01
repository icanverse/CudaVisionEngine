#include "Plugin/FeatureRegistry.h"

#include "Plugin/PluginRegistry.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <mutex>

namespace Kplugin {

namespace {

struct KnownFeature {
    const char* keyword;
    const char* nameTr;
};

constexpr std::array KNOWN_FEATURES = {
    KnownFeature{Features::PRESENTATION, "Sunum araçları (gösterim, müzik, geçişler)"},
    KnownFeature{Features::MERGE, "Birleştirme araçları (odak birleştirme)"},
};

struct FeatureState {
    std::mutex mutex;
    std::vector<FeatureItem> items;
    std::array<std::atomic<int>, KNOWN_FEATURES.size()> counts{};   // özelliği açan eklenti sayısı
};

FeatureState& state() {
    static FeatureState instance;
    return instance;
}

int indexOf(const char* feature) {
    for (std::size_t i = 0; i < KNOWN_FEATURES.size(); ++i) {
        if (std::strcmp(KNOWN_FEATURES[i].keyword, feature) == 0) return static_cast<int>(i);
    }
    return -1;
}

bool applyFeature(const PluginInfo& plugin, const Contribution& contribution, std::string& error) {
    if (contribution.arguments.size() != 1) {
        error = "biçim: OZELLIK <ad>";
        return false;
    }
    const std::string& feature = contribution.arguments[0];
    const int index = indexOf(feature.c_str());
    if (index < 0) {
        error = "bilinmeyen özellik '" + feature + "' (bu sürümde: sunum, birlestirme)";
        return false;
    }
    FeatureState& features = state();
    std::lock_guard lock(features.mutex);
    if (std::any_of(features.items.begin(), features.items.end(), [&](const FeatureItem& item) {
            return item.pluginId == plugin.manifest.id && item.feature == feature;
        })) {
        error = "aynı özellik iki kez: " + feature;
        return false;
    }
    features.items.push_back({plugin.manifest.id, feature});
    ++features.counts[index];
    return true;
}

void revertFeature(const PluginInfo& plugin, const Contribution& contribution) {
    if (contribution.arguments.empty()) return;
    const int index = indexOf(contribution.arguments[0].c_str());
    if (index < 0) return;
    FeatureState& features = state();
    std::lock_guard lock(features.mutex);
    const auto removed = std::erase_if(features.items, [&](const FeatureItem& item) {
        return item.pluginId == plugin.manifest.id && item.feature == contribution.arguments[0];
    });
    features.counts[index] -= static_cast<int>(removed);
}

} // namespace

void FeatureRegistry::install() {
    PluginRegistry::registerHandler("OZELLIK", {applyFeature, revertFeature});
}

bool FeatureRegistry::enabled(const char* feature) {
    const int index = indexOf(feature);
    return index >= 0 && state().counts[index].load(std::memory_order_relaxed) > 0;
}

std::vector<FeatureItem> FeatureRegistry::all() {
    FeatureState& features = state();
    std::lock_guard lock(features.mutex);
    return features.items;
}

const char* FeatureRegistry::displayName(const std::string& feature) {
    const int index = indexOf(feature.c_str());
    return index >= 0 ? KNOWN_FEATURES[index].nameTr : "";
}

} // namespace Kplugin
