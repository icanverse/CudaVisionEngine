#include "Plugins/PluginIcons.h"

#include "Layers/ToolboxIconButton.h"
#include "TextureUtility/TextureUtility.h"

#include <cstdint>
#include <unordered_map>

namespace Kui {
namespace PluginIcons {

namespace {

std::unordered_map<std::string, unsigned int>& cache() {
    static std::unordered_map<std::string, unsigned int> textures;
    return textures;
}

} // namespace

unsigned int texture(const std::string& fileUtf8) {
    if (fileUtf8.empty()) return 0;
    auto& textures = cache();
    const auto found = textures.find(fileUtf8);
    if (found != textures.end()) return found->second;
    int width = 0;
    int height = 0;
    // Atlas gibi mipmap'li (küçültülerek çizilir) ve dikey çevrilmeden (ImGui UV düzeni).
    const unsigned int id = TextureUtility::loadMipmappedTextureFromFile(fileUtf8.c_str(), width, height);
    textures.emplace(fileUtf8, id);
    return id;
}

std::string iconFile(const Kplugin::PluginInfo& plugin) {
    if (plugin.manifest.icon.empty() || plugin.folder.empty()) return {};
    const std::u8string text = plugin.file(plugin.manifest.icon).u8string();
    return std::string(text.begin(), text.end());
}

Icon fallback(const Kplugin::PluginInfo& plugin) {
    if (plugin.origin == Kplugin::Origin::BUILTIN) return Icon::Settings;
    switch (plugin.manifest.tier) {
        case Kplugin::Tier::CONTENT: return Icon::Swatches;
        case Kplugin::Tier::KERNEL:  return Icon::Shader;
        case Kplugin::Tier::SCRIPT:  return Icon::Node_Graph;
        case Kplugin::Tier::NATIVE:  return Icon::Gpu;
    }
    return Icon::Adjustment;
}

void draw(ImDrawList* drawList, unsigned int textureId, Icon fallbackIcon, const ImVec2& min, const ImVec2& max,
          ImU32 color) {
    if (drawList == nullptr) return;
    if (textureId != 0) {
        drawList->AddImage((ImTextureID)(intptr_t)textureId, min, max, ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f), color);
        return;
    }
    ToolboxUI::drawIcon(drawList, fallbackIcon, min, max, color);
}

void shutdown() {
    for (auto& [file, id] : cache()) {
        if (id != 0) TextureUtility::deleteTexture(id);
    }
    cache().clear();
}

} // namespace PluginIcons
} // namespace Kui
