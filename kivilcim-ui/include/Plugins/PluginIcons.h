#ifndef KIVILCIM_UI_PLUGINS_PLUGINICONS_H
#define KIVILCIM_UI_PLUGINS_PLUGINICONS_H

#include "AssetsManager/IconManager.h"
#include "Plugin/PluginRegistry.h"
#include "imgui.h"

#include <string>

namespace Kui {
namespace PluginIcons {

    // Eklenti ikonları atlasın dışında, paketin kendi PNG'sinden ayrı dokulara yüklenir
    // (beyaz, şeffaf arka planlı; tema rengiyle boyanır). Yüklenemeyen dosya da önbelleğe
    // girer (her karede yeniden denenmez). 0: ikon yok.
    unsigned int texture(const std::string& fileUtf8);

    // Eklentinin ikon dosyası (UTF-8 mutlak yol) ya da boş.
    std::string iconFile(const Kplugin::PluginInfo& plugin);

    // İkonu olmayan eklentinin kademesine göre varsayılan atlas ikonu.
    Icon fallback(const Kplugin::PluginInfo& plugin);

    // Doku varsa onu, yoksa atlas ikonunu çizer.
    void draw(ImDrawList* drawList, unsigned int textureId, Icon fallbackIcon, const ImVec2& min, const ImVec2& max,
              ImU32 color);

    // GL bağlamı kapanmadan çağrılır.
    void shutdown();

} // namespace PluginIcons
} // namespace Kui

#endif // KIVILCIM_UI_PLUGINS_PLUGINICONS_H
