#ifndef KIVILCIM_UI_PLUGINS_PLUGINUI_H
#define KIVILCIM_UI_PLUGINS_PLUGINUI_H

#include "AssetsManager/IconManager.h"
#include "Plugin/UiContributionRegistry.h"
#include "Script/Interpreter.h"

#include <string>
#include <vector>

namespace Kui {
namespace PluginUi {

    // Betik eklentilerinin arayüz katkıları (Faz 3c): yalnızca betiği yüklü (hatasız) eklentilerin öğeleri
    // görünür. Tıklama / değer değişimi ScriptHost kuyruğuna gider; arayüz beklemez.

    // Görünür öğeler (kare başına bir kez okunur).
    [[nodiscard]] const std::vector<Kplugin::UiItem>& visible(Kplugin::UiPoint point);
    [[nodiscard]] const Kplugin::UiItem* find(const std::string& itemId);

    // Paket içi PNG ikonu (0: yok) ve yerleşik ikon adı (büyük / küçük harf duyarsız; bilinmeyen: Node_Graph).
    [[nodiscard]] unsigned int texture(const Kplugin::UiItem& item);
    [[nodiscard]] Icon icon(const Kplugin::UiItem& item);
    [[nodiscard]] bool isKnownIconName(const std::string& name);

    // Öğenin eklentisinin görünen adı (bulunamazsa kimliği).
    [[nodiscard]] std::string pluginName(const Kplugin::UiItem& item);

    // İşlemi kuyruğa koyar. allowedPaths: bu çağrıya izin verilen dosyalar (dışa aktarma hedefi).
    bool call(const Kplugin::UiItem& item, const std::string& procedure, std::vector<Kscript::ScriptArgument> arguments = {},
              std::vector<std::string> allowedPaths = {});

    // Menünün Eklentiler alt menüsündeki öğeler. Açık belge yoksa pasif.
    bool hasMenuItems(Kplugin::MenuSlot slot);
    void menuItems(Kplugin::MenuSlot slot, bool documentOpen);

    // Özellikler panelinde eklenti paneli: başlık ve denetimler.
    void panel(const Kplugin::UiItem& item);

} // namespace PluginUi
} // namespace Kui

#endif // KIVILCIM_UI_PLUGINS_PLUGINUI_H
