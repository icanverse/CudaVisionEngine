#ifndef KIVILCIM_UI_PLUGINS_PLUGINMANAGERVIEW_H
#define KIVILCIM_UI_PLUGINS_PLUGINMANAGERVIEW_H

#include "Plugin/Catalog.h"
#include "Plugin/PluginInstaller.h"

#include <memory>
#include <string>
#include <vector>

namespace Kui {

    // Eklenti yönetimi: kurulu eklentilerin listesi (aç/kapat, sürüm, kademe, durum),
    // ayrıntı kartı (açıklama, kaynak, özet / imza, getirdikleri, hata), klasörden / zip'ten
    // kurma, kaldırma ve yeniden tarama. Karşılama ekranının "Eklentiler" sekmesi ile
    // Tercihler › Eklentiler aynı örneği çizer (seçim ve iletiler ortak).
    // "Keşfet" sekmesi eklenti deposunun katalogunu gösterir: kurma, güncelleme. Ağa yalnızca
    // kullanıcı Keşfet'i ilk açtığında ve "Yenile"ye bastığında çıkılır; indirme arka planda.
    class PluginManagerView {
    public:
        static PluginManagerView& instance();

        // Kur / klasör / tara düğmeleri ve arama (araç çubuğu). width: kullanılabilir genişlik.
        void renderActions();
        // Liste ve ayrıntı. wide: ayrıntı listenin sağında (yoksa altında).
        void render(bool wide);

        // Bir sonraki çizimde bu eklentiyi gösterir: kuruluysa Kurulu listesinde seçili, değilse Keşfet'te aranmış.
        void showPlugin(const std::string& id);

        [[nodiscard]] int pluginCount() const;
        // Oturumda yeniden başlatma gerektiren bir değişiklik yapıldı mı (aç/kapat, kaldırma, güncelleme).
        [[nodiscard]] bool restartNeeded() const;

    private:
        PluginManagerView() = default;

        std::vector<Kplugin::PluginInfo> plugins;   // her karede kayıt defterinden
        std::string selectedId;
        std::string selectedFolder;                 // aynı kimlikli iki kayıt (ör. kopya) ayrılsın
        char search[96] = {};

        std::string statusText;
        bool statusError = false;
        double statusUntil = 0.0;

        // Keşfet
        struct CatalogJob;
        struct PackageJob;
        int tab = 0;                                // 0: Kurulu, 1: Keşfet
        Kplugin::Catalog catalog;
        std::string catalogFrom;
        std::string catalogError;
        std::vector<std::string> catalogSkipped;
        bool catalogLoaded = false;
        std::shared_ptr<CatalogJob> catalogJob;     // katalog alınırken
        std::shared_ptr<PackageJob> packageJob;     // paket indirilirken

        Kplugin::PackagePreview preview;
        bool installRequested = false;
        std::string uninstallId;
        bool uninstallRequested = false;
        unsigned int hostViewport = 0;

        void refresh();
        void showStatus(const std::string& text, bool error);
        void beginInstall(const std::string& sourceUtf8);

        const Kplugin::PluginInfo* selected() const;
        void renderList(float width, float height);
        void renderRow(const Kplugin::PluginInfo& plugin, float width);
        void renderDetail(const Kplugin::PluginInfo& plugin);
        void renderStatus();
        void renderPopups();

        void startCatalog();
        void startPackage(const Kplugin::CatalogEntry& entry);
        void pollJobs();
        void renderDiscover(float width, float height);
        void renderCatalogRow(const Kplugin::CatalogEntry& entry, float width);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PLUGINS_PLUGINMANAGERVIEW_H
