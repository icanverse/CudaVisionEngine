#ifndef KIVILCIM_PLUGIN_PLUGIN_PLUGININSTALLER_H
#define KIVILCIM_PLUGIN_PLUGIN_PLUGININSTALLER_H

#include "Plugin/Manifest.h"
#include "Plugin/PluginRegistry.h"

#include <filesystem>
#include <optional>
#include <string>

namespace Kplugin {

    // Kurulmadan önce incelenen paket. Zip'ten geldiyse geçici bir klasöre açılmıştır;
    // install ya da discard bu klasörü temizler.
    struct PackagePreview {
        bool valid = false;
        std::string error;                         // valid değilse neden
        Manifest manifest;
        std::filesystem::path folder;              // manifestin bulunduğu klasör
        std::filesystem::path extractedRoot;       // zip açıldıysa geçici kök (boş: klasörden)
        bool digestVerified = false;
        std::optional<PluginInfo> installed;       // aynı kimlikli kurulu kullanıcı eklentisi (güncelleme)
        std::string warning;                       // ör. imzasız / çekirdek kodu notu
    };

    struct InstallResult {
        bool ok = false;
        bool restartNeeded = false;                // güncelleme: eski sürüm bu oturumda yüklü kalır
        std::string message;
    };

    // Kullanıcı eklentilerinin kurulumu ve kaldırılması. Kurulum, paketi kullanıcı klasörüne
    // <kimlik>/ adıyla kopyalar; yeni eklenti hemen yüklenir, güncelleme yeniden başlatınca.
    // Kaldırma klasörü çöp kutusuna taşır (Windows: Geri Dönüşüm Kutusu); katkılar yeniden
    // başlatınca kalkar. Programla gelen ve yerleşik eklentiler kaldırılamaz (kapatılabilir).
    class PluginInstaller {
    public:
        // Klasör ya da .zip: manifesti okur, doğrular (kimlik, API sürümü, kademe, özet,
        // kimlik çakışması). Arşiv geçici klasöre açılır.
        [[nodiscard]] static PackagePreview inspect(const std::filesystem::path& source);
        static InstallResult install(PackagePreview& preview);
        static void discard(PackagePreview& preview);

        static InstallResult uninstall(const std::string& id);

        // inspect + install (başsız araç için).
        static InstallResult installFrom(const std::filesystem::path& source);
    };

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_PLUGININSTALLER_H
