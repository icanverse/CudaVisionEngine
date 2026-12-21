#ifndef KIVILCIM_PLUGIN_PLUGIN_PLUGINREGISTRY_H
#define KIVILCIM_PLUGIN_PLUGIN_PLUGINREGISTRY_H

#include "Plugin/Manifest.h"

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Kplugin {

    enum class Origin {
        BUILTIN,   // programın içine derlenmiş (manifest metni gömülü)
        PROGRAM,   // programla gelen: <resources>/eklentiler/
        USER       // kullanıcının kurduğu: %APPDATA%/Sirca/eklentiler/ (Linux: ~/.config/sirca/eklentiler/;
                   // KIVILCIM_EKLENTILER ortam değişkeni bunu değiştirir)
    };

    enum class Status {
        ACTIVE,     // katkıları kayıt defterlerinde
        DISABLED,   // yüklenmedi (uyumsuz sürüm / arka uç / kademe, aynı kimlik)
        FAILED      // hatalı (manifest, katkı ya da çalışırken derleme hatası); uygulama etkilenmez
    };

    const char* originName(Origin origin, bool english = false);
    const char* statusName(Status status, bool english = false);

    struct PluginInfo {
        Manifest manifest;
        std::filesystem::path folder;      // BUILTIN'de boş
        Origin origin = Origin::BUILTIN;
        Status status = Status::ACTIVE;
        std::string message;               // durum açıklaması (hata, uyarı)
        bool digestVerified = false;       // OZET verilmiş ve tutuyor

        // Paket içi göreli yolun mutlak hali (isSafeRelativePath denetlenmiş olmalı).
        [[nodiscard]] std::filesystem::path file(const std::string& relativeUtf8) const;
    };

    // Bir genişletme noktasının işleyicisi. apply katkıyı ilgili kayıt defterine işler; hata
    // verirse eklentinin o ana kadar işlenmiş katkıları revert ile geri alınır ve eklenti FAILED olur.
    struct ContributionHandler {
        std::function<bool(const PluginInfo& plugin, const Contribution& contribution, std::string& error)> apply;
        std::function<void(const PluginInfo& plugin, const Contribution& contribution)> revert;
    };

    // Eklentilerin tek kayıt defteri. Yükleme sırası: yerleşikler (loadBuiltin), program klasörü,
    // kullanıcı klasörü. Aynı kimlik ikinci kez gelirse ikincisi DISABLED kalır.
    // İşleyiciler eklentiler yüklenmeden önce kaydolmalıdır.
    class PluginRegistry {
    public:
        static void registerHandler(const std::string& point, ContributionHandler handler);

        // Programa gömülü manifesti yükler (Origin::BUILTIN; yerel kademeye izin verilir).
        static bool loadBuiltin(std::string_view manifestText, std::string& error);

        // Kökün her alt klasörünü (içinde eklenti.kvlcm-eklenti olan) eklenti olarak yükler.
        // Yüklenen (ACTIVE) eklenti sayısını döndürür.
        static int loadFolder(const std::filesystem::path& root, Origin origin);

        // Program ve kullanıcı klasörlerini bir kez yükler (sonraki çağrılar bir şey yapmaz).
        static void loadInstalled();

        // Tek bir paketi doğrular (yüklemeden). Paket özeti aracı ve eklenti yazarları için.
        static bool validatePackage(const std::filesystem::path& folder, Manifest& manifest, std::string& error);

        [[nodiscard]] static std::vector<PluginInfo> plugins();
        [[nodiscard]] static std::optional<PluginInfo> find(const std::string& id);

        // Çalışırken ortaya çıkan hata (ör. çekirdek derlenemedi): eklenti FAILED işaretlenir.
        static void markFailed(const std::string& id, const std::string& message);

        [[nodiscard]] static std::filesystem::path programFolder();
        [[nodiscard]] static std::filesystem::path userFolder();
    };

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_PLUGINREGISTRY_H
