#ifndef KIVILCIM_PLUGIN_PLUGIN_PLUGINREGISTRY_H
#define KIVILCIM_PLUGIN_PLUGIN_PLUGINREGISTRY_H

#include "Platform/Locale.h"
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

    const char* originName(Origin origin, bool english = Kcore::Locale::english());
    const char* statusName(Status status, bool english = Kcore::Locale::english());

    struct PluginInfo {
        Manifest manifest;
        std::filesystem::path folder;      // BUILTIN'de boş
        Origin origin = Origin::BUILTIN;
        Status status = Status::ACTIVE;
        std::string message;               // durum açıklaması (hata, uyarı)
        bool digestVerified = false;       // OZET verilmiş ve tutuyor
        bool switchedOff = false;          // kullanıcı kapattığı için yüklenmedi (DISABLED)
        bool removed = false;              // bu oturumda kaldırıldı; katkıları yeniden başlatınca kalkar
        bool updatePending = false;        // yeni sürümü kuruldu; yeniden başlatınca yüklenir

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

        // Tek bir paket klasörünü yükler (kurulumdan hemen sonra). ACTIVE kaldıysa true.
        static bool loadPackage(const std::filesystem::path& folder, Origin origin);

        // Program ve kullanıcı klasörlerini bir kez yükler (sonraki çağrılar bir şey yapmaz).
        static void loadInstalled();

        // Klasörlere sonradan eklenmiş paketleri yükler (yüklenmişlere dokunmaz). Yüklenen sayısı.
        static int rescan();

        // Kullanıcının aç/kapat tercihi (kullanıcı klasöründeki eklenti_durumu.kvlcm). Kapalı eklenti
        // açılışta yüklenmez. Değişiklik yeniden başlatınca geçerli olur: çalışırken katkı kaldırmak,
        // arka planda çalışan betiklerin tuttuğu tanımları geçersiz kılardı. Yerleşikler kapatılamaz.
        [[nodiscard]] static bool isSwitchedOff(const std::string& id);
        static bool setSwitchedOff(const std::string& id, bool off, std::string& error);

        // Kurulum aracının bildirimleri (arayüz "yeniden başlatınca" notu için).
        static void markRemoved(const std::string& id);
        static void markUpdatePending(const std::string& id);

        // Tek bir paketi doğrular (yüklemeden). Paket özeti aracı ve eklenti yazarları için.
        static bool validatePackage(const std::filesystem::path& folder, Manifest& manifest, std::string& error);

        [[nodiscard]] static std::vector<PluginInfo> plugins();
        [[nodiscard]] static std::optional<PluginInfo> find(const std::string& id);

        // Çalışırken ortaya çıkan hata (ör. çekirdek derlenemedi): eklenti FAILED işaretlenir.
        static void markFailed(const std::string& id, const std::string& message);

        [[nodiscard]] static std::filesystem::path programFolder();
        [[nodiscard]] static std::filesystem::path userFolder();
        [[nodiscard]] static std::filesystem::path stateFile();
    };

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_PLUGINREGISTRY_H
