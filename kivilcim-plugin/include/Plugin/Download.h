#ifndef KIVILCIM_PLUGIN_PLUGIN_DOWNLOAD_H
#define KIVILCIM_PLUGIN_PLUGIN_DOWNLOAD_H

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>

namespace Kplugin {

    // İndirmenin ilerlemesi ve iptali (başka iş parçacığından okunur / yazılır).
    struct DownloadProgress {
        std::atomic<std::uint64_t> received{0};
        std::atomic<std::uint64_t> total{0};     // 0: bilinmiyor
        std::atomic<bool> cancel{false};
    };

    // Kaynağı target dosyasına indirir. Kaynak https adresiyse Windows'ta WinHTTP (sistem vekil
    // sunucusu ayarlarıyla), diğer sistemlerde curl kullanılır; düz http reddedilir. Kaynak yerel
    // dosya yoluysa kopyalanır (deneme ve yerel katalog için). maxBytes aşılırsa durur.
    // Önce target + ".part" yazılır, tamamlanınca yeniden adlandırılır. Hata / iptalde false.
    bool download(const std::string& source, const std::filesystem::path& target, std::uint64_t maxBytes,
                  DownloadProgress* progress, std::string& error);

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_DOWNLOAD_H
