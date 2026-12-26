#ifndef KIVILCIM_UI_PERSISTENCE_THUMBNAILCACHE_H
#define KIVILCIM_UI_PERSISTENCE_THUMBNAILCACHE_H

#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

namespace Kui {

    // Kütüphane kartlarının küçük resimlerini diskte saklar. Böylece açılışta
    // her projenin orijinal görseli yeniden çözülmez.
    //
    // Konum: <AppPaths::dataDirectory()>/thumbs/<anahtar>.kthumb
    // Anahtar görselin yolu, boyutu ve değiştirilme zamanından üretilir; görsel
    // değişirse eski kayıt kullanılmaz.
    // Biçim: "KTHB", sürüm, genişlik, yükseklik, orijinal genişlik/yükseklik (int32),
    // ardından genişlik * yükseklik * 4 bayt RGBA (OpenGL satır düzeni).
    class ThumbnailCache {
    public:
        static bool load(const std::string& imagePath, int width, int height,
                         std::vector<unsigned char>& outPixels,
                         int& outOriginalWidth, int& outOriginalHeight) {
            const std::filesystem::path file = cacheFile(imagePath);
            if (file.empty()) return false;

            std::ifstream stream(file, std::ios::binary);
            if (!stream) return false;

            Header header{};
            stream.read(reinterpret_cast<char*>(&header), sizeof(header));
            if (!stream || header.magic != MAGIC || header.version != VERSION ||
                header.width != width || header.height != height) {
                return false;
            }

            outPixels.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4);
            stream.read(reinterpret_cast<char*>(outPixels.data()), static_cast<std::streamsize>(outPixels.size()));
            if (!stream) {
                outPixels.clear();
                return false;
            }

            outOriginalWidth = header.originalWidth;
            outOriginalHeight = header.originalHeight;
            return true;
        }

        static void store(const std::string& imagePath, int width, int height,
                          const unsigned char* pixels,
                          int originalWidth, int originalHeight) {
            if (pixels == nullptr || width <= 0 || height <= 0) return;

            const std::filesystem::path file = cacheFile(imagePath);
            if (file.empty()) return;

            std::error_code error;
            std::filesystem::create_directories(file.parent_path(), error);

            std::ofstream stream(file, std::ios::binary | std::ios::trunc);
            if (!stream) return;

            const Header header{MAGIC, VERSION, width, height, originalWidth, originalHeight};
            stream.write(reinterpret_cast<const char*>(&header), sizeof(header));
            stream.write(reinterpret_cast<const char*>(pixels),
                         static_cast<std::streamsize>(static_cast<std::size_t>(width) * height * 4));
        }

        // Ayarlardaki önbellek klasörü (UTF-8); boş ya da yoksa kullanıcı klasörü. Eski kayıtlar taşınmaz.
        static void setRoot(const std::string& folderUtf8) {
            std::lock_guard lock(rootMutex);
            root = FileDialogs::fromUtf8(folderUtf8);
        }

        static std::filesystem::path cacheDirectory() {
            {
                std::lock_guard lock(rootMutex);
                std::error_code error;
                if (!root.empty() && std::filesystem::is_directory(root, error)) return root / "SircaOnbellek" / "thumbs";
            }
            return AppPaths::dataDirectory() / "thumbs";
        }

    private:
        static inline std::mutex rootMutex;   // LibraryLoader arka planda okur
        static inline std::filesystem::path root;

        static constexpr std::uint32_t MAGIC = 0x4248544B;   // "KTHB"
        static constexpr std::int32_t VERSION = 1;

        struct Header {
            std::uint32_t magic;
            std::int32_t version;
            std::int32_t width;
            std::int32_t height;
            std::int32_t originalWidth;
            std::int32_t originalHeight;
        };

        // Görsel bulunamazsa boş yol döner.
        static std::filesystem::path cacheFile(const std::string& imagePath) {
            std::error_code error;
            const std::filesystem::path source = FileDialogs::fromUtf8(imagePath);
            const auto fileSize = std::filesystem::file_size(source, error);
            if (error) return {};
            const auto writeTime = std::filesystem::last_write_time(source, error);
            if (error) return {};

            const std::string identity = imagePath + "|" + std::to_string(fileSize) + "|" +
                                         std::to_string(writeTime.time_since_epoch().count());
            const std::size_t key = std::hash<std::string>{}(identity);

            char name[32];
            std::snprintf(name, sizeof(name), "%016llx.kthumb", static_cast<unsigned long long>(key));
            return cacheDirectory() / name;
        }
    };

} // namespace Kui

#endif // KIVILCIM_UI_PERSISTENCE_THUMBNAILCACHE_H
