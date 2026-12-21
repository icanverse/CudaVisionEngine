#ifndef KIVILCIM_PLUGIN_PLUGIN_SHA256_H
#define KIVILCIM_PLUGIN_PLUGIN_SHA256_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace Kplugin {

    // SHA-256 (FIPS 180-4). Paket özeti için; parola / imza işi için değildir.
    class Sha256 {
    public:
        Sha256();
        void update(const void* data, std::size_t size);
        [[nodiscard]] std::array<std::uint8_t, 32> finish();
        [[nodiscard]] std::string finishHex();

    private:
        void block(const std::uint8_t* chunk);

        std::array<std::uint32_t, 8> state{};
        std::array<std::uint8_t, 64> buffer{};
        std::size_t bufferSize = 0;
        std::uint64_t totalBytes = 0;
    };

    // Paket özeti: manifest dışındaki tüm dosyalar, göreli yolları (UTF-8, '/' ayraçlı) sıralanarak;
    // her dosya için yol + '\0' + 8 bayt boyut (küçük uçlu) + içerik özete katılır.
    // Okunamayan dosyada false + ileti.
    bool computePackageDigest(const std::filesystem::path& folder, std::string& hex, std::string& error);

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_SHA256_H
