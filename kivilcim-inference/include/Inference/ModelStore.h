#ifndef KIVILCIM_INFERENCE_INFERENCE_MODELSTORE_H
#define KIVILCIM_INFERENCE_INFERENCE_MODELSTORE_H

#include "Plugin/Download.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

namespace Kinfer {

    // Programla gelmeyen model dosyası. Kaynak değişse bile özet tutmuyorsa dosya kullanılmaz.
    struct ModelInfo {
        const char* file;
        const char* url;
        const char* sha256;
        std::uint64_t bytes;
        const char* title;
        const char* license;
    };

    // Kullanıcının indirdiği modeller: %LOCALAPPDATA%/Sirca/modeller (KIVILCIM_MODELLER değiştirir).
    class ModelStore {
    public:
        static const ModelInfo& subject();          // konu maskesi: BiRefNet_lite
        static const ModelInfo& depth();            // derinlik: Depth Anything V2 Small

        [[nodiscard]] static std::span<const ModelInfo* const> all();

        [[nodiscard]] static std::filesystem::path path(const ModelInfo& model);
        [[nodiscard]] static bool installed(const ModelInfo& model);
        // Dosyayı siler; gerektiğinde yeniden iner.
        static bool uninstall(const ModelInfo& model, std::string& error);
        // İndirir, özetini denetler, yerine koyar. Başka iş parçacığından çağrılır. KIVILCIM_MODEL_KAYNAGI: dosyanın
        // alınacağı yerel klasör (sınama, çevrimdışı kurulum).
        static bool install(const ModelInfo& model, Kplugin::DownloadProgress& progress, std::string& error);
    };

} // namespace Kinfer

#endif // KIVILCIM_INFERENCE_INFERENCE_MODELSTORE_H
