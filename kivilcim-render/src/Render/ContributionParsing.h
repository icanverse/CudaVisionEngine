#ifndef KIVILCIM_RENDER_RENDER_CONTRIBUTIONPARSING_H
#define KIVILCIM_RENDER_RENDER_CONTRIBUTIONPARSING_H

#include "Plugin/PluginRegistry.h"
#include "Render/AdjustmentRegistry.h"

#include <filesystem>
#include <string>
#include <vector>

// AYAR ve GECIS katkılarının ortak okuyucuları.
namespace Krender::ContributionParsing {

    // PARAMETRE anahtar "Ad" "Name" nötr en_az en_çok ["%.2f"]
    bool parseParameter(const std::vector<std::string>& tokens, ParameterDefinition& out, std::string& error);

    // AYAR'ın metin parametreleri:
    //   EGRI anahtar "Ad" "Name" [ton | renk | duz]
    //   RENK anahtar "Ad" "Name" "#rrggbb"
    //   LUT anahtar "Ad" "Name"
    [[nodiscard]] bool isTextParameter(const std::string& word);
    bool parseTextParameter(const std::vector<std::string>& tokens, ParameterDefinition& out, std::string& error);

    // KAYNAK + GIRIS denetimi; file: kaynağın mutlak yolu.
    bool resolveKernel(const Kplugin::PluginInfo& plugin, const std::string& sourcePath, const std::string& entry,
                       std::filesystem::path& file, std::string& error);

    // Paket içi dosyanın UTF-8 mutlak yolu.
    std::string packageFile(const Kplugin::PluginInfo& plugin, const std::string& relative);

} // namespace Krender::ContributionParsing

namespace Krender {
    // GECIS işleyicisini kaydeder (installPluginSupport çağırır).
    void registerTransitionHandler();
    // AYAR ve GECIS işleyicileri + yerleşik manifest (bir kez).
    void installPluginSupport();
}

#endif // KIVILCIM_RENDER_RENDER_CONTRIBUTIONPARSING_H
