#ifndef KIVILCIM_PLUGIN_PLUGIN_CONTENTREGISTRY_H
#define KIVILCIM_PLUGIN_PLUGIN_CONTENTREGISTRY_H

#include "Platform/Locale.h"
#include <filesystem>
#include <string>
#include <vector>

namespace Kplugin {

    // İçerik türleri (manifestte ICERIK <tür> ...).
    namespace ContentKinds {
        inline constexpr const char* PRESET = "on_ayar";     // ayar ön ayarı (.kvlcm-onayar)
        inline constexpr const char* LUT = "lut";            // 3B LUT (.cube) — Faz 2b'de arayüze bağlanacak
        inline constexpr const char* SCRIPT = "betik";       // betik (.kvlcm-betik)
        inline constexpr const char* MATERIAL = "materyal";  // düğüm materyali (.kvlcm-materyal)
        inline constexpr const char* BRUSH = "firca";        // fırça ucu (görsel)
        inline constexpr const char* ASSISTANT = "kus";      // kuş yardımcının tanıyacağı istekler (.kvlcm-kus)
        inline constexpr const char* LIGHT_EFFECT = "isik_efekti";   // hazır ışık efekti (.kvlcm-isik)
        inline constexpr const char* PRESENTATION_TEMPLATE = "sunum_sablonu";   // sunum şablonu (.kvlcm-sunum)
    }

    // Eklentilerin getirdiği içerik (kod çalıştırmaz). Manifest satırı:
    //   ICERIK <tür> <yerel kimlik> <paket içi dosya> "Ad" ["Name"]
    struct ContentItem {
        std::string pluginId;
        std::string kind;
        std::string id;               // <eklenti kimliği>/<yerel kimlik>
        std::string nameTr;
        std::string nameEn;
        std::filesystem::path file;

        [[nodiscard]] const std::string& displayName(bool english = Kcore::Locale::english()) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }
    };

    class ContentRegistry {
    public:
        // ICERIK işleyicisini kaydeder (PluginRegistry ilk kullanımda çağırır).
        static void install();

        [[nodiscard]] static std::vector<ContentItem> all();
        [[nodiscard]] static std::vector<ContentItem> ofKind(const std::string& kind);
    };

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_CONTENTREGISTRY_H
