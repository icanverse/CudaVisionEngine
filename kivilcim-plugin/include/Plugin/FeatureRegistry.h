#ifndef KIVILCIM_PLUGIN_PLUGIN_FEATUREREGISTRY_H
#define KIVILCIM_PLUGIN_PLUGIN_FEATUREREGISTRY_H

#include <string>
#include <vector>

namespace Kplugin {

    // Uygulamanın içinde hazır duran ama ancak bir eklenti kuruluyken görünen özellikler.
    namespace Features {
        inline constexpr const char* PRESENTATION = "sunum";   // F5 gösterimi, müzik ve sayfa sesleri, Sunum ayarları, geçişler
        inline constexpr const char* MERGE = "birlestirme";    // odak birleştirme
    }

    struct FeatureItem {
        std::string pluginId;
        std::string feature;
    };

    // Manifest satırı: OZELLIK <ad>. Bilinmeyen ad eklentiyi hatalı yapar (daha yeni bir sürüm için yazılmış olabilir).
    class FeatureRegistry {
    public:
        // OZELLIK işleyicisini kaydeder (PluginRegistry ilk kullanımda çağırır).
        static void install();

        // Etkin bir eklenti bu özelliği açtı mı. Kilit almaz: arayüz her karede çok kez sorar.
        [[nodiscard]] static bool enabled(const char* feature);
        [[nodiscard]] static std::vector<FeatureItem> all();
        // Özelliğin kullanıcıya görünen adı; bilinmiyorsa boş.
        [[nodiscard]] static const char* displayName(const std::string& feature);
    };

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_FEATUREREGISTRY_H
