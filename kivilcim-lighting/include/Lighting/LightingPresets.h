#ifndef KIVILCIM_LIGHTING_LIGHTING_LIGHTINGPRESETS_H
#define KIVILCIM_LIGHTING_LIGHTING_LIGHTINGPRESETS_H

#include "Lighting/LightTypes.h"

#include <string_view>
#include <vector>

namespace Klight {

    // Sanal ışığın hazır düzenleri: ışıklar, ortam ve gölge birlikte. Kabartma ve yüzey yumuşatma fotoğrafa
    // bağlıdır, hazır ayar onlara dokunmaz.
    struct LightingPreset {
        const char* id;         // kalıcı: kuş kataloğundaki SECENEK adıyla aynı
        const char* name;       // Türkçe; arayüz çevirir
        LightingSettings settings;
    };

    class LightingPresets {
    public:
        [[nodiscard]] static const std::vector<LightingPreset>& all();
        [[nodiscard]] static const LightingPreset* find(std::string_view id);
        // Işıkları, ortamı ve gölgeyi değiştirir; kabartma ve yüzey yumuşatma target'taki gibi kalır.
        static void apply(const LightingPreset& preset, LightingSettings& target);
    };

} // namespace Klight

#endif // KIVILCIM_LIGHTING_LIGHTING_LIGHTINGPRESETS_H
