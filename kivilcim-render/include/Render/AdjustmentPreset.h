#ifndef KIVILCIM_RENDER_RENDER_ADJUSTMENTPRESET_H
#define KIVILCIM_RENDER_RENDER_ADJUSTMENTPRESET_H

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace Krender {

    // Ön ayarın bir adımı: ayar kimliği ve parametre değerleri (anahtar → değer).
    struct PresetAdjustment {
        std::string id;
        std::vector<std::pair<std::string, float>> values;
    };

    // Ayar ön ayarı (.kvlcm-onayar, içerik paketlerinin "on_ayar" içeriği):
    //
    //   KVLCM_ONAYAR 1
    //   AD "Sıcak ton" "Warm tone"                      # isteğe bağlı
    //   AYAR ayar.renk_dengesi sicaklik=30 ton=4
    //   AYAR ayar.ton_doygunluk doygunluk=1.1
    //
    // Kayıtlı olmayan ayar (eksik eklenti) okumayı bozmaz; uygulayan taraf atlar.
    // Bilinen ayarın bilinmeyen anahtarı hatadır.
    struct AdjustmentPreset {
        std::string nameTr;
        std::string nameEn;
        std::vector<PresetAdjustment> adjustments;

        static bool load(const std::filesystem::path& file, AdjustmentPreset& out, std::string& error);
        static bool parse(const std::string& text, AdjustmentPreset& out, std::string& error);
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_ADJUSTMENTPRESET_H
