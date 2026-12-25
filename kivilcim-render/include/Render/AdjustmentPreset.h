#ifndef KIVILCIM_RENDER_RENDER_ADJUSTMENTPRESET_H
#define KIVILCIM_RENDER_RENDER_ADJUSTMENTPRESET_H

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace Krender {

    // Ön ayarın bir adımı: ayar kimliği ve parametre değerleri (anahtar → değer).
    struct PresetAdjustment {
        struct Value {
            std::string key;
            float number = 0.0f;
            std::string text;       // eğri, renk ya da LUT parametresi
        };
        std::string id;
        std::vector<Value> values;
    };

    // Ayar ön ayarı (.kvlcm-onayar, içerik paketlerinin "on_ayar" içeriği):
    //
    //   KVLCM_ONAYAR 1
    //   AD "Sıcak ton" "Warm tone"                      # isteğe bağlı
    //   AYAR ayar.renk_dengesi sicaklik=30 ton=4
    //   AYAR ayar.ton_doygunluk doygunluk=1.1
    //   AYAR kivilcim.renk/egriler rgb=0,0;0.25,0.2;0.75,0.82;1,1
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
