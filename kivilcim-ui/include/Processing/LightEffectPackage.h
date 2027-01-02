#ifndef KIVILCIM_UI_PROCESSING_LIGHTEFFECTPACKAGE_H
#define KIVILCIM_UI_PROCESSING_LIGHTEFFECTPACKAGE_H

#include "Data/LayerData.h"

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace Kui {

    // Hazır ışık efekti (.kvlcm-isik, içerik paketlerinin "isik_efekti" içeriği). Bir katman grubu tarif eder:
    //
    //   KVLCM_ISIK 1
    //   RENK "#ff1f33" ["#12d3ff"]                              # varsayılan ana renk ve (varsa) ikinci renk
    //   KATMAN <alan> "Ad" "Name" [yumusaklik=0.01]             # alttan üste
    //     AYAR <ayar kimliği> anahtar=değer ...
    //     STIL <stil> renk=renk1 guc=1.2*guc boy=0.03 ...
    //
    // alan: tum (her yer), ozne, disari (öznenin dışı), cizgi (seçili çizgi katmanı, yoksa öznenin kenarı).
    // Sayı: "a", "b*guc" ya da "a+b*guc"; guc panelin güç kaydırıcısıdır. boy, uzaklik ve yumusaklik belge genişliğinin payıdır.
    // Renk: renk1, renk2 ya da tırnak içinde "renk=#rrggbb" (tırnaksız # yorumdur).
    // stil: golge, ic_golge, isima, ic_isima, kontur, renk_kaplama, kabartma, neon, kenar_isigi;
    //       anahtarları renk, renk2, guc, boy, uzaklik, aci, miktar, bicim.
    struct LightEffectPackage {
        enum class Area { ALL, SUBJECT, OUTSIDE, LINE };
        struct Value {
            float base = 0.0f;
            float factor = 0.0f;            // güçle çarpılan pay
            int color = 0;                  // 1 / 2: panelin renkleri
            std::string text;               // sabit renk ya da eğri
        };
        using Settings = std::vector<std::pair<std::string, Value>>;
        struct Member {
            Area area = Area::ALL;
            std::string nameTr, nameEn;
            float softness = 0.0f;
            std::vector<std::pair<std::string, Settings>> adjustments;
            std::vector<std::pair<Kutil::StyleKind, Settings>> styles;
        };

        float color[3] = {1.0f, 0.13f, 0.19f};
        float color2[3] = {0.05f, 0.8f, 1.0f};
        bool secondColor = false;
        std::vector<Member> members;

        [[nodiscard]] bool needsSubject() const;

        static bool load(const std::filesystem::path& file, LightEffectPackage& out, std::string& error);
        static bool parse(const std::string& text, LightEffectPackage& out, std::string& error);

        // Üyenin ayarlarını ve stillerini panelin renkleri ve gücüyle katmana yazar. Kurulu olmayan eklentinin ayarı atlanır.
        static void apply(const Member& member, const Kdata::LightEffectTag& tag, float projectWidth, Kdata::Layer& layer);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_LIGHTEFFECTPACKAGE_H
