#ifndef KIVILCIM_ASSISTANT_ASSISTANT_WISHPLANNER_H
#define KIVILCIM_ASSISTANT_ASSISTANT_WISHPLANNER_H

#include "Assistant/FeatureCatalog.h"
#include "Assistant/WishParser.h"
#include "Render/AdjustmentPreset.h"
#include "Render/ImageAnalysis.h"

#include <string>
#include <vector>

namespace Kassist {

    // Anlaşılmış isteklerin yapılacak işe dönmüş hâli.
    struct Plan {
        enum class Result {
            APPLIED,        // steps içinde ayarı var
            OPENED,         // araç ya da ayar açılır, kullanıcı sürdürür
            NOT_NEEDED,     // ölçüm düzeltilecek bir şey bulmadı
            UNAVAILABLE,    // eklentisi yok ya da kapalı
            UNSUPPORTED     // program bunu yapamaz
        };
        struct Outcome {
            Wish wish;
            Result result = Result::APPLIED;
        };
        struct Step {
            Krender::PresetAdjustment adjustment;
            bool geometric = false;     // görüntünün biçimini değiştirir: seçimle maskelenmez
            bool scalable = true;       // "biraz daha" / "daha az" anlamlı
        };
        std::vector<Step> steps;            // katmana eklenecek ayarlar, sırayla
        std::string openAdjustment;         // etkisiz değerleriyle açılacak ayar
        std::string tool;                   // "kirp", "metin", "iyilestir", "isik", "gecis"
        std::string toolOption;             // "isik": hazır ayarın kimliği (Klight::LightingPresets); "gecis": hazır grafiğin adı; ya da boş
        float toolSpeed = 1.0f;             // "gecis": istenen hız (1 olağan)
        std::string toolColor;              // "gecis": cümledeki renk ("#rrggbb"); yoksa boş
        std::vector<Outcome> outcomes;      // her istek için bir tane

        [[nodiscard]] bool has(Result result) const;
    };

    class WishPlanner {
    public:
        // İstekler sorusuz (certain) olmalıdır. analysis: ayarların ekleneceği görüntünün şimdiki ölçümü.
        [[nodiscard]] static Plan plan(const std::vector<Wish>& wishes, const FeatureCatalog& catalog, const Krender::ImageAnalysis& analysis);

        // Ölçümün gösterdiği kusurlar için istekler, önem sırasıyla (kusur yoksa boş).
        [[nodiscard]] static std::vector<Wish> suggest(const Krender::ImageAnalysis& analysis);
    };

} // namespace Kassist

#endif // KIVILCIM_ASSISTANT_ASSISTANT_WISHPLANNER_H
