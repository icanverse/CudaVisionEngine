#ifndef KIVILCIM_RENDER_RENDER_ADJUSTMENTADVISOR_H
#define KIVILCIM_RENDER_RENDER_ADJUSTMENTADVISOR_H

#include "Render/ImageAnalysis.h"

#include <optional>
#include <string>
#include <vector>

namespace Krender {

    // İstenen değişikliğin miktarını görüntünün ölçümlerinden çıkarır (kuş yardımcı). Hangi özelliğin
    // istendiğini ve yönünü çağıran belirler; burada yalnızca ayar değerleri hesaplanır.
    struct AdjustmentAdvisor {
        enum class Wish {
            EXPOSURE, CONTRAST, SATURATION, WARMTH, TINT, SHADOWS, HIGHLIGHTS, SHARPNESS, BLUR, NOISE, STRAIGHTEN,
            AUTOMATIC   // ölçümlerin gerçekten gerektirdiği düzeltmeler
        };
        // Yeni eklenecek ayarın bir parametresi; aynı ayarın değerleri art arda gelir.
        struct Value {
            std::string adjustment;   // AdjustmentIds
            std::string parameter;
            float value = 0.0f;
        };

        // direction: +1 artır (aydınlat, ısıt, yeşili azalt, gölgeleri aç), -1 azalt.
        // strength: 1 orta, 0.5 "biraz", 1.6 "çok". Ölçüm bir şey gerektirmiyorsa ya da güvenilmezse
        // (STRAIGHTEN'da belirgin çizgi yok, AUTOMATIC'te kusur yok) boş döner.
        [[nodiscard]] static std::vector<Value> advise(const ImageAnalysis& analysis, Wish wish, int direction, float strength);

        // "pozlama", "kontrast" ... (küçük harf, Türkçe karaktersiz)
        [[nodiscard]] static std::optional<Wish> parse(const std::string& name);
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_ADJUSTMENTADVISOR_H
