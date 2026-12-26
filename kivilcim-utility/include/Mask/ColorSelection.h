#ifndef KIVILCIM_UTILITY_MASK_COLORSELECTION_H
#define KIVILCIM_UTILITY_MASK_COLORSELECTION_H

#include "Mask/SelectionShape.h"

#include <memory>
#include <vector>

namespace Kutil {

    // Renk karşılaştırma ölçüsü.
    enum class ColorMetric {
        CHANNEL,        // en büyük kanal farkı (sRGB); sihirli değnek
        PERCEPTUAL      // OKLab uzaklığı, parlaklık yarı ağırlıkla (aynı rengin gölgesi de seçilir); renk aralığı
    };

    struct ColorSelectionSettings {
        float tolerance = 0.125f;                       // 0-1
        bool contiguous = true;                         // yalnızca tıklanan yere bağlı alan
        ColorMetric metric = ColorMetric::CHANNEL;
        float softness = 0.5f;                          // toleransın dışında kısmi seçilen pay (toleransın oranı)
    };

    // Rengin alındığı nokta. Ortalama, çevresindeki (2·radius+1)² pikselden alınır.
    struct ColorSeed {
        int x = 0;                      // görüntü pikseli, y aşağı
        int y = 0;
        float color[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        bool operator==(const ColorSeed&) const = default;
    };

    // Renge göre seçim (sihirli değnek ve renk aralığı). Renk farkı GPU'da, bağlı alan CPU'da bulunur.
    // Tolerans içindeki pikseller tam, hemen dışındakiler kısmi seçilir: kenar yumuşatmalı sınırlar tırtıklanmaz.
    class ColorSelection {
    public:
        // rgba: RGBA8, satır 0 alt kenar (GPU).
        [[nodiscard]] static ColorSeed sample(const unsigned char* rgba, int width, int height, int x, int y, int radius);

        // Hiçbir piksel seçilmezse nullptr.
        [[nodiscard]] static std::shared_ptr<const SelectionRaster> select(const unsigned char* rgba, int width, int height,
                                                                           const std::vector<ColorSeed>& seeds,
                                                                           const ColorSelectionSettings& settings);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MASK_COLORSELECTION_H
