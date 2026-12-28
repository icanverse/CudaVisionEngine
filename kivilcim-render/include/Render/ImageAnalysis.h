#ifndef KIVILCIM_RENDER_RENDER_IMAGEANALYSIS_H
#define KIVILCIM_RENDER_RENDER_IMAGEANALYSIS_H

#include "Render/ImageHistogram.h"

namespace Krender {

    // Görüntünün düzeltme kararlarında kullanılan ölçümleri. Görüntü 16 × 16 karolara bölünür; karo
    // istatistikleri cihazda, yüzdelikleri burada hesaplanır. Kaynak: 3 ya da 4 kanallı float (0-1).
    struct ImageAnalysis {
        int width = 0;
        int height = 0;
        bool valid = false;

        // Parlaklık (Rec.709, 0-1): dağılımın yüzdelikleri, uçlara yapışan pikseller
        float darkest = 0.0f;         // %1
        float shadows = 0.0f;         // %10
        float median = 0.0f;
        float highlights = 0.0f;      // %90
        float brightest = 0.0f;       // %99
        float clippedDark = 0.0f;     // oran, 0-1
        float clippedBright = 0.0f;

        float saturation = 0.0f;      // ortalama HSV doygunluğu (çok koyu pikseller sayılmaz)

        // Renk kayması: griye yakın piksellerin ortalaması. warmth > 0 sarı, < 0 mavi; green > 0 yeşil, < 0 macenta.
        float neutralShare = 0.0f;    // ölçüme giren piksel oranı; küçükse kayma güvenilmez
        float warmth = 0.0f;          // R - B
        float green = 0.0f;           // G - (R + B) / 2

        float noise = 0.0f;           // düz bölgelerde parlaklık gürültüsünün standart sapması
        float sharpness = 0.0f;       // en keskin kenarların bir pikseldeki değişimi / tüm farkı: 1 keskin, küçük = bulanık
        float haze = 0.0f;            // karoların en koyu kanalının ortalaması (sis, düşük kontrast)

        // Yataya / dikeye yakın çizgilerin ortak eğimi (derece, verinin satır sırasında x'ten y'ye doğru artı) ve güveni (0-1)
        float tilt = 0.0f;
        float tiltConfidence = 0.0f;

        [[nodiscard]] float spread() const { return highlights - shadows; }

        // Cihazdaki görüntüyü ölçer. 4 kanalda alfası 0.5'in altındaki pikseller sayılmaz. Hata: exception.
        static ImageAnalysis compute(const float* d_image, int width, int height, int channels);
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_IMAGEANALYSIS_H
