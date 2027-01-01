#ifndef KIVILCIM_UTILITY_MERGE_IMAGEALIGNER_H
#define KIVILCIM_UTILITY_MERGE_IMAGEALIGNER_H

#include <vector>

namespace Kutil {

    // Benzerlik dönüşümü (ölçek + döndürme + kayma): hedef noktası → kaynak noktası. Noktalar görüntünün ortasına göre ve
    // uzun kenarın oranıdır; bu yüzden küçük kopyada bulunan dönüşüm tam boyutta da geçerlidir.
    struct Similarity {
        float a = 1.0f;     // ölçek * cos
        float b = 0.0f;     // ölçek * sin
        float x = 0.0f;
        float y = 0.0f;

        // Önce bu, sonra next: p → next(this(p)).
        [[nodiscard]] Similarity then(const Similarity& next) const;
    };

    // Art arda çekilmiş iki kareyi hizalar: kaba aramadan başlayıp piramidin her katında parlaklık farkını en aza indirir
    // (pozlama farkı ve aykırı pikseller hesaba katılır). Farklı yerleri net olan kareler de hizalanır. CPU'da çalışır.
    class ImageAligner {
    public:
        static constexpr int WORKING_SIDE = 1024;     // önerilen gri kopyanın uzun kenarı

        struct Result {
            Similarity transform;       // hedef (reference) → kaynak (moved)
            float gain = 1.0f;          // kaynağın parlaklığı bununla çarpılınca hedefe uyar
            float similarity = 0.0f;    // hizalandıktan sonraki benzerlik (korelasyon, 0-1)
            bool reliable = false;
        };

        // Aynı boyutta iki gri görüntü (0-1).
        static Result align(const std::vector<float>& reference, const std::vector<float>& moved, int width, int height);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MERGE_IMAGEALIGNER_H
