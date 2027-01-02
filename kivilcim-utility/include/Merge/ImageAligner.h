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

        struct Options {
            const Similarity* start = nullptr;  // verilirse kaba arama yapılmaz
            float overlap = 0.3f;               // karelerin en az bu kadarı örtüşmeli
            float reliable = 0.6f;              // güvenilir sayılan en düşük benzerlik
        };

        // Aynı boyutta iki gri görüntü (0-1).
        static Result align(const std::vector<float>& reference, const std::vector<float>& moved, int width, int height, const Options& options);
        static Result align(const std::vector<float>& reference, const std::vector<float>& moved, int width, int height) {
            return align(reference, moved, width, height, Options{});
        }

        // Küçük gri kopya (alan ortalaması).
        static std::vector<float> grayCopy(const std::vector<float>& rgb, int width, int height, int targetWidth, int targetHeight);
        // Çevresine göre parlaklık (ortası 0,5): pozlamadan ve geniş ton geçişlerinden bağımsız hizalama için. Böyle
        // görüntülerde rastgele yerleşimin benzerliği 0'a yakındır.
        static std::vector<float> localContrast(const std::vector<float>& gray, int width, int height);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MERGE_IMAGEALIGNER_H
