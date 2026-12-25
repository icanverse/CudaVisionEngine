#ifndef KIVILCIM_RENDER_RENDER_TONECURVE_H
#define KIVILCIM_RENDER_RENDER_TONECURVE_H

#include <string>
#include <string_view>
#include <vector>

namespace Krender {

    // Eğri parametresinin türü (manifestte EGRI ... ton | renk | duz):
    //   TONE : giriş → çıkış, etkisiz hali köşegen (Eğriler)
    //   HUE  : yatay eksen renk çemberi (0-1 = 0-360°, uçları birleşik), etkisiz hali 0.5 düz çizgi
    //   FLAT : yatay eksen 0-1 (parlaklık, doygunluk), etkisiz hali 0.5 düz çizgi
    enum class CurveKind { TONE, HUE, FLAT };

    struct CurvePoint {
        float x = 0.0f;
        float y = 0.0f;
        bool operator==(const CurvePoint&) const = default;
    };

    // Noktalarla tanımlı eğri. Aralar monoton kübikle doldurulur (Fritsch-Carlson): noktaların arasında
    // taşma olmaz, artan noktalar artan eğri verir. Uç noktaların dışında değer sabittir (HUE'da çember).
    // Metin biçimi (proje dosyası, manifest, ön ayar, betik): "0,0;0.25,0.2;1,1"; okurken boşluk da ayırır.
    class ToneCurve {
    public:
        static constexpr int MAX_POINTS = 32;
        static constexpr int SAMPLES = 1024;          // çekirdeklere geçen tablo
        static constexpr float MIN_GAP = 0.004f;      // iki noktanın en yakın x uzaklığı

        explicit ToneCurve(CurveKind kind = CurveKind::TONE);

        // Boş metin etkisiz eğridir. Hatada false + ileti; eğri etkisiz kalır.
        static bool parse(std::string_view text, CurveKind kind, ToneCurve& out, std::string& error);
        // Varsayılan noktalarsa boş metin (kullanıcının etkisiz yere koyduğu noktalar korunur).
        [[nodiscard]] std::string text() const;

        [[nodiscard]] CurveKind kind() const { return curveKind; }
        [[nodiscard]] const std::vector<CurvePoint>& points() const { return list; }
        [[nodiscard]] bool isNeutral() const;

        [[nodiscard]] float evaluate(float x) const;
        [[nodiscard]] std::vector<float> table(int samples = SAMPLES) const;

        // Düzenleme (noktalar x'e göre sıralı kalır). add: eklenen noktanın sırası; doluysa -1.
        int add(float x, float y);
        void move(int index, float x, float y);       // komşularını geçemez
        void remove(int index);                       // TONE'da en az 2, diğerlerinde en az 1 nokta kalır
        void reset();

    private:
        CurveKind curveKind;
        std::vector<CurvePoint> list;
        std::vector<float> slopes;                    // noktalardaki eğim

        void updateSlopes();
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_TONECURVE_H
