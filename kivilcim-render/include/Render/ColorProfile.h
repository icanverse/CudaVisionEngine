#ifndef KIVILCIM_RENDER_RENDER_COLORPROFILE_H
#define KIVILCIM_RENDER_RENDER_COLORPROFILE_H

#include <array>
#include <string>
#include <vector>

namespace Krender {

    // RGB matris/TRC renk profili (ICC v2/v4 'mntr' / 'scnr' / 'spac', RGB veri uzayı).
    //
    // Profil: kanal başına ton eğrisi (TRC: 'curv' tablo / gama ya da 'para' fonksiyonu) ve
    // D50'ye uyarlanmış ana renklerin XYZ değerleri (rXYZ, gXYZ, bXYZ). sRGB, Display P3,
    // Adobe RGB, ProPhoto ve fotoğraf makinelerinin RGB profilleri bu türdendir. Yalnızca
    // LUT (A2B / mft) içeren profiller (yazıcı, CMYK) desteklenmez: parse() false döner.
    class ColorProfile {
    public:
        enum class CurveKind { GAMMA, TABLE, PARAMETRIC };
        struct Curve {
            CurveKind kind = CurveKind::GAMMA;
            float gamma = 1.0f;
            std::vector<float> table;                 // 0-1
            int functionType = 0;                     // 'para' türü 0-4
            std::array<float, 7> params{};            // g, a, b, c, d, e, f
            [[nodiscard]] float evaluate(float x) const;   // kodlanmış → doğrusal
        };

        std::string name;
        std::array<Curve, 3> curves;
        std::array<float, 9> toXyz{};                 // doğrusal RGB → XYZ (D50), satır düzeni
        std::vector<unsigned char> bytes;             // özgün ya da üretilmiş ICC verisi

        static bool parse(const std::vector<unsigned char>& icc, ColorProfile& profile, std::string& error);

        static ColorProfile srgb();
        static ColorProfile displayP3();
        static ColorProfile adobeRgb();

        // Profil sRGB ile (ana renkler ve eğriler) pratikte aynıysa true: dönüşüm atlanır.
        [[nodiscard]] bool isSrgbEquivalent() const;
        // Profilin ICC verisi (yerleşiklerde üretilir, v2 matris/TRC).
        [[nodiscard]] const std::vector<unsigned char>& iccBytes() const { return bytes; }
    };

    // İki matris/TRC profili arasında dönüşüm (göreli kolorimetrik, D50 PCS).
    // kodlanmış kaynak → TRC → doğrusal → kaynak XYZ → hedef doğrusal → ters TRC → kodlanmış hedef.
    // Değerler 0-1'e sınırlanır. Çözme tablosu kodlanmış değerde eşit aralıklıdır; kodlama (ters eğri)
    // tablosu sqrt(doğrusal) ekseninde örneklenir: siyaha yakın dik eğrilerde (saf gama) hassasiyet korunur.
    class ColorTransform {
    public:
        static constexpr int LUT_SIZE = 4096;

        ColorTransform() = default;
        ColorTransform(const ColorProfile& source, const ColorProfile& destination);

        [[nodiscard]] bool isIdentity() const { return identity; }

        // pixels: kanal sayısı 3 ya da 4 (alfa olduğu gibi kalır).
        void apply(float* pixels, std::size_t pixelCount, int channels) const;

        // GPU için tablolar: kaynak çözme LUT'u (3 × LUT_SIZE), matris (9), hedef kodlama LUT'u (3 × LUT_SIZE,
        // sqrt(doğrusal) ile dizinlenir).
        [[nodiscard]] const std::vector<float>& decodeTable() const { return decode; }
        [[nodiscard]] const std::array<float, 9>& matrix() const { return linearMatrix; }
        [[nodiscard]] const std::vector<float>& encodeTable() const { return encode; }

    private:
        bool identity = true;
        std::vector<float> decode;          // [kanal][LUT_SIZE] kodlanmış → doğrusal
        std::vector<float> encode;          // [kanal][LUT_SIZE] doğrusal → kodlanmış
        std::array<float, 9> linearMatrix{};
    };

    // Renk yönetimi kuralları (tek yerde):
    //   - Çalışma uzayı sRGB'dir. Gömülü profili olan kaynak yüklenirken sRGB'ye çevrilir.
    //   - Dışa aktarmada seçilen çıktı profiline çevrilir ve o profil dosyaya gömülür.
    //   - Ekran: arayüz, monitör profili sRGB değilse görüntüyü GPU'da ekran uzayına çevirir.
    class ColorManagement {
    public:
        enum class OutputProfile { SRGB = 0, DISPLAY_P3 = 1, ADOBE_RGB = 2 };

        // Gömülü profil verildiyse pikselleri çalışma uzayına (sRGB) çevirir. Profil yoksa / sRGB ise
        // dokunmaz. Desteklenmeyen profilde false döner (pikseller sRGB kabul edilir), note açıklama taşır.
        static bool toWorkingSpace(float* pixels, std::size_t pixelCount, int channels,
                                   const std::vector<unsigned char>& icc, std::string& note);

        [[nodiscard]] static ColorProfile output(OutputProfile profile);
        // Çalışma uzayından çıktı profiline çevirir.
        static void toOutput(float* pixels, std::size_t pixelCount, int channels, OutputProfile profile);
        [[nodiscard]] static const char* outputName(OutputProfile profile);
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_COLORPROFILE_H
