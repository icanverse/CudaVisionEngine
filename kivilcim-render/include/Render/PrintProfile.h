#ifndef KIVILCIM_RENDER_RENDER_PRINTPROFILE_H
#define KIVILCIM_RENDER_RENDER_PRINTPROFILE_H

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace Krender {

    // CMYK baskı profili (ICC v2/v4, çok boyutlu tablolar: mft1, mft2, mAB, mBA; PCS Lab). RGB profilleri ColorProfile'dadır.
    // Dönüşüm göreli kolorimetrik + siyah nokta eşleme: görüntünün siyahı baskının en koyusuna oturur, gölgeler kapanmaz.
    class PrintProfile {
    public:
        std::string name;

        static bool parse(const std::vector<unsigned char>& icc, PrintProfile& profile, std::string& error);

        // Lab (D50, göreli) ↔ mürekkep (0-1; 1: tam mürekkep)
        [[nodiscard]] std::array<float, 4> toInk(const std::array<float, 3>& lab) const;
        [[nodiscard]] std::array<float, 3> toLab(const std::array<float, 4>& ink) const;

        [[nodiscard]] const std::array<float, 3>& getPaper() const { return paper; }    // kâğıdın XYZ'si
        [[nodiscard]] float getBlack() const { return black; }                          // en koyu siyahın Y'si (göreli)
        [[nodiscard]] const std::vector<unsigned char>& iccBytes() const { return bytes; }

        // Art arda uygulanan adımlar: eğriler, matris ya da çok boyutlu tablo.
        struct Stage {
            enum class Kind { CURVES, MATRIX, GRID } kind = Kind::CURVES;
            int inputs = 0, outputs = 0;
            std::vector<std::vector<float>> curves;     // kanal başına, 0-1
            std::array<float, 12> matrix{};             // 3x3 + öteleme
            std::vector<int> points;                    // girdi başına ızgara
            std::vector<float> grid;                    // son girdi en hızlı değişir
        };
        struct Table {
            std::vector<Stage> stages;
            bool legacyLab = false;                     // v2 16 bit Lab kodlaması
        };

    private:
        Table inkToLab, labToInk;
        std::array<float, 3> paper{0.9642f, 1.0f, 0.8249f};
        float black = 0.0f;
        std::array<float, 3> unprinted{1.0f, 1.0f, 1.0f};   // boş kâğıdı tam beyaza getiren çarpan (bazı profillerde hafif renkli)
        std::vector<unsigned char> bytes;
    };

    // Ekrandaki baskı önizlemesi için sRGB → sRGB tablosu (SIZE³ x 4; kırmızı en hızlı değişir). 4. kanal: rengin baskıda
    // ne kadar değiştiği (CIE76 renk farkı).
    class PrintProof {
    public:
        static constexpr int SIZE = 33;
        // paperColor: kâğıdın rengi ve mürekkebin gerçek siyahı da gösterilir (kapalıyken beyaz beyaz, siyah siyah kalır).
        static std::vector<float> table(const PrintProfile& profile, bool paperColor);
    };

    // sRGB → CMYK (dosyaya yazmak için). Kurulduktan sonra iş parçacıklarından çağrılabilir.
    class InkTransform {
    public:
        explicit InkTransform(const PrintProfile& profile);
        void apply(const float* rgb, float* cmyk, std::size_t count) const;

    private:
        static constexpr int SIZE = 49;
        std::vector<float> table;
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_PRINTPROFILE_H
