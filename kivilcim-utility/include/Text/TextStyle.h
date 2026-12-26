#ifndef KIVILCIM_UTILITY_TEXT_TEXTSTYLE_H
#define KIVILCIM_UTILITY_TEXT_TEXTSTYLE_H

#include <cstddef>
#include <string>
#include <vector>

namespace Kutil {

    enum class TextAlignment { LEFT, CENTER, RIGHT };

    // Metnin biçimi: Metin Bar / Özellikler paneli, metin katmanı ve betik aynı yapıyı paylaşır.
    // Uzunluklar proje pikselidir; aralıklar font boyutuna oranlıdır.
    struct TextStyle {
        std::string fontFamily;             // boş: varsayılan (gömülü Inter)
        int fontSize = 24;
        float color[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        TextAlignment alignment = TextAlignment::LEFT;
        bool isBold = false;
        bool isItalic = false;
        bool isUnderline = false;
        bool isStrikethrough = false;

        float letterSpacing = 0.0f;         // harfler arası ek boşluk (font boyutunun oranı)
        float lineSpacing = 1.0f;           // satır yüksekliği çarpanı

        bool hasOutline = false;            // dış çizgi (kontur)
        float outlineWidth = 2.0f;
        float outlineColor[4] = {0.0f, 0.0f, 0.0f, 1.0f};

        bool hasShadow = false;
        float shadowOffsetX = 3.0f;         // sağa
        float shadowOffsetY = 3.0f;         // aşağı
        float shadowBlur = 4.0f;
        float shadowColor[4] = {0.0f, 0.0f, 0.0f, 0.6f};

        bool operator==(const TextStyle&) const = default;
    };

    // Yerleşmiş satır. İmleç yerleri satırın her harfinin önü ve son harfin ardıdır (en az bir tane); sarılan satırın
    // sonunda çizilmeyen boşluklar da yer tutar, böylece metindeki her harf sınırının bir yeri olur.
    struct TextLine {
        float top = 0.0f;
        float height = 0.0f;                // satırın doğal yüksekliği (satır aralığı çarpanı girmez)
        std::vector<float> carets;          // yatay konum (tampon pikseli)
        std::vector<std::size_t> offsets;   // aynı yerlerin UTF-8 metindeki bayt konumu
    };

    // Metnin tampondaki yerleşimi (tampon pikseli, sol üst köşe, y aşağı).
    struct TextLayout {
        float left = 0.0f;
        float top = 0.0f;
        float width = 0.0f;
        float height = 0.0f;
        std::vector<TextLine> lines;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TEXT_TEXTSTYLE_H
