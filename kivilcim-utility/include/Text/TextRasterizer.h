#ifndef KIVILCIM_UTILITY_TEXT_TEXTRASTERIZER_H
#define KIVILCIM_UTILITY_TEXT_TEXTRASTERIZER_H

#include "Text/TextStyle.h"

#include <memory>
#include <string>
#include <vector>

namespace Kutil {

    // Metin katmanını RGBA8 tampona çizer (CPU, stb_truetype).
    //
    // Font ailesi FontCatalog'dan seçilir (boş: gömülü Inter); ailenin kalın /
    // italik yüzü yoksa italik eğmeyle, kalın yatay kalınlaştırmayla üretilir.
    // Satırlar "\n" ile ayrılır, hizalama çapa noktasına göredir.
    //
    // Katmanlar alttan üste: gölge (dolgu + kontur siluetinin kaydırılıp
    // bulanıklaştırılmış hali), dış çizgi (siluetin Öklid uzaklık dönüşümüyle
    // genişletilmesi), dolgu (glifler + alt / üst çizgi). Tampon satır 0 alt kenar
    // düzenindedir (katman tamponlarıyla aynı).
    class TextRasterizer {
    public:
        TextRasterizer();
        ~TextRasterizer();

        TextRasterizer(const TextRasterizer&) = delete;
        TextRasterizer& operator=(const TextRasterizer&) = delete;

        // text: UTF-8. x / y: normalize çapa (hizalamaya göre sol / orta / sağ kenar; y ilk satırın
        // üstü). boxWidth > 0: kutu metni (normalize genişlik, x sol kenar, satırlar sarılır).
        // projectToBuffer: proje pikselinden tampon pikseline ölçek (font boyutu proje pikselidir).
        bool render(const std::string& text, float x, float y, float boxWidth, const TextStyle& style,
                    int width, int height, float projectToBuffer,
                    std::vector<unsigned char>& rgba, TextLayout& layout);

        // Yalnızca yerleşim (çizim yok): kutu, satırlar ve imleç yerleri. Font yüklenemezse false.
        bool measure(const std::string& text, float x, float y, float boxWidth, const TextStyle& style,
                     int width, int height, float projectToBuffer, TextLayout& layout);

        // Biçimin yüzü metnin bütün harflerini içeriyor mu (boşluk sayılmaz)?
        bool covers(const std::string& text, const TextStyle& style);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TEXT_TEXTRASTERIZER_H
