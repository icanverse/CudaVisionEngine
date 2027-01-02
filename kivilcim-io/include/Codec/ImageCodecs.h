#ifndef KIVILCIM_IO_CODEC_IMAGECODECS_H
#define KIVILCIM_IO_CODEC_IMAGECODECS_H

#include <cstdint>
#include <string>
#include <vector>

namespace Kio {

    // Çözülmüş görüntü: örnekler üst satır önce, kanal sırası RGB(A).
    // bitsPerSample 8 ise samples8, 16 ise samples16 doludur.
    struct RawImage {
        int width = 0;
        int height = 0;
        int channels = 0;                 // 1 (gri), 2 (gri + alfa), 3 (RGB), 4 (RGBA)
        int bitsPerSample = 8;
        bool isCmyk = false;              // channels 4: mürekkep (0 yok, en büyük değer tam); yalnızca TIFF yazımı
        std::vector<std::uint8_t> samples8;
        std::vector<std::uint16_t> samples16;
        std::vector<unsigned char> iccProfile;   // gömülü ICC profili (yoksa boş)
    };

    // Kütüphanesiz kodekler (sıkıştırma stb'nin zlib'iyle).
    //
    // TIFF okuma: tek görüntü (ilk IFD), şeritli (strip) ya da döşemeli (tile), sıkıştırmasız /
    // PackBits / LZW / Deflate, tahmin edici 1-2, 8 ya da 16 bit, gri / gri+alfa / RGB / RGBA (chunky),
    // ICC (etiket 34675). Desteklenmeyenler (CMYK, float, palet, planar, JPEG sıkıştırma) hata verir.
    // TIFF yazma: tek şerit, Deflate + tahmin edici 2, 8 ya da 16 bit, RGB, RGBA ya da CMYK, çözünürlük ve ICC.
    // PNG yazma (16 bit): stb_image_write yalnızca 8 bit yazdığından; filtre 0/1 satır başına seçilir.
    class ImageCodecs {
    public:
        static bool decodeTiff(const std::vector<unsigned char>& bytes, RawImage& image, std::string& error);
        static bool isTiff(const std::vector<unsigned char>& bytes);

        // samples: üst satır önce; bits 8 → uint8, 16 → uint16 (verinin türüne göre biri kullanılır).
        static std::vector<unsigned char> encodeTiff(const RawImage& image, int dpi);
        static std::vector<unsigned char> encodePng16(const RawImage& image, int dpi);

        // PNG / JPEG içindeki gömülü ICC profili (yoksa boş).
        static std::vector<unsigned char> extractIcc(const std::vector<unsigned char>& bytes);
    };

} // namespace Kio

#endif // KIVILCIM_IO_CODEC_IMAGECODECS_H
