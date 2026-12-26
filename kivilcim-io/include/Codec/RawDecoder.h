#ifndef KIVILCIM_IO_CODEC_RAWDECODER_H
#define KIVILCIM_IO_CODEC_RAWDECODER_H

#include "Codec/ImageCodecs.h"
#include "Import/PhotoInfo.h"

#include <string>
#include <vector>

namespace Kio {

    // Fotoğraf makinesi RAW dosyaları (LibRaw; KIVILCIM_RAW kapalı derlemede supported() false).
    //
    // Geliştirme ayarları (sabit, şimdilik arayüzde seçilmez):
    //   makinenin beyaz dengesi, AHD demozaik, 16 bit çıktı, sRGB (çalışma uzayı; ICC verilmez),
    //   dcraw tarzı otomatik parlaklık, EXIF yönüne göre döndürme.
    // RawImage 3 kanal, 16 bit, üst satır önce döner.
    class RawDecoder {
    public:
        [[nodiscard]] static bool supported();

        // Uzantı (".nef" gibi, büyük/küçük harf fark etmez) RAW mı.
        [[nodiscard]] static bool isRawExtension(const std::string& extension);
        [[nodiscard]] static bool isRawPath(const std::string& pathUtf8);
        [[nodiscard]] static const std::vector<std::string>& extensions();

        // halfSize: demozaik yerine 2x2 bloklar (yarım boyut, ~4 kat hızlı; küçük resim / proxy için).
        // fullWidth / fullHeight: döndürme sonrası tam boyut (halfSize'da da tam boyut).
        static bool decode(const std::vector<unsigned char>& bytes, bool halfSize, RawImage& image,
                           int& fullWidth, int& fullHeight, std::string& error);

        // Makine, lens, odak uzaklığı, diyafram (görüntü çözülmez).
        static bool readInfo(const std::vector<unsigned char>& bytes, PhotoInfo& info);

        [[nodiscard]] static std::string version();
    };

} // namespace Kio

#endif // KIVILCIM_IO_CODEC_RAWDECODER_H
