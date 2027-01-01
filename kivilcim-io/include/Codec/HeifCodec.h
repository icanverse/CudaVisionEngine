#ifndef KIVILCIM_IO_CODEC_HEIFCODEC_H
#define KIVILCIM_IO_CODEC_HEIFCODEC_H

#include "Codec/ImageCodecs.h"

#include <string>
#include <vector>

namespace Kio {

    // HEIC ve AVIF okuma. Çözmeyi işletim sistemi yapar (Windows Imaging Component): HEVC patentli olduğu için
    // programla çözücü dağıtılmaz. Windows'un eklentisi kurulu değilse hata metni hangisinin gerektiğini söyler.
    // Başka sistemlerde false döner.
    class HeifCodec {
    public:
        [[nodiscard]] static bool isHeif(const std::vector<unsigned char>& bytes);
        [[nodiscard]] static bool isAvif(const std::vector<unsigned char>& bytes);

        // RGBA, 8 bit; kaynak daha derinse 16 bit. Üst satır önce, dosyadaki döndürme uygulanmış. İlk görüntü okunur.
        static bool decode(const std::vector<unsigned char>& bytes, RawImage& image, std::string& error, bool* codecMissing = nullptr);
    };

} // namespace Kio

#endif // KIVILCIM_IO_CODEC_HEIFCODEC_H
