#ifndef KIVILCIM_IO_CODEC_WEBPCODEC_H
#define KIVILCIM_IO_CODEC_WEBPCODEC_H

#include "Codec/ImageCodecs.h"

#include <string>
#include <vector>

namespace Kio {

    // WebP okuma ve yazma (libwebp). Biçim 8 bittir, bir kenarı en çok MAX_SIDE pikseldir.
    class WebpCodec {
    public:
        static constexpr int MAX_SIDE = 16383;

        [[nodiscard]] static bool isWebp(const std::vector<unsigned char>& bytes);

        // RGB ya da (saydamlık varsa) RGBA, 8 bit, üst satır önce. Hareketli dosyanın ilk karesi okunur.
        static bool decode(const std::vector<unsigned char>& bytes, RawImage& image, std::string& error);

        // pixels: 8 bit RGB / RGBA (components 3 / 4), üst satır önce. quality: 0-100, kayıpsızda kullanılmaz.
        static std::vector<unsigned char> encode(const std::vector<unsigned char>& pixels, int width, int height, int components,
                                                 int quality, bool lossless, const std::vector<unsigned char>& iccProfile);
    };

} // namespace Kio

#endif // KIVILCIM_IO_CODEC_WEBPCODEC_H
