#ifndef KIVILCIM_IO_IMPORT_IMAGEREADER_H
#define KIVILCIM_IO_IMPORT_IMAGEREADER_H

#include <string>
#include <vector>

namespace Kio {

    // Float görüntü (0-1, kanal sırası RGB(A)). bottomUp ise satır 0 alt kenardır (OpenGL / çalışma alanı düzeni).
    struct FloatImage {
        int width = 0;
        int height = 0;
        int channels = 0;
        int sourceBits = 8;                      // dosyadaki bit derinliği (8 / 16)
        std::vector<float> pixels;
        std::vector<unsigned char> iccProfile;   // gömülü ICC profili (yoksa boş)
    };

    // Kaynak görselleri hassasiyet kaybı olmadan float olarak okur.
    //   PNG 16 bit, TIFF 8/16 bit (Kio::ImageCodecs) tam hassasiyetle; JPEG, BMP, TGA,
    //   GIF ve 8 bit PNG stb_image ile; PSD / PSB'nin birleşik görüntüsü Kio::PsdReader ile; WebP Kio::WebpCodec ile (hareketlinin ilk karesi); HEIC ve AVIF Kio::HeifCodec ile
    //   (Windows'un çözücüsü); RAW (CR2, NEF, ARW, DNG ...) Kio::RawDecoder (LibRaw) ile, 16 bit.
    //   RAW dosyası uzantısından tanınır.
    // Yol UTF-8'dir (Türkçe karakterli yollar Windows'ta da açılır); geçerli UTF-8 değilse sistem kod sayfası
    // (ANSI) kabul edilir. Hata istisna değil false + error ile döner. Gri görüntüler RGB'ye çoğaltılır,
    // alfa yoksa 1 kabul edilir.
    class ImageReader {
    public:
        // channels: 3 (RGB) ya da 4 (RGBA).
        static bool read(const std::string& pathUtf8, int channels, bool bottomUp, FloatImage& image, std::string& error);

        // Bellekteki dosya (ör. PSD'ye gömülü görsel). nameUtf8: uzantısı RAW dosyasını tanıtır.
        static bool readMemory(const std::vector<unsigned char>& bytes, const std::string& nameUtf8, int channels, bool bottomUp,
                               FloatImage& image, std::string& error);

        // Uzun kenarı maxSide'ı aşarsa orantılı küçültür (proxy). Özgün boyut original* ile döner.
        static bool readFitted(const std::string& pathUtf8, int maxSide, int channels, bool bottomUp, FloatImage& image,
                               int& originalWidth, int& originalHeight, std::string& error);

        // Açılamayan dosya için kullanıcının yapabileceği bir şey varsa onu söyler (ör. eksik Windows eklentisi); yoksa boş.
        static std::string helpFor(const std::string& pathUtf8);

        static bool readFile(const std::string& pathUtf8, std::vector<unsigned char>& bytes);

    private:
        static bool readFittedInternal(const std::string& pathUtf8, int maxSide, int channels, bool bottomUp, FloatImage& image,
                                       int& originalWidth, int& originalHeight, std::string& error);
        static bool readInternal(const std::string& pathUtf8, int channels, bool bottomUp, bool halfSizeRaw, FloatImage& image,
                                 int& rawFullWidth, int& rawFullHeight, std::string& error);
        static bool decodeBytes(const std::vector<unsigned char>& bytes, const std::string& nameUtf8, int channels, bool bottomUp,
                                bool halfSizeRaw, FloatImage& image, int& rawFullWidth, int& rawFullHeight, std::string& error);
    };

} // namespace Kio

#endif // KIVILCIM_IO_IMPORT_IMAGEREADER_H
