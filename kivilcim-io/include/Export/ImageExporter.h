#ifndef KIVILCIM_IO_EXPORT_IMAGEEXPORTER_H
#define KIVILCIM_IO_EXPORT_IMAGEEXPORTER_H

#include <string>
#include <vector>

namespace Kio {

    // Değerler projelerde saklanır: yeni biçim sona eklenir.
    enum class ExportFormat { PNG = 0, JPEG = 1, BMP = 2, TGA = 3, PDF = 4, PPTX = 5, ODP = 6, TIFF = 7 };

    // Birleştirilmiş görüntüyü dosyaya yazar (CPU): PNG, JPEG, BMP, TGA, TIFF, PDF, PPTX, ODP.
    //
    // Bit derinliği (bitDepth): PNG ve TIFF 8 ya da 16 bit yazılır; 16 bitte yeniden örnekleme ve
    // düzleştirme float'ta yapılır (8 bite hiç inilmez). Diğer biçimler her zaman 8 bittir.
    // iccProfile verilirse PNG (iCCP), TIFF (34675) ve JPEG'e (APP2) gömülür.
    //
    // Girdi birleştirme tamponudur: float RGBA (0-1), satır 0 ALT kenar. Önce
    // normalize kırpma bölgesi alınır, sonra hedef boyuta alfa ağırlıklı sRGB
    // yeniden örnekleme yapılır (stb_image_resize). Şeffaflık desteklenmeyen
    // formatlarda (veya keepTransparency kapalıyken) beyaz zemine düzleştirilir.
    // PDF: tek sayfa, görüntü JPEG (DCTDecode) olarak gömülür; sayfa boyutu
    // dpi'ye göre (72 dpi = 1 piksel 1 punto).
    // PPTX (PowerPoint / Google Slaytlar / Keynote) ve ODP (LibreOffice Impress):
    // görüntüyü kaplayan tek slaytlık sunum; slayt boyutu dpi'ye göre (1-56 inç
    // aralığına orantılı sığdırılır). Şeffaflık korunuyorsa PNG, değilse JPEG gömülür.
    // Paket sıkıştırmasız ZIP olarak yazılır (içerik zaten sıkıştırılmış görüntüdür).
    class ImageExporter {
    public:
        struct CropRect {
            float left = 0.0f;
            float top = 0.0f;
            float right = 1.0f;
            float bottom = 1.0f;
        };

        static bool exportImage(const std::vector<float>& rgbaBottomUp, int sourceWidth, int sourceHeight,
                                const CropRect& crop, ExportFormat format, int outputWidth, int outputHeight,
                                int quality, bool keepTransparency, int dpi, const std::string& pathUtf8,
                                std::string& error, int bitDepth = 8,
                                const std::vector<unsigned char>& iccProfile = {});

        [[nodiscard]] static const char* extension(ExportFormat format);
        // Biçim ICC profili gömebiliyor mu (PNG, JPEG, TIFF).
        [[nodiscard]] static bool supportsIcc(ExportFormat format);
        // Biçim 16 bit yazabiliyor mu (PNG, TIFF).
        [[nodiscard]] static bool supportsHighBitDepth(ExportFormat format);
        [[nodiscard]] static bool supportsTransparency(ExportFormat format);
    };

} // namespace Kio

#endif // KIVILCIM_IO_EXPORT_IMAGEEXPORTER_H
