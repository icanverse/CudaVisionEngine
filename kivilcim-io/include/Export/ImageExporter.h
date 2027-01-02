#ifndef KIVILCIM_IO_EXPORT_IMAGEEXPORTER_H
#define KIVILCIM_IO_EXPORT_IMAGEEXPORTER_H

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace Kio {

    // Değerler projelerde saklanır: yeni biçim sona eklenir.
    enum class ExportFormat { PNG = 0, JPEG = 1, BMP = 2, TGA = 3, PDF = 4, PPTX = 5, ODP = 6, TIFF = 7, WEBP = 8 };

    // Birleştirilmiş görüntüyü dosyaya yazar (CPU): PNG, JPEG, WebP, BMP, TGA, TIFF, PDF, PPTX, ODP.
    //
    // Bit derinliği (bitDepth): PNG ve TIFF 8 ya da 16 bit yazılır; 16 bitte yeniden örnekleme ve
    // düzleştirme float'ta yapılır (8 bite hiç inilmez). Diğer biçimler her zaman 8 bittir.
    // iccProfile verilirse PNG (iCCP), TIFF (34675), JPEG (APP2) ve WebP'ye (ICCP) gömülür.
    // WebP: quality ile kayıplı ya da lossless ile kayıpsız; bir kenarı en çok 16383 piksel.
    //
    // Girdi birleştirme tamponudur: float RGBA (0-1), satır 0 ALT kenar. Önce
    // normalize kırpma bölgesi alınır, sonra hedef boyuta alfa ağırlıklı sRGB
    // yeniden örnekleme yapılır (stb_image_resize). Şeffaflık desteklenmeyen
    // formatlarda (veya keepTransparency kapalıyken) beyaz zemine düzleştirilir.
    // PDF: görüntü JPEG (DCTDecode) olarak gömülür; sayfa boyutu dpi'ye göre (72 dpi = 1 piksel 1 punto).
    // PPTX (PowerPoint / Google Slaytlar / Keynote) ve ODP (LibreOffice Impress): slayt boyutu dpi'ye göre
    // (1-56 inç aralığına orantılı sığdırılır). Şeffaflık korunuyorsa PNG, değilse JPEG gömülür.
    // Belge biçimleri çok sayfalı da yazılabilir (DocumentWriter): PDF'te her sayfa kendi boyutundadır;
    // sunumda slayt boyutu ilk sayfadandır, diğer sayfalar slayta oranıyla sığdırılıp ortalanır.
    // Paket sıkıştırmasız ZIP olarak yazılır (içerik zaten sıkıştırılmış görüntüdür).
    class ImageExporter {
    public:
        struct CropRect {
            float left = 0.0f;
            float top = 0.0f;
            float right = 1.0f;
            float bottom = 1.0f;
        };

        // Düzleştirilmiş RGB (0-1) → CMYK mürekkep (0-1), count piksel. Birden çok iş parçacığından çağrılır.
        using InkConverter = std::function<void(const float* rgb, float* cmyk, std::size_t count)>;

        // toInk verilirse TIFF CMYK yazılır (şeffaflık beyaza düzleşir); iccProfile o baskı profili olmalıdır.
        static bool exportImage(const std::vector<float>& rgbaBottomUp, int sourceWidth, int sourceHeight,
                                const CropRect& crop, ExportFormat format, int outputWidth, int outputHeight,
                                int quality, bool keepTransparency, int dpi, const std::string& pathUtf8,
                                std::string& error, int bitDepth = 8,
                                const std::vector<unsigned char>& iccProfile = {}, bool lossless = false,
                                const InkConverter& toInk = {});

        // Çok sayfalı belge (PDF, PPTX, ODP). Her sayfa kendi birleştirmesi, kırpması ve çıktı boyutuyla.
        struct Page {
            const std::vector<float>* rgba = nullptr;   // float RGBA, satır 0 alt kenar
            int width = 0;
            int height = 0;
            CropRect crop;
            int outputWidth = 0;
            int outputHeight = 0;
        };
        [[nodiscard]] static bool isDocumentFormat(ExportFormat format);

        [[nodiscard]] static const char* extension(ExportFormat format);
        // Biçim ICC profili gömebiliyor mu (PNG, JPEG, TIFF, WebP).
        [[nodiscard]] static bool supportsIcc(ExportFormat format);
        // Biçim 16 bit yazabiliyor mu (PNG, TIFF).
        [[nodiscard]] static bool supportsHighBitDepth(ExportFormat format);
        [[nodiscard]] static bool supportsTransparency(ExportFormat format);
    };

    // Sunum seçenekleri (yalnızca PPTX): sesler slayta gömülür ve gösterimde kendiliğinden çalar; müzik ilk
    // slayttan başlar, tüm slaytlarda sürer. Medya nesnesi slaydın dışında durur (görünmez). PowerPoint 2010+.
    struct PresentationOptions {
        struct Clip {
            std::string pathUtf8;       // boş: ses yok
            float volume = 1.0f;
            float seconds = 0.0f;       // süre (zamanlama için; 0: bilinmiyor)
        };
        // Slaydın giriş geçişi. kind: fade, fadeBlack, push, wipe, cover, pull, dissolve, circle, zoom, blinds,
        // checker, split, wedge, wheel (bilinmeyen: fade); boş: geçiş yok.
        struct Transition {
            std::string kind;
            float seconds = 0.7f;
            int direction = 0;          // hareketin yönü: 0 sol, 1 sağ, 2 yukarı, 3 aşağı (push, wipe, cover, pull)
        };
        Clip music;
        bool musicLoop = true;
        std::vector<Clip> pageAudio;    // sayfa sırasıyla
        std::vector<Transition> pageTransitions;   // sayfa sırasıyla
        float autoAdvance = 0.0f;       // saniye; 0: tıklamayla
        bool advanceAfterAudio = false; // otomatik geçişte sayfa sesi bitene kadar bekle
        bool loopShow = false;          // Esc'e kadar döngü
        int slideWidth = 0;             // slayt oranı; 0: ilk sayfa
        int slideHeight = 0;
    };

    // Çok sayfalı belge: sayfalar sırayla eklenir (her biri hemen kodlanır, ham görüntü tutulmaz), finish yazar.
    class DocumentWriter {
    public:
        DocumentWriter(ExportFormat format, int quality, bool keepTransparency, int dpi);
        bool addPage(const ImageExporter::Page& page, std::string& error);
        bool finish(const std::string& pathUtf8, std::string& error);
        void setPresentation(const PresentationOptions& options) { presentation = options; }
        [[nodiscard]] std::size_t pageCount() const { return encoded.size(); }

    private:
        ExportFormat format;
        int quality;
        bool alpha;
        int dpi;
        std::vector<std::vector<unsigned char>> encoded;
        std::vector<int> widths;
        std::vector<int> heights;
        std::vector<bool> png;
        PresentationOptions presentation;
    };

} // namespace Kio

#endif // KIVILCIM_IO_EXPORT_IMAGEEXPORTER_H
