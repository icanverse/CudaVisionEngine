#ifndef KIVILCIM_IO_PRINT_PRINTER_H
#define KIVILCIM_IO_PRINT_PRINTER_H

#include "Export/ImageExporter.h"
#include "Print/PrintLayout.h"

#include <string>
#include <vector>

namespace Kio {

    struct PrinterInfo {
        std::string name;           // UTF-8
        bool isDefault = false;
        bool asksFile = false;      // dosyaya yazar (ör. Microsoft Print to PDF): çıktı yolu sorulmalı
    };

    // Bir yazıcı ve onun ayarları (kâğıt, tepsi, kalite...). Windows GDI; başka sistemde liste boştur.
    // Renkler sRGB gönderilir, kâğıda uydurmayı sürücü yapar.
    class Printer {
    public:
        static std::vector<PrinterInfo> list();

        explicit Printer(const std::string& nameUtf8 = {});
        ~Printer();
        Printer(const Printer&) = delete;
        Printer& operator=(const Printer&) = delete;

        [[nodiscard]] bool isValid() const { return !settings.empty(); }
        [[nodiscard]] const std::string& getName() const { return name; }

        // Sürücünün kendi ayar penceresi; onaylanırsa true.
        bool openSettings();
        [[nodiscard]] int chosenCopies() const;
        [[nodiscard]] PrintPaper paper(bool landscape) const;

        // Baskı: begin → (beginSheet → draw... → endSheet)... → finish. Hata: false, error() dolu; iş iptal edilir.
        // copiesLeft: sürücünün çoğaltamadığı kopya sayısı; belge o kadar kez yeniden çizilir.
        bool begin(const std::string& title, const std::string& outputUtf8, bool landscape, int copies, int& copiesLeft);
        bool beginSheet();
        bool draw(const std::vector<float>& rgbaBottomUp, int width, int height, const ImageExporter::CropRect& crop, const PrintPlacement& placement);
        bool endSheet();
        bool finish();
        void cancel();
        [[nodiscard]] const std::string& errorText() const { return error; }

    private:
        std::string name;
        std::vector<unsigned char> settings;    // DEVMODEW
        void* device = nullptr;                 // HDC
        std::string error;

        bool fail(const char* text);
    };

} // namespace Kio

#endif // KIVILCIM_IO_PRINT_PRINTER_H
