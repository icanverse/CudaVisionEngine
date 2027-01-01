#ifndef KIVILCIM_IO_PRINT_PRINTLAYOUT_H
#define KIVILCIM_IO_PRINT_PRINTLAYOUT_H

namespace Kio {

    // Kâğıt ve yazıcının basabildiği alan (mm, sol üst köşeden).
    struct PrintPaper {
        float width = 210.0f, height = 297.0f;
        float left = 0.0f, top = 0.0f, right = 210.0f, bottom = 297.0f;
        float dpi = 300.0f;
    };

    enum class PrintFit { CONTAIN = 0, COVER = 1, ACTUAL = 2 };            // sığdır, doldur, gerçek boyut
    enum class PrintOrientation { AUTO = 0, PORTRAIT = 1, LANDSCAPE = 2 };

    struct PrintSettings {
        PrintFit fit = PrintFit::CONTAIN;
        PrintOrientation orientation = PrintOrientation::AUTO;
        int perSheet = 1;
        float margin = 10.0f;       // mm
        int copies = 1;
    };

    // Görüntülerin kâğıttaki yeri. Yazıcıdan ve arayüzden bağımsızdır; önizleme ile baskı aynı hesabı kullanır.
    struct PrintSheet {
        bool landscape = false;
        int columns = 1, rows = 1;
        PrintPaper paper;           // seçilen yöndeki kâğıt
        float left = 0.0f, top = 0.0f, cellWidth = 0.0f, cellHeight = 0.0f;
    };

    struct PrintPlacement {
        float x = 0.0f, y = 0.0f, width = 0.0f, height = 0.0f;              // mm
        float left = 0.0f, top = 0.0f, right = 1.0f, bottom = 1.0f;         // görüntünün basılan bölgesi
        bool clipped = false;       // gerçek boyutta kâğıda sığmadı
    };

    class PrintLayout {
    public:
        static constexpr float GAP = 6.0f;      // aynı kâğıttaki görüntülerin arası, mm

        // Yön ve ızgara, verilen oranda görüntü en büyük basılacak şekilde seçilir.
        static PrintSheet plan(const PrintPaper& portrait, const PrintPaper& landscape, const PrintSettings& settings, float imageWidth, float imageHeight);

        // width, height: görüntünün gerçek boyutu (mm). cell: soldan sağa, yukarıdan aşağı.
        static PrintPlacement place(const PrintSheet& sheet, int cell, PrintFit fit, float width, float height);
    };

} // namespace Kio

#endif // KIVILCIM_IO_PRINT_PRINTLAYOUT_H
