#ifndef KIVILCIM_UI_DIALOGS_PRINTDIALOG_H
#define KIVILCIM_UI_DIALOGS_PRINTDIALOG_H

#include "Data/RegionData.h"
#include "Data/WorkspaceStateData.h"
#include "Print/Printer.h"
#include "imgui.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Kui {

    // Dosya › Yazdır (Ctrl+P). Sayfalar tam çözünürlükte, her karede bir sayfa üretilip yazıcıya gönderilir.
    class PrintDialog {
    public:
        // Sayfanın birleşimini üretir (float RGBA, satır 0 alt kenar); üretilemezse false.
        using PageSource = std::function<bool(int pageIndex, std::vector<float>& rgba, int& width, int& height, Kdata::CropData& crop)>;

        void render(Kdata::WorkspaceStateData& state, ImGuiID viewportId, const PageSource& source);

        // Baskıyı başlatır. outputUtf8: yalnızca dosyaya yazan yazıcılarda.
        bool start(Kdata::WorkspaceStateData& state, const std::string& outputUtf8);
        // Bir sayfa basar; iş sürüyorsa true.
        bool step(Kdata::WorkspaceStateData& state, const PageSource& source);
        void cancel();

        Kio::PrintSettings settings;
        bool allPages = false;

        bool choosePrinter(const std::string& name);
        [[nodiscard]] const std::string& errorText() const { return error; }

    private:
        static constexpr const char* POPUP_ID = "##Print";

        bool opened = false;
        std::vector<Kio::PrinterInfo> printers;
        std::unique_ptr<Kio::Printer> printer;
        bool printerAsksFile = false;
        Kio::PrintPaper papers[2];      // dikey, yatay
        std::string error;

        bool printing = false;
        std::vector<int> queue;         // basılacak sayfalar (kopyalar dahil)
        std::size_t next = 0;
        std::size_t perCopy = 0;
        bool sheetOpen = false;
        Kio::PrintSheet sheet;

        [[nodiscard]] std::vector<int> pages(const Kdata::WorkspaceStateData& state) const;
        [[nodiscard]] Kio::PrintSheet plan(const Kdata::WorkspaceStateData& state) const;
        void readPapers();
        void renderPreview(const Kdata::WorkspaceStateData& state, const ImVec2& size) const;
        void renderOptions(Kdata::WorkspaceStateData& state);
        void renderInfo(const Kdata::WorkspaceStateData& state) const;
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_PRINTDIALOG_H
