#ifndef KIVILCIM_UI_DIALOGS_EXPORTDIALOG_H
#define KIVILCIM_UI_DIALOGS_EXPORTDIALOG_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

#include <string>

namespace Kui {

    // Dosya › Dışa aktar. ExclusiveEditor::EXPORT_SETTINGS iken çalışma alanının
    // ortasında açılır: önizleme, format (PNG / JPEG / BMP / TGA / PDF), kalite,
    // şeffaflık, boyut (ölçek veya özel), dosya adı ve klasör. "Dışa aktar"
    // basılınca true döner; dosyayı MainUI yazar ve reportResult ile bildirir.
    // Pencere açık kalır (başka formatta da aktarılabilir).
    class ExportDialog {
    public:
        // workingWidth/Height: çalışma (proxy) çözünürlüğü; daha büyük çıktılar büyütülerek üretilir.
        bool render(Kdata::WorkspaceStateData& state, ImGuiID viewportId, unsigned int previewTexture,
                    int workingWidth, int workingHeight);

        // Çıktı boyutu (piksel) ve dosya yolu (UTF-8).
        static void outputSize(const Kdata::WorkspaceStateData& state, int& width, int& height);
        // pageNumber > 0: tüm sayfalar görsel biçimde aktarılırken sayfa başına dosya (ad_01.png).
        static std::string outputPath(const Kdata::WorkspaceStateData& state, int pageNumber = 0);
        // Tüm sayfalar seçili ve birden çok sayfa var mı.
        static bool exportsAllPages(const Kdata::WorkspaceStateData& state);

        // Yeni açılan pencerenin klasörü (Ayarlar); boş ya da yoksa Resimler.
        static void setDefaultFolder(const std::string& folderUtf8);

        void reportResult(bool success, const std::string& message);
        void close(Kdata::WorkspaceStateData& state);

    private:
        static constexpr const char* POPUP_ID = "##ExportDialog";

        bool opened = false;
        char nameBuffer[256] = {};
        bool lastSuccess = false;
        std::string lastMessage;
        std::string lastPath;
    };

} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_EXPORTDIALOG_H
