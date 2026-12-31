#ifndef KIVILCIM_UI_PERSISTENCE_FILEDIALOGS_H
#define KIVILCIM_UI_PERSISTENCE_FILEDIALOGS_H

#include <filesystem>
#include <string>
#include <vector>

namespace Kui {

    // İşletim sistemi dosya pencereleri ve yol yardımcıları.
    // Arayüzde yollar UTF-8 tutulur (ImGui UTF-8 çizer); dosya sistemine
    // fromUtf8 ile geçilir. Windows dışında pencereler boş döner.
    class FileDialogs {
    public:
        // Klasör seçici (Windows: IFileOpenDialog, FOS_PICKFOLDERS). İptal: boş.
        static std::string pickFolder(const std::string& initialUtf8, const char* title);

        // Dosya aç / kaydet (Windows: IFileOpenDialog / IFileSaveDialog). filterName ve
        // extension tek bir dosya türü süzgecidir (ör. "Kıvılcım betiği", ".kvlcm-betik");
        // kaydetmede uzantı yoksa eklenir. İptal: boş.
        static std::string openFile(const std::string& initialFolderUtf8, const char* title,
                                    const char* filterName, const char* extension);
        // Birden çok uzantılı tek süzgeç (ör. "Görseller", {".png", ".jpg", ...}).
        static std::string openFile(const std::string& initialFolderUtf8, const char* title,
                                    const char* filterName, const std::vector<std::string>& extensions);
        // Birden çok dosya seçilebilen açma penceresi. İptal: boş liste.
        static std::vector<std::string> openFiles(const std::string& initialFolderUtf8, const char* title,
                                                  const char* filterName, const std::vector<std::string>& extensions);
        static std::string saveFile(const std::string& initialPathUtf8, const char* title,
                                    const char* filterName, const char* extension);

        // Açılabilen görsel uzantıları (RAW, LibRaw varsa) ve uzantı denetimi.
        static std::vector<std::string> imageExtensions();
        static bool isSupportedImage(const std::string& pathUtf8);

        // Dosyayı Gezgin'de seçili gösterir (yoksa klasörünü açar).
        static void revealInExplorer(const std::string& pathUtf8);

        // Mağaza paketinde %APPDATA% pakete özel bir klasöre yönlendirilir; kullanıcıya gösterilecek gerçek yol.
        static std::string locationOnDisk(const std::string& pathUtf8);

        // UTF-8 metni yola çevirir. Geçerli UTF-8 değilse (eski sürümlerin ANSI kaydı) sistem kod
        // sayfasıyla yorumlanır.
        static std::filesystem::path fromUtf8(const std::string& utf8);

        // Eski ANSI pencerelerden (GetOpenFileNameA, SHBrowseForFolderA) gelen yollar
        // Windows kod sayfasındadır. Metin geçerli UTF-8 ise aynen, değilse sistem kod
        // sayfasından UTF-8'e çevrilerek döner (Windows dışında aynen).
        static std::string systemToUtf8(const std::string& text);
        static bool isValidUtf8(const std::string& text);
        static std::string toUtf8(const std::filesystem::path& path);

        // Dosya adında Windows'un kabul etmediği karakterleri '_' yapar; boşsa "adsız".
        static std::string sanitizeFileName(const std::string& name);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PERSISTENCE_FILEDIALOGS_H
