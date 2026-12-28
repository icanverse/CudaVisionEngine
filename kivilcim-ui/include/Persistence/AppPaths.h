#ifndef KIVILCIM_UI_PERSISTENCE_APPPATHS_H
#define KIVILCIM_UI_PERSISTENCE_APPPATHS_H

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>

namespace Kui {

    // Sirca'nin kullaniciya ozel dosya konumlari.
    // Windows: %APPDATA%/Sirca, diger platformlar: ~/.config/sirca
    class AppPaths {
    public:
        static std::filesystem::path dataDirectory() {
            namespace fs = std::filesystem;

            fs::path base;
#ifdef _WIN32
            // _wgetenv: kullanıcı klasöründeki harf Windows'un kod sayfasında olmayabilir.
            if (const wchar_t* appData = _wgetenv(L"APPDATA"); appData != nullptr && *appData != L'\0') {
                base = fs::path(appData) / "Sirca";
            }
#else
            if (const char* home = std::getenv("HOME")) {
                base = fs::path(home) / ".config" / "sirca";
            }
#endif
            if (base.empty()) {
                base = fs::current_path() / "user-data";
            }

            std::error_code error;
            fs::create_directories(base, error);
            return base;
        }

        static std::string libraryFile() {
            return utf8(dataDirectory() / "sirca_workspace.kvlcm-project-library");
        }

        static std::string preferencesFile() {
            return utf8(dataDirectory() / "user_prefs.kvlcm-user-pref");
        }

        // Hata gunlukleri ve cokme dokumleri (Kcore::AppLog).
        static std::filesystem::path logDirectory() {
            return dataDirectory() / "gunluk";
        }

        // Yeni projelerin varsayilan kayit klasoru: Belgeler/KivilcimProjects
        static std::string defaultProjectsDirectory() {
            return utf8(homeDirectory() / "Documents" / "KivilcimProjects");
        }

        // Materyal grafiklerinin (.kvlcm-materyal) varsayilan klasoru: Belgeler/KivilcimProjects/Materyaller
        // (yoksa olusturulur).
        static std::string defaultMaterialsDirectory() {
            const std::filesystem::path directory = homeDirectory() / "Documents" / "KivilcimProjects" / "Materyaller";
            std::error_code error;
            std::filesystem::create_directories(directory, error);
            return utf8(directory);
        }

        // Eski surumler dosyalari Masaustu'ne yaziyordu.
        static std::string legacyDesktopFile(const std::string& fileName) {
            return utf8(homeDirectory() / "Desktop" / fileName);
        }

        // Yeni konumda dosya yoksa eski konumdakini bir kez kopyalar. Eski dosya silinmez.
        static void migrateLegacyFile(const std::string& legacyPath, const std::string& newPath) {
            namespace fs = std::filesystem;

            std::error_code error;
            if (fs::exists(path(newPath), error) || !fs::exists(path(legacyPath), error)) {
                return;
            }

            fs::copy_file(path(legacyPath), path(newPath), fs::copy_options::skip_existing, error);
            if (error) {
                std::cout << "[AppPaths - UYARI] Eski dosya tasinamadi: " << legacyPath << "\n";
            } else {
                std::cout << "[AppPaths] Eski dosya yeni konuma kopyalandi: " << newPath << "\n";
            }
        }

        // Bu sınıfın döndürdüğü yollar UTF-8'dir (Kui::FileDialogs::fromUtf8 ile dosya sistemine geçilir).
        static std::string utf8(const std::filesystem::path& value) {
            const std::u8string text = value.u8string();
            return std::string(text.begin(), text.end());
        }
        static std::filesystem::path path(const std::string& utf8Text) {
            return std::filesystem::path(std::u8string(utf8Text.begin(), utf8Text.end()));
        }

        static std::filesystem::path homeDirectory() {
#ifdef _WIN32
            if (const wchar_t* profile = _wgetenv(L"USERPROFILE"); profile != nullptr && *profile != L'\0') {
                return std::filesystem::path(profile);
            }
#else
            if (const char* home = std::getenv("HOME")) {
                return std::filesystem::path(home);
            }
#endif
            return std::filesystem::current_path();
        }
    };

} // namespace Kui

#endif // KIVILCIM_UI_PERSISTENCE_APPPATHS_H
