#include "Persistence/FileDialogs.h"
#include "Platform/Locale.h"

#include "Codec/RawDecoder.h"

#include <algorithm>
#include <cctype>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shobjidl.h>
#include <shellapi.h>
#include <appmodel.h>
#endif

using Kcore::tr;

namespace Kui {

std::filesystem::path FileDialogs::fromUtf8(const std::string& utf8) {
    // Eski sürümlerin kaydettiği ANSI yollar (geçersiz UTF-8) sistem kod sayfasıyla yorumlanır.
    if (!isValidUtf8(utf8)) return std::filesystem::path(utf8);
    return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
}

std::string FileDialogs::toUtf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

bool FileDialogs::isValidUtf8(const std::string& text) {
    std::size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        int length = 0;
        if (c < 0x80) length = 1;
        else if ((c & 0xE0) == 0xC0 && c >= 0xC2) length = 2;
        else if ((c & 0xF0) == 0xE0) length = 3;
        else if ((c & 0xF8) == 0xF0 && c <= 0xF4) length = 4;
        else return false;
        if (i + length > text.size()) return false;
        for (int k = 1; k < length; ++k) {
            if ((static_cast<unsigned char>(text[i + k]) & 0xC0) != 0x80) return false;
        }
        i += length;
    }
    return true;
}

std::string FileDialogs::systemToUtf8(const std::string& text) {
    if (isValidUtf8(text)) return text;
#ifdef _WIN32
    const int wideLength = MultiByteToWideChar(CP_ACP, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (wideLength <= 0) return text;
    std::wstring wide(wideLength, L'\0');
    MultiByteToWideChar(CP_ACP, 0, text.data(), static_cast<int>(text.size()), wide.data(), wideLength);
    const int length = WideCharToMultiByte(CP_UTF8, 0, wide.data(), wideLength, nullptr, 0, nullptr, nullptr);
    std::string result(length, '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), wideLength, result.data(), length, nullptr, nullptr);
    return result;
#else
    return text;
#endif
}

std::string FileDialogs::sanitizeFileName(const std::string& name) {
    std::string result;
    for (char c : name) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (u < 32 || c == '<' || c == '>' || c == ':' || c == '"' || c == '/' || c == '\\' || c == '|' ||
            c == '?' || c == '*') {
            result += '_';
        } else {
            result += c;
        }
    }
    while (!result.empty() && (result.back() == ' ' || result.back() == '.')) result.pop_back();
    return result.empty() ? std::string(tr("adsız")) : result;
}

std::vector<std::string> FileDialogs::imageExtensions() {
    std::vector<std::string> extensions = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif", ".avif", ".bmp", ".tga", ".tif", ".tiff", ".psd", ".psb"};
    if (Kio::RawDecoder::supported()) {
        const auto& raw = Kio::RawDecoder::extensions();
        extensions.insert(extensions.end(), raw.begin(), raw.end());
    }
    return extensions;
}

bool FileDialogs::isSupportedImage(const std::string& pathUtf8) {
    std::string extension = toUtf8(fromUtf8(pathUtf8).extension());
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const std::vector<std::string> known = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif", ".avif", ".bmp", ".tga", ".tif", ".tiff", ".psd", ".psb"};
    return std::find(known.begin(), known.end(), extension) != known.end() || Kio::RawDecoder::isRawExtension(extension);
}

#ifdef _WIN32

std::string FileDialogs::pickFolder(const std::string& initialUtf8, const char* title) {
    std::string result;
    const HRESULT init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);

    IFileOpenDialog* dialog = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))) {
        DWORD options = 0;
        dialog->GetOptions(&options);
        dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);

        const std::wstring wideTitle = fromUtf8(title != nullptr ? title : "").wstring();
        if (!wideTitle.empty()) dialog->SetTitle(wideTitle.c_str());

        if (!initialUtf8.empty()) {
            IShellItem* folder = nullptr;
            const std::wstring initial = fromUtf8(initialUtf8).wstring();
            if (SUCCEEDED(SHCreateItemFromParsingName(initial.c_str(), nullptr, IID_PPV_ARGS(&folder)))) {
                dialog->SetFolder(folder);
                folder->Release();
            }
        }

        if (SUCCEEDED(dialog->Show(GetActiveWindow()))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dialog->GetResult(&item))) {
                PWSTR path = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path))) {
                    result = toUtf8(std::filesystem::path(path));
                    CoTaskMemFree(path);
                }
                item->Release();
            }
        }
        dialog->Release();
    }

    if (SUCCEEDED(init)) CoUninitialize();
    return result;
}

namespace {

// Ortak dosya penceresi: save true ise kaydet.
std::string pickFile(bool save, const std::string& initialUtf8, const char* title, const char* filterName,
                     const std::vector<std::string>& extensions) {
    std::string result;
    const HRESULT init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);

    IFileDialog* dialog = nullptr;
    const HRESULT created = save
        ? CoCreateInstance(CLSID_FileSaveDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(reinterpret_cast<IFileSaveDialog**>(&dialog)))
        : CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(reinterpret_cast<IFileOpenDialog**>(&dialog)));
    if (SUCCEEDED(created) && dialog != nullptr) {
        DWORD options = 0;
        dialog->GetOptions(&options);
        dialog->SetOptions(options | FOS_FORCEFILESYSTEM | (save ? FOS_OVERWRITEPROMPT : FOS_FILEMUSTEXIST));

        const std::wstring wideTitle = FileDialogs::fromUtf8(title != nullptr ? title : "").wstring();
        if (!wideTitle.empty()) dialog->SetTitle(wideTitle.c_str());

        const std::wstring name = FileDialogs::fromUtf8(filterName != nullptr ? filterName : "").wstring();
        const std::wstring wideExtension = extensions.empty() ? std::wstring() : FileDialogs::fromUtf8(extensions.front()).wstring();
        std::wstring pattern;
        for (const std::string& extension : extensions) {
            if (!pattern.empty()) pattern += L";";
            pattern += L"*" + FileDialogs::fromUtf8(extension).wstring();
        }
        if (pattern.empty()) pattern = L"*.*";
        const std::wstring allFiles = FileDialogs::fromUtf8(tr("Tüm dosyalar")).wstring();
        const COMDLG_FILTERSPEC filters[] = {{name.c_str(), pattern.c_str()}, {allFiles.c_str(), L"*.*"}};
        dialog->SetFileTypes(2, filters);
        if (save && wideExtension.size() > 1) dialog->SetDefaultExtension(wideExtension.c_str() + 1);

        std::filesystem::path initial = FileDialogs::fromUtf8(initialUtf8);
        initial.make_preferred();   // kabuk '/' içeren yolu kabul etmez
        std::error_code error;
        const std::filesystem::path folder = std::filesystem::is_directory(initial, error) ? initial : initial.parent_path();
        if (!folder.empty()) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(folder.wstring().c_str(), nullptr, IID_PPV_ARGS(&item)))) {
                dialog->SetFolder(item);
                item->Release();
            }
        }
        if (save && initial.has_filename() && !std::filesystem::is_directory(initial, error)) {
            dialog->SetFileName(initial.filename().wstring().c_str());
        }

        if (SUCCEEDED(dialog->Show(GetActiveWindow()))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dialog->GetResult(&item))) {
                PWSTR path = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path))) {
                    result = FileDialogs::toUtf8(std::filesystem::path(path));
                    CoTaskMemFree(path);
                }
                item->Release();
            }
        }
        dialog->Release();
    }

    if (SUCCEEDED(init)) CoUninitialize();
    return result;
}

std::vector<std::string> pickFiles(const std::string& initialUtf8, const char* title, const char* filterName,
                                   const std::vector<std::string>& extensions) {
    std::vector<std::string> result;
    const HRESULT init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);

    IFileOpenDialog* dialog = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))) {
        DWORD options = 0;
        dialog->GetOptions(&options);
        dialog->SetOptions(options | FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST | FOS_ALLOWMULTISELECT);

        const std::wstring wideTitle = FileDialogs::fromUtf8(title != nullptr ? title : "").wstring();
        if (!wideTitle.empty()) dialog->SetTitle(wideTitle.c_str());

        const std::wstring name = FileDialogs::fromUtf8(filterName != nullptr ? filterName : "").wstring();
        std::wstring pattern;
        for (const std::string& extension : extensions) {
            if (!pattern.empty()) pattern += L";";
            pattern += L"*" + FileDialogs::fromUtf8(extension).wstring();
        }
        if (pattern.empty()) pattern = L"*.*";
        const std::wstring allFiles = FileDialogs::fromUtf8(tr("Tüm dosyalar")).wstring();
        const COMDLG_FILTERSPEC filters[] = {{name.c_str(), pattern.c_str()}, {allFiles.c_str(), L"*.*"}};
        dialog->SetFileTypes(2, filters);

        std::error_code error;
        const std::filesystem::path initial = FileDialogs::fromUtf8(initialUtf8);
        const std::filesystem::path folder = std::filesystem::is_directory(initial, error) ? initial : initial.parent_path();
        if (!folder.empty()) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(folder.wstring().c_str(), nullptr, IID_PPV_ARGS(&item)))) {
                dialog->SetFolder(item);
                item->Release();
            }
        }

        if (SUCCEEDED(dialog->Show(GetActiveWindow()))) {
            IShellItemArray* items = nullptr;
            if (SUCCEEDED(dialog->GetResults(&items))) {
                DWORD count = 0;
                items->GetCount(&count);
                for (DWORD i = 0; i < count; ++i) {
                    IShellItem* item = nullptr;
                    if (FAILED(items->GetItemAt(i, &item))) continue;
                    PWSTR path = nullptr;
                    if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path))) {
                        result.push_back(FileDialogs::toUtf8(std::filesystem::path(path)));
                        CoTaskMemFree(path);
                    }
                    item->Release();
                }
                items->Release();
            }
        }
        dialog->Release();
    }

    if (SUCCEEDED(init)) CoUninitialize();
    return result;
}

} // namespace

std::string FileDialogs::openFile(const std::string& initialFolderUtf8, const char* title, const char* filterName,
                                  const char* extension) {
    return pickFile(false, initialFolderUtf8, title, filterName, {extension != nullptr ? extension : ""});
}

std::string FileDialogs::openFile(const std::string& initialFolderUtf8, const char* title, const char* filterName,
                                  const std::vector<std::string>& extensions) {
    return pickFile(false, initialFolderUtf8, title, filterName, extensions);
}

std::vector<std::string> FileDialogs::openFiles(const std::string& initialFolderUtf8, const char* title,
                                                const char* filterName, const std::vector<std::string>& extensions) {
    return pickFiles(initialFolderUtf8, title, filterName, extensions);
}

std::string FileDialogs::saveFile(const std::string& initialPathUtf8, const char* title, const char* filterName,
                                  const char* extension) {
    return pickFile(true, initialPathUtf8, title, filterName, {extension != nullptr ? extension : ""});
}

namespace {

// Mağaza paketinde Windows, %APPDATA% altına yazılanları pakete özel bir klasöre yönlendirir; Dosya Gezgini
// paketin dışında olduğu için programın gördüğü yolu bulamaz. Paketliyken diskteki gerçek yol verilir.
std::filesystem::path diskPath(const std::filesystem::path& path) {
    UINT32 length = 0;
    if (GetCurrentPackageFullName(&length, nullptr) == APPMODEL_ERROR_NO_PACKAGE) return path;
    const HANDLE handle = CreateFileW(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                      OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return path;
    std::wstring text(32768, L'\0');
    const DWORD size = GetFinalPathNameByHandleW(handle, text.data(), static_cast<DWORD>(text.size()), FILE_NAME_NORMALIZED);
    CloseHandle(handle);
    if (size == 0 || size >= text.size()) return path;
    text.resize(size);
    if (text.starts_with(L"\\\\?\\UNC\\")) return path;   // ağ sürücüsü yönlendirilmez
    return text.starts_with(L"\\\\?\\") ? std::filesystem::path(text.substr(4)) : path;
}

} // namespace

std::string FileDialogs::locationOnDisk(const std::string& pathUtf8) { return toUtf8(diskPath(fromUtf8(pathUtf8))); }

void FileDialogs::revealInExplorer(const std::string& pathUtf8) {
    const std::filesystem::path path = diskPath(fromUtf8(pathUtf8));
    std::error_code error;
    if (std::filesystem::is_regular_file(path, error)) {
        const std::wstring arguments = L"/select,\"" + path.wstring() + L"\"";
        ShellExecuteW(nullptr, L"open", L"explorer.exe", arguments.c_str(), nullptr, SW_SHOWNORMAL);
    } else {
        const std::filesystem::path folder = std::filesystem::is_directory(path, error) ? path : path.parent_path();
        ShellExecuteW(nullptr, L"open", folder.wstring().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }
}

#else

std::string FileDialogs::pickFolder(const std::string&, const char*) { return {}; }
std::string FileDialogs::openFile(const std::string&, const char*, const char*, const char*) { return {}; }
std::string FileDialogs::openFile(const std::string&, const char*, const char*, const std::vector<std::string>&) { return {}; }
std::string FileDialogs::saveFile(const std::string&, const char*, const char*, const char*) { return {}; }
std::vector<std::string> FileDialogs::openFiles(const std::string&, const char*, const char*, const std::vector<std::string>&) {
    return {};
}
void FileDialogs::revealInExplorer(const std::string&) {}
std::string FileDialogs::locationOnDisk(const std::string& pathUtf8) { return pathUtf8; }

#endif

} // namespace Kui
