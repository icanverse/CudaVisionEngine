#include "Plugin/Download.h"

#include <fstream>
#include <system_error>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <winhttp.h>
#else
#include <cstdlib>
#endif

namespace Kplugin {

namespace fs = std::filesystem;

namespace {

fs::path fromUtf8(const std::string& text) {
    return fs::path(std::u8string(text.begin(), text.end()));
}

fs::path partPath(const fs::path& target) {
    fs::path part = target;
    part += u8".part";
    return part;
}

bool finish(const fs::path& part, const fs::path& target, std::string& error) {
    std::error_code code;
    fs::remove(target, code);
    fs::rename(part, target, code);
    if (code) {
        error = "indirilen dosya yerine konamadı: " + code.message();
        fs::remove(part, code);
        return false;
    }
    return true;
}

void discardPart(const fs::path& part) {
    std::error_code code;
    fs::remove(part, code);
}

bool copyLocal(const std::string& source, const fs::path& target, std::uint64_t maxBytes, DownloadProgress* progress,
               std::string& error) {
    const fs::path from = fromUtf8(source.rfind("file:///", 0) == 0 ? source.substr(8) : source);
    std::error_code code;
    const std::uint64_t size = fs::file_size(from, code);
    if (code) {
        error = "dosya bulunamadı: " + source;
        return false;
    }
    if (size > maxBytes) {
        error = "dosya çok büyük";
        return false;
    }
    if (progress != nullptr) progress->total = size;
    const fs::path part = partPath(target);
    fs::copy_file(from, part, fs::copy_options::overwrite_existing, code);
    if (code) {
        error = "dosya kopyalanamadı: " + code.message();
        return false;
    }
    if (progress != nullptr) progress->received = size;
    return finish(part, target, error);
}

#ifdef _WIN32
std::wstring wide(const std::string& text) {
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
    std::wstring out(size > 0 ? size - 1 : 0, L'\0');
    if (size > 1) MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, out.data(), size);
    return out;
}

struct Handle {
    HINTERNET value = nullptr;
    ~Handle() {
        if (value != nullptr) WinHttpCloseHandle(value);
    }
};

bool fetchRemote(const std::string& url, const fs::path& target, std::uint64_t maxBytes, DownloadProgress* progress,
                 std::string& error) {
    std::wstring address = wide(url);
    URL_COMPONENTS parts{};
    parts.dwStructSize = sizeof(parts);
    parts.dwHostNameLength = static_cast<DWORD>(-1);
    parts.dwUrlPathLength = static_cast<DWORD>(-1);
    parts.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(address.c_str(), 0, 0, &parts) || parts.nScheme != INTERNET_SCHEME_HTTPS) {
        error = "geçersiz adres (yalnızca https): " + url;
        return false;
    }
    const std::wstring host(parts.lpszHostName, parts.dwHostNameLength);
    std::wstring path(parts.lpszUrlPath, parts.dwUrlPathLength);
    if (parts.lpszExtraInfo != nullptr) path.append(parts.lpszExtraInfo, parts.dwExtraInfoLength);

    Handle session{WinHttpOpen(L"Sirca", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                               WINHTTP_NO_PROXY_BYPASS, 0)};
    if (session.value == nullptr) {
        error = "ağ oturumu açılamadı";
        return false;
    }
    WinHttpSetTimeouts(session.value, 15000, 15000, 15000, 30000);
    Handle connection{WinHttpConnect(session.value, host.c_str(), parts.nPort, 0)};
    Handle request{connection.value == nullptr ? nullptr
                   : WinHttpOpenRequest(connection.value, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                        WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE)};
    if (request.value == nullptr ||
        !WinHttpSendRequest(request.value, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(request.value, nullptr)) {
        error = "sunucuya bağlanılamadı (" + std::to_string(GetLastError()) + ")";
        return false;
    }
    DWORD status = 0;
    DWORD statusSize = sizeof(status);
    WinHttpQueryHeaders(request.value, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                        &status, &statusSize, WINHTTP_NO_HEADER_INDEX);
    if (status != 200) {
        error = status == 404 ? "bulunamadı (404)" : "sunucu yanıtı " + std::to_string(status);
        return false;
    }
    DWORD length = 0;
    DWORD lengthSize = sizeof(length);
    if (WinHttpQueryHeaders(request.value, WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &length, &lengthSize, WINHTTP_NO_HEADER_INDEX)) {
        if (length > maxBytes) {
            error = "dosya çok büyük";
            return false;
        }
        if (progress != nullptr) progress->total = length;
    }

    const fs::path part = partPath(target);
    std::ofstream out(part, std::ios::binary | std::ios::trunc);
    if (!out) {
        error = "geçici dosya yazılamadı";
        return false;
    }
    std::vector<char> buffer(1 << 16);
    std::uint64_t received = 0;
    while (true) {
        if (progress != nullptr && progress->cancel) {
            out.close();
            discardPart(part);
            error = "iptal edildi";
            return false;
        }
        DWORD read = 0;
        if (!WinHttpReadData(request.value, buffer.data(), static_cast<DWORD>(buffer.size()), &read)) {
            out.close();
            discardPart(part);
            error = "indirme yarıda kaldı (" + std::to_string(GetLastError()) + ")";
            return false;
        }
        if (read == 0) break;
        received += read;
        if (received > maxBytes) {
            out.close();
            discardPart(part);
            error = "dosya çok büyük";
            return false;
        }
        out.write(buffer.data(), read);
        if (progress != nullptr) progress->received = received;
    }
    out.close();
    if (!out) {
        discardPart(part);
        error = "geçici dosya yazılamadı";
        return false;
    }
    return finish(part, target, error);
}
#else
bool fetchRemote(const std::string& url, const fs::path& target, std::uint64_t maxBytes, DownloadProgress* progress,
                 std::string& error) {
    if (url.rfind("https://", 0) != 0 || url.find_first_of("'\"\\ ") != std::string::npos) {
        error = "geçersiz adres (yalnızca https): " + url;
        return false;
    }
    const fs::path part = partPath(target);
    const std::string command = "curl -fsSL --proto =https --max-filesize " + std::to_string(maxBytes) + " -o '" +
                                part.string() + "' '" + url + "'";
    if (std::system(command.c_str()) != 0) {
        discardPart(part);
        error = "indirilemedi (curl gerekli)";
        return false;
    }
    std::error_code code;
    if (progress != nullptr) progress->received = fs::file_size(part, code);
    return finish(part, target, error);
}
#endif

} // namespace

bool download(const std::string& source, const fs::path& target, std::uint64_t maxBytes, DownloadProgress* progress,
              std::string& error) {
    if (source.rfind("http://", 0) == 0) {
        error = "şifresiz bağlantı reddedildi (yalnızca https): " + source;
        return false;
    }
    if (source.rfind("https://", 0) == 0) return fetchRemote(source, target, maxBytes, progress, error);
    return copyLocal(source, target, maxBytes, progress, error);
}

} // namespace Kplugin
