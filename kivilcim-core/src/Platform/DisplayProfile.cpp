#include "Platform/DisplayProfile.h"

#include <filesystem>
#include <fstream>
#include <iterator>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace Kcore {

std::vector<unsigned char> DisplayProfile::primaryIcc(std::string* pathUtf8) {
#ifdef _WIN32
    HDC screen = GetDC(nullptr);
    if (screen == nullptr) return {};
    wchar_t buffer[MAX_PATH] = {};
    DWORD size = MAX_PATH;
    const BOOL found = GetICMProfileW(screen, &size, buffer);
    ReleaseDC(nullptr, screen);
    if (!found) return {};

    const std::filesystem::path path(buffer);
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (pathUtf8 != nullptr) {
        const std::u8string text = path.u8string();
        pathUtf8->assign(text.begin(), text.end());
    }
    return bytes;
#else
    (void)pathUtf8;
    return {};
#endif
}

} // namespace Kcore
