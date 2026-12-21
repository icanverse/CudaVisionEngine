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

namespace {

#ifdef _WIN32
std::vector<unsigned char> iccOfDc(HDC dc, std::string* pathUtf8) {
    wchar_t buffer[MAX_PATH] = {};
    DWORD size = MAX_PATH;
    if (!GetICMProfileW(dc, &size, buffer)) return {};

    const std::filesystem::path path(buffer);
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (pathUtf8 != nullptr) {
        const std::u8string text = path.u8string();
        pathUtf8->assign(text.begin(), text.end());
    }
    return bytes;
}
#endif

} // namespace

std::vector<unsigned char> DisplayProfile::primaryIcc(std::string* pathUtf8) {
#ifdef _WIN32
    HDC screen = GetDC(nullptr);
    if (screen == nullptr) return {};
    std::vector<unsigned char> bytes = iccOfDc(screen, pathUtf8);
    ReleaseDC(nullptr, screen);
    return bytes;
#else
    (void)pathUtf8;
    return {};
#endif
}

std::uintptr_t DisplayProfile::monitorAt(int x, int y) {
#ifdef _WIN32
    return reinterpret_cast<std::uintptr_t>(MonitorFromPoint(POINT{x, y}, MONITOR_DEFAULTTONEAREST));
#else
    (void)x;
    (void)y;
    return 0;
#endif
}

std::vector<unsigned char> DisplayProfile::iccAt(int x, int y, std::string* pathUtf8) {
#ifdef _WIN32
    HMONITOR monitor = MonitorFromPoint(POINT{x, y}, MONITOR_DEFAULTTONEAREST);
    MONITORINFOEXW info{};
    info.cbSize = sizeof(info);
    if (monitor == nullptr || !GetMonitorInfoW(monitor, &info)) return primaryIcc(pathUtf8);

    // Monitörün aygıt adıyla açılan DC, o monitörün profilini verir.
    HDC dc = CreateDCW(L"DISPLAY", info.szDevice, nullptr, nullptr);
    if (dc == nullptr) return primaryIcc(pathUtf8);
    std::vector<unsigned char> bytes = iccOfDc(dc, pathUtf8);
    DeleteDC(dc);
    return bytes;
#else
    (void)x;
    (void)y;
    return primaryIcc(pathUtf8);
#endif
}

} // namespace Kcore
