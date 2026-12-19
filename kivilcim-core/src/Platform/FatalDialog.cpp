#include "Platform/FatalDialog.h"

#include <iostream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace Kcore {

    namespace {

#ifdef _WIN32
        std::wstring widen(const std::string& text) {
            const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
            std::wstring wide(size > 0 ? size - 1 : 0, L'\0');
            if (size > 1) MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, wide.data(), size);
            return wide;
        }
#endif

    } // namespace

    void FatalDialog::show(const std::string& title, const std::string& message) {
        std::cerr << "\n[" << title << "] " << message << "\n";
#ifdef _WIN32
        MessageBoxW(nullptr, widen(message).c_str(), widen("Sırça · " + title).c_str(),
                    MB_OK | MB_ICONERROR | MB_SETFOREGROUND);
#endif
    }

    std::string FatalDialog::gpuTitle(bool english) {
        return english ? "Graphics card problem" : "Ekran kartı sorunu";
    }

    std::string FatalDialog::startupTitle(bool english) {
        return english ? "Could not start" : "Başlatılamadı";
    }

} // namespace Kcore
