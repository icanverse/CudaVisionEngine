#include "Platform/Resources.h"

#include <cstdlib>
#include <iostream>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace Kcore {

    namespace fs = std::filesystem;

    namespace {

        bool isResourceRoot(const fs::path& candidate) {
            std::error_code error;
            return !candidate.empty() && fs::is_regular_file(candidate / "logo.png", error);
        }

        fs::path findRoot() {
            std::vector<fs::path> tried;
            auto accept = [&tried](const fs::path& candidate) {
                tried.push_back(candidate);
                return isResourceRoot(candidate);
            };

#ifdef _WIN32
            if (const wchar_t* fromEnv = _wgetenv(L"KIVILCIM_RESOURCES"); fromEnv != nullptr && *fromEnv != L'\0') {
                if (accept(fs::path(fromEnv))) return fs::path(fromEnv);
            }
#else
            if (const char* fromEnv = std::getenv("KIVILCIM_RESOURCES"); fromEnv != nullptr && *fromEnv != '\0') {
                if (accept(fs::path(fromEnv))) return fs::path(fromEnv);
            }
#endif
            const fs::path exeDir = Resources::executableDirectory();
            if (!exeDir.empty()) {
                if (accept(exeDir / "resources")) return exeDir / "resources";
                // Geliştirme: cmake-build-*/kivilcim-ui/CudaVisionEngine.exe -> proje/resources
                fs::path up = exeDir.parent_path();
                for (int level = 0; level < 6 && !up.empty(); ++level) {
                    if (accept(up / "resources")) return up / "resources";
                    if (up == up.parent_path()) break;
                    up = up.parent_path();
                }
            }
            std::error_code error;
            const fs::path cwd = fs::current_path(error);
            if (!error && accept(cwd / "resources")) return cwd / "resources";

            std::cerr << "[Kivilcim] UYARI: resources klasoru bulunamadi. Denenen yerler:\n";
            for (const fs::path& candidate : tried) {
                const std::u8string text = candidate.u8string();   // string() kod sayfasında olmayan harfte hata fırlatır
                std::cerr << "  " << std::string(text.begin(), text.end()) << "\n";
            }
            std::cerr << "  (KIVILCIM_RESOURCES ortam degiskeniyle belirtilebilir.)\n";
            return {};
        }

    } // namespace

    fs::path Resources::executableDirectory() {
#ifdef _WIN32
        std::wstring buffer(MAX_PATH, L'\0');
        for (;;) {
            const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
            if (length == 0) return {};
            if (length < buffer.size()) {
                buffer.resize(length);
                break;
            }
            buffer.resize(buffer.size() * 2);
        }
        return fs::path(buffer).parent_path();
#else
        std::error_code error;
        const fs::path self = fs::read_symlink("/proc/self/exe", error);
        return error ? fs::path() : self.parent_path();
#endif
    }

    const fs::path& Resources::root() {
        static const fs::path found = findRoot();
        return found;
    }

    fs::path Resources::path(const std::string& relativeUtf8) {
        const fs::path relative(std::u8string(reinterpret_cast<const char8_t*>(relativeUtf8.data()), relativeUtf8.size()));
        return root().empty() ? relative : root() / relative;
    }

    std::string Resources::pathUtf8(const std::string& relativeUtf8) {
        const std::u8string text = path(relativeUtf8).u8string();
        return std::string(text.begin(), text.end());
    }

} // namespace Kcore
