#include "Platform/AppLog.h"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <iostream>
#include <mutex>
#include <streambuf>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#include <process.h>
#include <share.h>
#endif

namespace Kcore {

    namespace {

        constexpr std::size_t MAX_FILE_BYTES = 8u << 20;
        constexpr std::size_t KEPT_LOGS = 10;
        constexpr std::size_t KEPT_DUMPS = 3;

        std::tm localTime(std::time_t now) {
            std::tm result{};
#ifdef _WIN32
            localtime_s(&result, &now);
#else
            localtime_r(&now, &result);
#endif
            return result;
        }

        std::string timeText(const char* format) {
            const std::tm now = localTime(std::time(nullptr));
            char text[64];
            std::strftime(text, sizeof(text), format, &now);
            return text;
        }

        struct State {
            std::mutex mutex;
            std::FILE* file = nullptr;
            std::filesystem::path path;
            std::size_t written = 0;

            void line(const char* prefix, const std::string& text) {
                const std::lock_guard<std::mutex> lock(mutex);
                writeLine(prefix, text);
            }
            // Kilit alınmış (ya da çökme anında alınamamış) olarak.
            void writeLine(const char* prefix, const std::string& text) {
                if (file == nullptr || written > MAX_FILE_BYTES) return;
                const std::string stamp = timeText("%H:%M:%S ");
                std::fprintf(file, "%s%s%s\n", stamp.c_str(), prefix, text.c_str());
                written += stamp.size() + text.size() + 3;
                if (written > MAX_FILE_BYTES) std::fputs("... gunluk sinirina ulasildi\n", file);
                std::fflush(file);   // çökmede son satırlar kaybolmasın
            }
        };

        // Bilerek bırakılmaz: akışlar program kapanırken de yazabilir.
        State& state() {
            static State* const instance = new State();
            return *instance;
        }

        // Asıl akış tamponuna aktarır, satır tamamlanınca günlüğe yazar.
        class TeeBuffer : public std::streambuf {
        public:
            TeeBuffer(std::streambuf* target, const char* prefix) : target(target), prefix(prefix) {}

        protected:
            int_type overflow(int_type character) override {
                if (traits_type::eq_int_type(character, traits_type::eof())) return traits_type::not_eof(character);
                const char value = traits_type::to_char_type(character);
                append(&value, 1);
                return target != nullptr ? target->sputc(value) : character;
            }
            std::streamsize xsputn(const char* text, std::streamsize count) override {
                append(text, count);
                if (target != nullptr) target->sputn(text, count);
                return count;
            }
            int sync() override {
                {
                    // "\r" ile yerinde yenilenen durum satırı (kare hızı) günlüğe girmez.
                    const std::lock_guard<std::mutex> lock(mutex);
                    if (isStatusLine) line.clear();
                    isStatusLine = false;
                }
                return target != nullptr ? target->pubsync() : 0;
            }

        private:
            void append(const char* text, std::streamsize count) {
                const std::lock_guard<std::mutex> lock(mutex);
                for (std::streamsize i = 0; i < count; ++i) {
                    if (text[i] == '\n') {
                        if (line.find_first_not_of(" \t") != std::string::npos) state().line(prefix, line);
                        line.clear();
                        isStatusLine = false;
                    } else if (text[i] == '\r') {
                        line.clear();
                        isStatusLine = true;
                    } else {
                        line += text[i];
                    }
                }
            }

            std::streambuf* target;
            const char* prefix;
            std::mutex mutex;
            std::string line;
            bool isStatusLine = false;
        };

        // Adları zamana göre sıralanır; en yeni `kept` tanesi kalır.
        void removeOldFiles(const std::filesystem::path& folder, const std::string& extension, std::size_t kept) {
            std::error_code error;
            std::vector<std::filesystem::path> files;
            for (const auto& entry : std::filesystem::directory_iterator(folder, error)) {
                const std::filesystem::path& path = entry.path();
                if (path.extension() == extension && path.filename().native().starts_with(std::filesystem::path("sirca_").native())) files.push_back(path);
            }
            if (files.size() <= kept) return;
            std::sort(files.begin(), files.end());
            files.resize(files.size() - kept);
            for (const std::filesystem::path& path : files) std::filesystem::remove(path, error);
        }

#ifdef _WIN32
        std::wstring crashTitle;
        std::wstring crashMessage;
        std::atomic<bool> crashed{false};

        std::wstring widen(const std::string& text) {
            const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
            std::wstring wide(size > 0 ? size - 1 : 0, L'\0');
            if (size > 1) MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, wide.data(), size);
            return wide;
        }

        const char* exceptionName(DWORD code) {
            switch (code) {
                case EXCEPTION_ACCESS_VIOLATION: return "erisim ihlali";
                case EXCEPTION_STACK_OVERFLOW: return "yigin tasmasi";
                case EXCEPTION_ILLEGAL_INSTRUCTION: return "gecersiz komut";
                case EXCEPTION_INT_DIVIDE_BY_ZERO: return "sifira bolme";
                case EXCEPTION_IN_PAGE_ERROR: return "bellek sayfasi okunamadi";
                case 0xC0000374: return "yigin (heap) bozulmasi";
                case 0xC0000409: return "tampon denetimi";
                case 0xE06D7363: return "yakalanmayan C++ istisnasi";
                case 0xE0535243: return "program sonlandirildi (terminate / abort)";
                default: return "bilinmeyen";
            }
        }

        // "modul.dll+0x1234" ve simge biliniyorsa işlev adı.
        std::string describeAddress(HANDLE process, DWORD64 address) {
            char text[768];
            HMODULE module = nullptr;
            char name[MAX_PATH] = "?";
            if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                   reinterpret_cast<LPCSTR>(address), &module)) {
                GetModuleFileNameA(module, name, MAX_PATH);
            }
            const char* shortName = std::strrchr(name, '\\');
            shortName = shortName != nullptr ? shortName + 1 : name;

            alignas(SYMBOL_INFO) char storage[sizeof(SYMBOL_INFO) + 256] = {};
            SYMBOL_INFO* symbol = reinterpret_cast<SYMBOL_INFO*>(storage);
            symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
            symbol->MaxNameLen = 255;
            DWORD64 displacement = 0;
            const bool named = SymFromAddr(process, address, &displacement, symbol) != FALSE;
            std::snprintf(text, sizeof(text), "%s+0x%llx%s%s", shortName,
                          static_cast<unsigned long long>(address - reinterpret_cast<DWORD64>(module)), named ? "  " : "",
                          named ? symbol->Name : "");
            return text;
        }

        void writeDump(EXCEPTION_POINTERS* info) {
            std::filesystem::path path = state().path;
            if (path.empty()) return;
            path.replace_extension(".dmp");
            const HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file == INVALID_HANDLE_VALUE) return;
            MINIDUMP_EXCEPTION_INFORMATION exception{};
            exception.ThreadId = GetCurrentThreadId();
            exception.ExceptionPointers = info;
            // Yalnızca yığınlar ve modüller: görsel içeriği dökümde yer almaz.
            MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), file, MiniDumpNormal, &exception, nullptr, nullptr);
            CloseHandle(file);
        }

        LONG WINAPI onCrash(EXCEPTION_POINTERS* info) {
            if (crashed.exchange(true)) return EXCEPTION_EXECUTE_HANDLER;   // çökme işlenirken ikinci hata
            writeDump(info);

            State& log = state();
            const bool locked = log.mutex.try_lock();   // kilidi tutan iş parçacığı çökmüş olabilir
            const HANDLE process = GetCurrentProcess();
            SymInitialize(process, nullptr, TRUE);
            const EXCEPTION_RECORD& record = *info->ExceptionRecord;
            char text[256];
            std::snprintf(text, sizeof(text), "COKME 0x%08lx (%s)", record.ExceptionCode, exceptionName(record.ExceptionCode));
            log.writeLine("! ", text);
            log.writeLine("! ", "yer: " + describeAddress(process, reinterpret_cast<DWORD64>(record.ExceptionAddress)));
            if (record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && record.NumberParameters >= 2) {
                std::snprintf(text, sizeof(text), "%s 0x%llx", record.ExceptionInformation[0] == 1 ? "yazma" : "okuma",
                              static_cast<unsigned long long>(record.ExceptionInformation[1]));
                log.writeLine("! ", text);
            }
#ifdef _M_X64
            CONTEXT context = *info->ContextRecord;
            STACKFRAME64 frame{};
            frame.AddrPC.Offset = context.Rip;
            frame.AddrFrame.Offset = context.Rbp;
            frame.AddrStack.Offset = context.Rsp;
            frame.AddrPC.Mode = frame.AddrFrame.Mode = frame.AddrStack.Mode = AddrModeFlat;
            for (int depth = 0; depth < 48; ++depth) {
                if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, process, GetCurrentThread(), &frame, &context, nullptr,
                                 SymFunctionTableAccess64, SymGetModuleBase64, nullptr) ||
                    frame.AddrPC.Offset == 0) {
                    break;
                }
                log.writeLine("!   ", describeAddress(process, frame.AddrPC.Offset));
            }
#endif
            if (locked) log.mutex.unlock();

            if (!crashMessage.empty()) {
                MessageBoxW(nullptr, crashMessage.c_str(), crashTitle.c_str(), MB_OK | MB_ICONERROR | MB_SETFOREGROUND | MB_TASKMODAL);
            }
            return EXCEPTION_EXECUTE_HANDLER;
        }

        [[noreturn]] void onTerminate() {
            std::string reason = "bilinmeyen";
            try {
                if (const std::exception_ptr current = std::current_exception()) std::rethrow_exception(current);
            } catch (const std::exception& error) {
                reason = error.what();
            } catch (...) {
            }
            state().line("! ", "Yakalanmayan istisna: " + reason);
            // Yığın buradan alınsın diye yapısal hata olarak yükseltilir (onCrash yakalar).
            RaiseException(0xE0535243, EXCEPTION_NONCONTINUABLE, 0, nullptr);
            std::_Exit(3);
        }
#endif

    } // namespace

    bool AppLog::start(const std::filesystem::path& folder, const std::string& header) {
        State& log = state();
        if (log.file != nullptr) return true;

        std::error_code error;
        std::filesystem::create_directories(folder, error);
        removeOldFiles(folder, ".log", KEPT_LOGS - 1);
        removeOldFiles(folder, ".dmp", KEPT_DUMPS);

        std::string name = "sirca_" + timeText("%Y-%m-%d_%H%M%S");
#ifdef _WIN32
        name += "_" + std::to_string(_getpid());   // aynı anda açılan ikinci pencere
        const std::filesystem::path path = folder / (name + ".log");
        log.file = _wfsopen(path.c_str(), L"wb", _SH_DENYWR);
#else
        const std::filesystem::path path = folder / (name + ".log");
        log.file = std::fopen(path.c_str(), "wb");
#endif
        if (log.file == nullptr) {
            std::cerr << "[AppLog] Gunluk dosyasi acilamadi\n";
            return false;
        }
        log.path = path;
        log.line("", timeText("%Y-%m-%d ") + header);

        std::cout.rdbuf(new TeeBuffer(std::cout.rdbuf(), ""));     // bilerek bırakılmaz (state gibi)
        std::cerr.rdbuf(new TeeBuffer(std::cerr.rdbuf(), "! "));
        return true;
    }

    std::filesystem::path AppLog::file() { return state().path; }

    void AppLog::installCrashHandler(const std::string& title, const std::string& message) {
#ifdef _WIN32
        crashTitle = widen(title);
        crashMessage = widen(message);
        ULONG reserve = 64 * 1024;   // yığın taşmasında bile işleyicinin çalışacağı yer kalsın
        SetThreadStackGuarantee(&reserve);
        SetUnhandledExceptionFilter(onCrash);
        std::set_terminate(onTerminate);
        // MSVC'de terminate işleyicisi iş parçacığına özeldir; diğerlerinde varsayılan işleyici abort() çağırır.
        // SIGABRT bütün programda geçerlidir.
        std::signal(SIGABRT, [](int) { onTerminate(); });
        _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#else
        (void)title;
        (void)message;
#endif
    }

} // namespace Kcore
