// Kıvılcım başsız motor: betik dosyasını arayüz olmadan çalıştırır.
//
//   KivilcimHeadless betik.kvlcm-betik [--en] [--gpu N]
//
// --en: önerilerin / üretilen adların dili İngilizce (komutlar her iki dilde
// de kabul edilir).
// --gpu N: N numaralı NVIDIA kartını kullan (varsayılan: en güçlü kart).
//
// Çıkış kodları: 0 başarı, 2 kullanım ya da betik hatası, 3 uygun GPU yok.

#include "Cuda/GpuCheck.h"
#include "Headless/ScriptRunner.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

// Argümanlar UTF-8 olarak (Windows'ta ANSI kod sayfası Türkçe yolları bozardı).
std::vector<std::string> utf8Arguments(int argc, char** argv) {
    std::vector<std::string> arguments;
#ifdef _WIN32
    (void)argc;
    (void)argv;
    int count = 0;
    LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &count);
    for (int i = 1; wide != nullptr && i < count; ++i) {
        const int size = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
        std::string text(size > 0 ? size - 1 : 0, '\0');
        if (size > 1) WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, text.data(), size, nullptr, nullptr);
        arguments.push_back(text);
    }
    if (wide != nullptr) LocalFree(wide);
#else
    for (int i = 1; i < argc; ++i) arguments.emplace_back(argv[i]);
#endif
    return arguments;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);   // Türkçe karakterler konsolda doğru görünsün
#endif
    std::string script;
    Kheadless::ScriptRunner::Options options;
    int gpu = -1;
    bool help = false;
    const std::vector<std::string> arguments = utf8Arguments(argc, argv);
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string& argument = arguments[i];
        if (argument == "--en") options.language = Kscript::Language::ENGLISH;
        else if (argument == "-h" || argument == "--help") help = true;
        else if (argument == "--gpu") {
            const std::string value = i + 1 < arguments.size() ? arguments[++i] : "";
            char* end = nullptr;
            const long number = std::strtol(value.c_str(), &end, 10);
            if (value.empty() || *end != '\0' || number < 0) {
                std::cerr << "--gpu bir kart numarası bekler (0, 1, ...).\n";
                return 2;
            }
            gpu = static_cast<int>(number);
        }
        else script = argument;
    }
    if (script.empty() || help) {
        std::cout << "Kullanim: KivilcimHeadless betik.kvlcm-betik [--en] [--gpu N]\n";
        return 2;
    }

    const bool english = options.language == Kscript::Language::ENGLISH;
    const Kcore::GpuSelection selection = Kcore::GpuCheck::select(Kcore::GpuPolicy::MOST_CAPABLE, gpu);
    if (!selection.ok()) {
        std::cerr << Kcore::GpuCheck::message(selection, english) << "\n";
        return 3;
    }
    std::cout << Kcore::GpuCheck::message(selection, english) << "\n";
    return Kheadless::ScriptRunner::runFile(script, options);
}
