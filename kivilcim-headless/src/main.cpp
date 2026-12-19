// Kıvılcım başsız motor: betik dosyasını arayüz olmadan çalıştırır.
//
//   KivilcimHeadless betik.kvlcm-betik [--en]
//
// --en: önerilerin / üretilen adların dili İngilizce (komutlar her iki dilde
// de kabul edilir).

#include "Headless/ScriptRunner.h"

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
    for (const std::string& argument : utf8Arguments(argc, argv)) {
        if (argument == "--en") options.language = Kscript::Language::ENGLISH;
        else if (argument == "-h" || argument == "--help") script.clear();
        else script = argument;
    }
    if (script.empty()) {
        std::cout << "Kullanim: KivilcimHeadless betik.kvlcm-betik [--en]\n";
        return 2;
    }
    return Kheadless::ScriptRunner::runFile(script, options);
}
