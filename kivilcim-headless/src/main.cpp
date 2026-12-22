// Kıvılcım başsız motor: betik dosyasını arayüz olmadan çalıştırır.
//
//   KivilcimHeadless betik.kvlcm-betik [--en] [--gpu N]
//   KivilcimHeadless --eklentiler               kurulu eklentileri ve ayarları listeler
//   KivilcimHeadless --eklenti-ozet <klasör>    paketi doğrular, manifestin OZET satırını yazar
//   KivilcimHeadless --eklenti-kur <klasör|zip> kullanıcı eklentisi olarak kurar
//   KivilcimHeadless --eklenti-kaldir <kimlik>  kullanıcı eklentisini çöp kutusuna taşır
//   KivilcimHeadless --eklenti-kapat <kimlik>   açılışta yüklenmesin (--eklenti-ac geri alır)
//
// --en: önerilerin / üretilen adların dili İngilizce (komutlar her iki dilde
// de kabul edilir).
// --gpu N: N numaralı NVIDIA kartını kullan (varsayılan: en güçlü kart).
//
// Çıkış kodları: 0 başarı, 2 kullanım ya da betik hatası, 3 uygun GPU yok.

#include "Cuda/GpuCheck.h"
#include "Headless/ScriptRunner.h"
#include "Plugin/ContentRegistry.h"
#include "Plugin/PluginInstaller.h"
#include "Plugin/PluginRegistry.h"
#include "Plugin/UiContributionRegistry.h"
#include "Plugin/Sha256.h"
#include "Render/AdjustmentPreset.h"
#include "Render/AdjustmentRegistry.h"

#include <filesystem>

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

// Paketi doğrular ve özetini yazar (eklenti yazarları manifestin OZET satırına koyar).
int printDigest(const std::string& folderUtf8) {
    const std::filesystem::path folder(std::u8string(folderUtf8.begin(), folderUtf8.end()));
    Kplugin::Manifest manifest;
    std::string error;
    if (!Kplugin::PluginRegistry::validatePackage(folder, manifest, error)) {
        std::cerr << "Manifest hatalı: " << error << "\n";
        return 2;
    }
    std::string digest;
    if (!Kplugin::computePackageDigest(folder, digest, error)) {
        std::cerr << "Özet hesaplanamadı: " << error << "\n";
        return 2;
    }
    std::cout << manifest.id << " " << manifest.version.text() << "\n";
    std::cout << "OZET " << digest << "\n";
    if (!manifest.digest.empty()) {
        std::cout << (manifest.digest == digest ? "Manifestteki özet tutuyor.\n" : "Manifestteki özet TUTMUYOR.\n");
    }
    return 0;
}

// Kurulu eklentiler ve kayıt defterindeki ayarlar.
int listPlugins() {
    Krender::loadPlugins();
    const auto show = [](const std::filesystem::path& path) {
        const std::u8string text = path.u8string();
        return std::string(text.begin(), text.end());
    };
    std::cout << "Program klasörü: " << show(Kplugin::PluginRegistry::programFolder()) << "\n";
    std::cout << "Kullanıcı klasörü: " << show(Kplugin::PluginRegistry::userFolder()) << "\n";
    for (const Kplugin::PluginInfo& plugin : Kplugin::PluginRegistry::plugins()) {
        std::cout << "- " << plugin.manifest.id << " " << plugin.manifest.version.text() << " ["
                  << Kplugin::statusName(plugin.status) << ", " << Kplugin::tierName(plugin.manifest.tier) << ", "
                  << Kplugin::originName(plugin.origin) << "]" << (plugin.message.empty() ? "" : " " + plugin.message) << "\n";
    }
    std::cout << "Ayarlar:\n";
    for (const Krender::AdjustmentDefinition* definition : Krender::AdjustmentRegistry::all()) {
        std::cout << "  " << definition->id << " (" << definition->nameTr << "):";
        for (const Krender::ParameterDefinition& parameter : definition->parameters) std::cout << " " << parameter.key;
        std::cout << "\n";
    }
    std::cout << "İçerik:\n";
    for (const Kplugin::ContentItem& item : Kplugin::ContentRegistry::all()) {
        std::cout << "  " << item.kind << " " << item.id << " (" << item.nameTr << ")";
        if (item.kind == Kplugin::ContentKinds::PRESET) {
            Krender::AdjustmentPreset preset;
            std::string error;
            if (!Krender::AdjustmentPreset::load(item.file, preset, error)) {
                std::cout << " HATALI: " << error;
            } else {
                int missing = 0;
                for (const Krender::PresetAdjustment& step : preset.adjustments) {
                    if (Krender::AdjustmentRegistry::find(step.id) == nullptr) ++missing;
                }
                std::cout << ": " << preset.adjustments.size() << " ayar";
                if (missing > 0) std::cout << ", " << missing << " ayarın eklentisi yok";
            }
        }
        std::cout << "\n";
    }
    std::cout << "Arayüz:\n";
    for (const Kplugin::UiItem& item : Kplugin::UiContributionRegistry::all()) {
        static const char* points[] = {"MENU", "ALT_BAR", "PANEL", "SAYFA_ARASI", "DISA_AKTAR"};
        std::cout << "  " << points[static_cast<int>(item.point)] << " " << item.id << " (" << item.nameTr;
        if (!item.nameEn.empty()) std::cout << " / " << item.nameEn;
        std::cout << ")";
        if (!item.procedure.empty()) std::cout << " -> " << item.procedure;
        if (!item.extension.empty()) std::cout << " ." << item.extension;
        if (!item.iconName.empty()) std::cout << " ikon=" << item.iconName;
        if (!item.iconFile.empty()) std::cout << " ikon=dosya";
        for (const Kplugin::PanelControl& control : item.controls) {
            static const char* kinds[] = {"KAYDIRICI", "ANAHTAR", "METIN", "DUGME"};
            std::cout << "\n    " << kinds[static_cast<int>(control.kind)] << " " << control.key << " (" << control.nameTr;
            if (!control.nameEn.empty()) std::cout << " / " << control.nameEn;
            std::cout << ")";
            if (control.kind == Kplugin::ControlKind::SLIDER) {
                std::cout << " " << control.defaultNumber << " [" << control.minimum << ", " << control.maximum << "] "
                          << control.format;
            } else if (control.kind == Kplugin::ControlKind::TOGGLE) {
                std::cout << " " << control.defaultNumber;
            } else if (control.kind == Kplugin::ControlKind::TEXT) {
                std::cout << " \"" << control.defaultText << "\"";
            }
            if (!control.procedure.empty()) std::cout << " -> " << control.procedure;
        }
        std::cout << "\n";
    }
    return 0;
}

// Eklenti yönetimi komutları (GPU gerekmez). Kaynağı bekleyen komut eksikse 2.
int managePlugin(const std::string& command, const std::string& value) {
    Krender::loadPlugins();
    Kplugin::InstallResult result;
    if (command == "--eklenti-kur") {
        result = Kplugin::PluginInstaller::installFrom(std::filesystem::path(std::u8string(value.begin(), value.end())));
    } else if (command == "--eklenti-kaldir") {
        result = Kplugin::PluginInstaller::uninstall(value);
    } else {
        const bool off = command == "--eklenti-kapat";
        std::string error;
        result.ok = Kplugin::PluginRegistry::setSwitchedOff(value, off, error);
        result.message = result.ok ? value + (off ? " kapatıldı" : " açıldı") + " (yeniden başlatınca geçerli)" : error;
    }
    (result.ok ? std::cout : std::cerr) << (result.ok ? "" : "Hata: ") << result.message << "\n";
    return result.ok ? 0 : 2;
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
    bool listOnly = false;
    const std::vector<std::string> arguments = utf8Arguments(argc, argv);
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string& argument = arguments[i];
        if (argument == "--en") options.language = Kscript::Language::ENGLISH;
        else if (argument == "-h" || argument == "--help") help = true;
        else if (argument == "--eklenti-ozet") {
            if (i + 1 >= arguments.size()) {
                std::cerr << "--eklenti-ozet bir paket klasörü bekler.\n";
                return 2;
            }
            return printDigest(arguments[i + 1]);
        }
        else if (argument == "--eklenti-kur" || argument == "--eklenti-kaldir" || argument == "--eklenti-kapat" ||
                 argument == "--eklenti-ac") {
            if (i + 1 >= arguments.size()) {
                std::cerr << argument << (argument == "--eklenti-kur" ? " bir klasör ya da .zip bekler.\n" : " bir eklenti kimliği bekler.\n");
                return 2;
            }
            return managePlugin(argument, arguments[i + 1]);
        }
        else if (argument == "--eklentiler") listOnly = true;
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
    if ((script.empty() && !listOnly) || help) {
        std::cout << "Kullanim: KivilcimHeadless betik.kvlcm-betik [--en] [--gpu N]\n"
                     "          KivilcimHeadless --eklentiler\n"
                     "          KivilcimHeadless --eklenti-ozet <paket klasoru>\n"
                     "          KivilcimHeadless --eklenti-kur <klasor|zip>\n"
                     "          KivilcimHeadless --eklenti-kaldir|--eklenti-kapat|--eklenti-ac <kimlik>\n";
        return 2;
    }

    const bool english = options.language == Kscript::Language::ENGLISH;
    const Kcore::GpuSelection selection = Kcore::GpuCheck::select(Kcore::GpuPolicy::MOST_CAPABLE, gpu);
    if (!selection.ok()) {
        std::cerr << Kcore::GpuCheck::message(selection, english) << "\n";
        return 3;
    }
    std::cout << Kcore::GpuCheck::message(selection, english) << "\n";
    if (listOnly) return listPlugins();

    // Eklentiler (yerleşik ayarlar + program ve kullanıcı klasörleri) betikten önce yüklenir.
    Krender::loadPlugins();
    return Kheadless::ScriptRunner::runFile(script, options);
}
