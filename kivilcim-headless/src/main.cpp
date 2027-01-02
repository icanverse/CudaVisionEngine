// Kıvılcım başsız motor: betik dosyasını arayüz olmadan çalıştırır.
//
//   KivilcimHeadless betik.kvlcm-betik [--en] [--gpu N]
//   KivilcimHeadless --eklentiler               kurulu eklentileri ve ayarları listeler
//   KivilcimHeadless --eklenti-ozet <klasör>    paketi doğrular, manifestin OZET satırını yazar
//   KivilcimHeadless --eklenti-kur <klasör|zip> kullanıcı eklentisi olarak kurar
//   KivilcimHeadless --eklenti-kaldir <kimlik>  kullanıcı eklentisini çöp kutusuna taşır
//   KivilcimHeadless --eklenti-kapat <kimlik>   açılışta yüklenmesin (--eklenti-ac geri alır)
//   KivilcimHeadless --katalog-uret <eklentiler> <çıktı>
//                                               her eklentiyi zip'ler, katalog.kvlcm yazar (yayımlama)
//   KivilcimHeadless --katalog-oku [adres|dosya] katalogu indirip listeler (Keşfet'in gördüğü)
//   KivilcimHeadless --katalog-kur <kimlik> [adres|dosya]
//                                               katalogdan indirir, özetleri denetler, kurar
//   KivilcimHeadless --gecis-dene <eski görsel> <yeni görsel> <çıktı klasörü> [geçiş kimliği]
//                                               sayfa geçişlerini kare kare PNG yazar, uç kareleri denetler
//
//   KivilcimHeadless --olc <görsel> [istek] [yön] [güç]
//                                               görselin ölçümlerini yazar; istek verilirse (pozlama, kontrast,
//                                               otomatik ...) önerilen ayarları uygulayıp yeniden ölçer
//
//   KivilcimHeadless --istek <model> <dosya|cümle>
//                                               kuş yardımcının cümleden anladığını yazar (dosyada satır satır)
//
//   KivilcimHeadless --iste <model> <görsel> <cümle> [çıktı.png]
//                                               isteği görsele uygular (kuşun yaptığının aynısı)
//
// --en: önerilerin / üretilen adların dili İngilizce (komutlar her iki dilde
// de kabul edilir).
// --gpu N: N numaralı NVIDIA kartını kullan (varsayılan: en güçlü kart).
//
// Çıkış kodları: 0 başarı, 2 kullanım ya da betik hatası, 3 uygun GPU yok.

#include "Cuda/GpuCheck.h"
#include "Plugin/Catalog.h"
#include "Headless/ScriptRunner.h"
#include "Plugin/ContentRegistry.h"
#include "Plugin/FeatureRegistry.h"
#include "Plugin/PluginInstaller.h"
#include "Plugin/PluginRegistry.h"
#include "Plugin/UiContributionRegistry.h"
#include "Plugin/Sha256.h"
#include "Assistant/WishParser.h"
#include "Assistant/WishPlanner.h"
#include "EngineFactory/EngineFactory.cuh"
#include "Platform/Resources.h"
#include "Render/AdjustmentAdvisor.h"
#include "Render/AdjustmentPreset.h"
#include "Render/AdjustmentRegistry.h"
#include "Render/TransitionRegistry.h"
#include "Codegen/TransitionCodegen.h"
#include "Io/MaterialFile.h"
#include "Export/ImageExporter.h"
#include "Import/ImageReader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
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
    std::cout << "Geçişler:\n";
    for (const Krender::TransitionDefinition* transition : Krender::TransitionRegistry::all()) {
        std::cout << "  " << transition->id << " (" << transition->nameTr << ") " << transition->duration << " sn"
                  << (transition->directional ? ", yönlü" : "") << ", PPTX: "
                  << (transition->powerPoint.empty() ? "fade (karşılığı yok)" : transition->powerPoint) << "\n";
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
    std::cout << "Özellikler:\n";
    for (const Kplugin::FeatureItem& item : Kplugin::FeatureRegistry::all()) {
        std::cout << "  " << item.feature << " (" << Kplugin::FeatureRegistry::displayName(item.feature) << ") <- " << item.pluginId << "\n";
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

std::filesystem::path pathFromUtf8(const std::string& text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

// Yayımlama: eklentiler klasöründen zip'ler ve katalog (GPU gerekmez).
int buildCatalog(const std::string& plugins, const std::string& output) {
    std::string report;
    std::string error;
    if (!Kplugin::buildCatalog(pathFromUtf8(plugins), pathFromUtf8(output), report, error)) {
        std::cerr << "Katalog üretilemedi: " << error << "\n";
        return 2;
    }
    std::cout << report;
    return 0;
}

// Katalogu Keşfet'in okuduğu gibi okur; kaynak verilmezse varsayılan (KIVILCIM_KATALOG ya da depo).
int readCatalog(const std::string& source) {
    Kplugin::Catalog catalog;
    std::string error;
    std::vector<std::string> skipped;
    const std::string from = source.empty() ? Kplugin::catalogSource() : source;
    if (!Kplugin::fetchCatalog(from, catalog, error, &skipped)) {
        std::cerr << error << "\n";
        return 2;
    }
    std::cout << "Katalog: " << from << "\n";
    for (const Kplugin::CatalogEntry& entry : catalog.entries) {
        std::cout << "  " << entry.id << " " << entry.version.text() << "  " << entry.displayName() << "  ("
                  << Kplugin::tierKeyword(entry.tier) << ", " << entry.size << " bayt)\n";
        std::cout << "    " << Kplugin::resolveArchive(from, entry.archive) << "\n";
    }
    for (const std::string& line : skipped) std::cout << "  atlandı: " << line << "\n";
    std::cout << catalog.entries.size() << " eklenti\n";
    return 0;
}

// Keşfet'teki "Kur"un başsız karşılığı: indir, doğrula, kur.
int installFromCatalog(const std::string& id, const std::string& source) {
    Krender::loadPlugins();
    Kplugin::Catalog catalog;
    std::string error;
    const std::string from = source.empty() ? Kplugin::catalogSource() : source;
    if (!Kplugin::fetchCatalog(from, catalog, error)) {
        std::cerr << "Hata: " << error << "\n";
        return 2;
    }
    const Kplugin::CatalogEntry* entry = catalog.find(id);
    if (entry == nullptr) {
        std::cerr << "Hata: katalogda yok: " << id << "\n";
        return 2;
    }
    Kplugin::PackagePreview preview = Kplugin::fetchPackage(from, *entry, nullptr);
    if (!preview.valid) {
        std::cerr << "Hata: " << preview.error << "\n";
        return 2;
    }
    const Kplugin::InstallResult result = Kplugin::PluginInstaller::install(preview);
    (result.ok ? std::cout : std::cerr) << (result.ok ? "" : "Hata: ") << result.message << "\n";
    return result.ok ? 0 : 2;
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

// Geçişleri iki görsel arasında çizer: 0, 0.1 ... 1 kareleri PNG olur. Uç kareler sayfaların kendisi olmalıdır
// (yoksa gösterimde geçiş başlarken ya da biterken görüntü sıçrar).
void printAnalysis(const Krender::ImageAnalysis& a) {
    std::cout << std::fixed << std::setprecision(4)
              << "koyu " << a.darkest << " golge " << a.shadows << " orta " << a.median << " acik " << a.highlights
              << " parlak " << a.brightest << " kirpik_koyu " << a.clippedDark << " kirpik_parlak " << a.clippedBright
              << " doygunluk " << a.saturation << " notr " << a.neutralShare << " sicaklik " << a.warmth << " yesil " << a.green
              << " gurultu " << a.noise << " keskinlik " << a.sharpness << " sis " << a.haze
              << " egim " << a.tilt << " egim_guven " << a.tiltConfidence << "\n";
}

int measureImage(const std::vector<std::string>& arguments) {
    Krender::loadPlugins();
    std::string error;
    Kio::FloatImage image;
    if (!Kio::ImageReader::read(arguments[0], 3, true, image, error)) {
        std::cerr << "Görsel açılamadı: " << error << "\n";
        return 2;
    }
    EngineFactory engine(image.width, image.height, 3);
    engine.uploadFrameFloat(image.pixels.data());
    static_cast<void>(Krender::ImageAnalysis::compute(engine.getDeviceData(), image.width, image.height, 3));   // ısınma
    const auto start = std::chrono::steady_clock::now();
    const Krender::ImageAnalysis analysis = Krender::ImageAnalysis::compute(engine.getDeviceData(), image.width, image.height, 3);
    const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "sure_ms " << elapsed << "\n";
    printAnalysis(analysis);
    if (arguments.size() < 2) return 0;

    const auto wish = Krender::AdjustmentAdvisor::parse(arguments[1]);
    if (!wish) {
        std::cerr << "Bilinmeyen istek: " << arguments[1] << "\n";
        return 2;
    }
    const int direction = arguments.size() > 2 ? std::atoi(arguments[2].c_str()) : 1;
    const float strength = arguments.size() > 3 ? static_cast<float>(std::atof(arguments[3].c_str())) : 1.0f;
    const auto values = Krender::AdjustmentAdvisor::advise(analysis, *wish, direction, strength);
    for (std::size_t i = 0; i < values.size();) {
        const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(values[i].adjustment);
        if (definition == nullptr) {
            std::cerr << "Ayar yok: " << values[i].adjustment << "\n";
            return 2;
        }
        Krender::AdjustmentValues numbers = definition->neutralValues();
        const std::string id = values[i].adjustment;
        for (; i < values.size() && values[i].adjustment == id; ++i) {
            const int index = definition->parameterIndex(values[i].parameter);
            if (index < 0) return 2;
            numbers[index] = std::clamp(values[i].value, definition->parameters[index].minimum, definition->parameters[index].maximum);
            std::cout << "oneri " << id << " " << values[i].parameter << " " << numbers[index] << "\n";
        }
        if (!Krender::AdjustmentRegistry::apply(engine, id, numbers)) return 2;
    }
    if (values.empty()) std::cout << "oneri yok\n";
    printAnalysis(Krender::ImageAnalysis::compute(engine.getDeviceData(), image.width, image.height, 3));
    return 0;
}

int understandWishes(const std::string& modelPath, const std::string& textOrFile) {
    Krender::loadPlugins();
    const auto milliseconds = [](std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    std::string error;
    Kassist::FeatureCatalog catalog;
    Kassist::LanguageModel model;
    const auto loadStart = std::chrono::steady_clock::now();
    if (!catalog.load(Kcore::Resources::path("kus/ozellikler.kvlcm-kus"), error) ||
        !model.load(std::filesystem::path(std::u8string(modelPath.begin(), modelPath.end())), error)) {
        std::cerr << error << "\n";
        return 2;
    }
    catalog.loadPlugins();
    model.learn(catalog.pluginExamples());
    const double loading = milliseconds(loadStart);
    const Kassist::WishParser parser(catalog, model);
    std::vector<std::string> lines;
    if (std::ifstream file(std::filesystem::path(std::u8string(textOrFile.begin(), textOrFile.end()))); file) {
        for (std::string line; std::getline(file, line);) lines.push_back(line);
    } else {
        lines.push_back(textOrFile);
    }
    const auto start = std::chrono::steady_clock::now();
    for (const std::string& line : lines) {
        std::cout << "> " << line << "\n";
        for (const Kassist::Wish& wish : parser.parse(line)) {
            std::cout << "  " << wish.feature << (wish.certain() ? " emin " : " sor ") << wish.confidence << " yon " << wish.direction << " guc " << wish.strength
                      << " yuzde " << wish.percent << " renk " << (wish.color.empty() ? "-" : wish.color) << " aday";
            for (const Kassist::Wish::Candidate& candidate : wish.candidates) std::cout << " " << candidate.feature;
            std::cout << " | " << wish.text << "\n";
        }
    }
    std::cout << "yukleme_ms " << loading << " istek_ms " << milliseconds(start) / static_cast<double>(std::max<std::size_t>(lines.size(), 1)) << "\n";
    return 0;
}

// Kuşun yapacağının aynısı: cümleyi anlar, görseli ölçer, ayarları uygular.
int applyWishes(const std::string& modelPath, const std::string& imagePath, const std::string& text, const std::string& outputPath) {
    Krender::loadPlugins();
    std::string error;
    Kassist::FeatureCatalog catalog;
    Kassist::LanguageModel model;
    Kio::FloatImage image;
    if (!catalog.load(Kcore::Resources::path("kus/ozellikler.kvlcm-kus"), error) ||
        !model.load(std::filesystem::path(std::u8string(modelPath.begin(), modelPath.end())), error) ||
        !Kio::ImageReader::read(imagePath, 3, true, image, error)) {
        std::cerr << error << "\n";
        return 2;
    }
    catalog.loadPlugins();
    model.learn(catalog.pluginExamples());
    EngineFactory engine(image.width, image.height, 3);
    engine.uploadFrameFloat(image.pixels.data());
    const auto measure = [&] { return Krender::ImageAnalysis::compute(engine.getDeviceData(), image.width, image.height, 3); };
    const Krender::ImageAnalysis analysis = measure();
    for (const Kassist::Wish& wish : Kassist::WishPlanner::suggest(analysis)) std::cout << "kusur " << wish.feature << " " << wish.direction << "\n";

    std::vector<Kassist::Wish> wishes;
    for (Kassist::Wish& wish : Kassist::WishParser(catalog, model).parse(text)) {
        if (wish.certain()) wishes.push_back(std::move(wish));
        else std::cout << "sorulur: " << wish.text << "\n";
    }
    const Kassist::Plan plan = Kassist::WishPlanner::plan(wishes, catalog, analysis);
    static constexpr const char* RESULTS[] = {"uygulandi", "acilir", "gerek_yok", "eklenti_yok", "yapilamaz"};
    for (const Kassist::Plan::Outcome& outcome : plan.outcomes) {
        std::cout << "sonuc " << outcome.wish.feature << " " << RESULTS[static_cast<int>(outcome.result)] << "\n";
    }
    if (!plan.openAdjustment.empty()) std::cout << "ayar_ac " << plan.openAdjustment << "\n";
    if (!plan.tool.empty()) std::cout << "arac_ac " << plan.tool << "\n";
    for (const Kassist::Plan::Step& step : plan.steps) {
        const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(step.adjustment.id);
        Krender::AdjustmentValues values = definition->neutralValues();
        std::cout << "ayar " << step.adjustment.id;
        for (const Krender::PresetAdjustment::Value& value : step.adjustment.values) {
            const int index = definition->parameterIndex(value.key);
            if (index < 0) return 2;
            if (value.text.empty()) values[index] = value.number;
            else values.setText(index, value.text);
            std::cout << " " << value.key << "=" << value.number;
        }
        std::cout << "\n";
        if (!Krender::AdjustmentRegistry::apply(engine, step.adjustment.id, values)) return 2;
    }
    const Krender::ImageAnalysis after = measure();
    std::cout << "medyan " << analysis.median << " > " << after.median << "  doygunluk " << analysis.saturation << " > " << after.saturation
              << "  sicaklik " << analysis.warmth << " > " << after.warmth << "\n";
    if (outputPath.empty()) return 0;

    const std::size_t count = static_cast<std::size_t>(image.width) * image.height;
    std::vector<float> rgb(count * 3), rgba(count * 4, 1.0f);
    engine.downloadFrameFloat(rgb.data());
    for (std::size_t i = 0; i < count; ++i) std::copy_n(rgb.data() + i * 3, 3, rgba.data() + i * 4);
    if (Kio::ImageExporter::exportImage(rgba, image.width, image.height, {}, Kio::ExportFormat::PNG, image.width, image.height, 95, false,
                                        72, outputPath, error)) return 0;
    std::cerr << error << "\n";
    return 2;
}

// Geçiş grafiğini kurulabilir eklenti klasörüne çevirir.
int exportTransition(const std::string& graphPath, const std::string& folderUtf8, const std::string& pluginId) {
    if (!Kplugin::isValidPluginId(pluginId)) {
        std::cerr << "Geçersiz eklenti kimliği: " << pluginId << "\n";
        return 2;
    }
    Knode::NodeGraph graph;
    std::vector<std::string> errors;
    const bool loaded = Knode::MaterialFile::load(graphPath, graph, errors);
    for (const std::string& error : errors) std::cerr << graphPath << ": " << error << "\n";
    if (!loaded || graph.context != Knode::GraphContext::TRANSITION) {
        std::cerr << "Geçiş grafiği değil (CONTEXT gecis): " << graphPath << "\n";
        return 2;
    }
    using Codegen = Knode::TransitionCodegen;
    const Codegen::Package package = Codegen::package(graph, pluginId, {});
    const std::filesystem::path folder(std::u8string(folderUtf8.begin(), folderUtf8.end()));
    const std::pair<const char*, const std::string*> files[] = {
        {Kplugin::MANIFEST_FILE, &package.manifest}, {Codegen::KERNEL_FILE, &package.kernel}, {Codegen::GRAPH_FILE, &package.graph}};
    for (const auto& [name, text] : files) {
        std::error_code code;
        std::filesystem::create_directories((folder / name).parent_path(), code);
        std::ofstream file(folder / name, std::ios::binary | std::ios::trunc);
        file.write(text->data(), static_cast<std::streamsize>(text->size()));
        if (!file) {
            std::cerr << "Yazılamadı: " << name << "\n";
            return 2;
        }
    }
    return 0;
}

int tryTransitions(const std::string& fromPath, const std::string& toPath, const std::string& folderUtf8, const std::string& only) {
    Krender::loadPlugins();
    std::string error;
    std::vector<unsigned char> images[2];
    int widths[2]{};
    int heights[2]{};
    Krender::TransitionRenderer renderer;
    for (int i = 0; i < 2; ++i) {
        Kio::FloatImage image;
        if (!Kio::ImageReader::read(i == 0 ? fromPath : toPath, 4, true, image, error)) {
            std::cerr << "Görsel açılamadı: " << error << "\n";
            return 2;
        }
        images[i].resize(image.pixels.size());
        std::transform(image.pixels.begin(), image.pixels.end(), images[i].begin(), [](float value) {
            return static_cast<unsigned char>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
        });
        widths[i] = image.width;
        heights[i] = image.height;
        const auto slot = i == 0 ? Krender::TransitionRenderer::Slot::FROM : Krender::TransitionRenderer::Slot::TO;
        if (!renderer.setImage(slot, images[i].data(), image.width, image.height)) return 3;
    }
    const std::filesystem::path folder(std::u8string(folderUtf8.begin(), folderUtf8.end()));
    std::error_code code;
    std::filesystem::create_directories(folder, code);

    const auto milliseconds = [](std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    int tried = 0;
    int failed = 0;
    for (const Krender::TransitionDefinition* transition : Krender::TransitionRegistry::all()) {
        if (!only.empty() && transition->id != only) continue;
        ++tried;
        const auto compileStart = std::chrono::steady_clock::now();
        if (!transition->prepare()) {
            const std::optional<Kplugin::PluginInfo> plugin = Kplugin::PluginRegistry::find(transition->pluginId);
            std::cout << transition->id << ": HATA " << (plugin ? plugin->message : "") << "\n";
            ++failed;
            continue;
        }
        const double compile = milliseconds(compileStart);

        Krender::TransitionFrame frame;
        frame.values = transition->defaultValues();
        std::vector<unsigned char> pixels;
        // Uç kareler: kare boyutu sayfanınkiyle aynıyken birebir çıkmalı.
        double difference[2]{};
        bool ok = true;
        for (int i = 0; i < 2 && ok; ++i) {
            for (int direction = 0; direction < (transition->directional ? 4 : 1) && ok; ++direction) {
                frame.width = widths[i];
                frame.height = heights[i];
                frame.progress = static_cast<float>(i);
                frame.seconds = frame.progress * transition->duration;
                frame.direction = static_cast<Krender::TransitionDirection>(direction);
                ok = renderer.renderToMemory(*transition, frame, pixels);
                double sum = 0.0;
                for (std::size_t p = 0; ok && p < pixels.size(); ++p) {
                    if (p % 4 != 3) sum += std::abs(static_cast<int>(pixels[p]) - static_cast<int>(images[i][p]));
                }
                difference[i] = std::max(difference[i], sum / (static_cast<double>(pixels.size()) * 0.75));
            }
        }
        frame.width = widths[0];
        frame.height = heights[0];
        frame.direction = Krender::TransitionDirection::LEFT;
        double slowest = 0.0;
        // PNG'ler bakmak içindir: uzun kenar en çok 960 (tam boy yazmak denemeyi dakikaya çıkarır).
        const double shrink = std::min(1.0, 960.0 / std::max(frame.width, frame.height));
        const int outputWidth = std::max(1, static_cast<int>(std::lround(frame.width * shrink)));
        const int outputHeight = std::max(1, static_cast<int>(std::lround(frame.height * shrink)));
        const std::string name = transition->id.substr(transition->id.find('/') + 1);
        for (int step = 0; step <= 10 && ok; ++step) {
            frame.progress = static_cast<float>(step) / 10.0f;
            frame.seconds = frame.progress * transition->duration;
            double gpu = 0.0;
            ok = renderer.renderToMemory(*transition, frame, pixels, &gpu);
            slowest = std::max(slowest, gpu);
            if (!ok) break;
            std::vector<float> rgba(pixels.size());
            std::transform(pixels.begin(), pixels.end(), rgba.begin(), [](unsigned char value) { return value / 255.0f; });
            const std::u8string file = (folder / (name + (step < 10 ? "_0" : "_") + std::to_string(step) + ".png")).u8string();
            ok = Kio::ImageExporter::exportImage(rgba, frame.width, frame.height, {}, Kio::ExportFormat::PNG, outputWidth,
                                                 outputHeight, 95, false, 72, std::string(file.begin(), file.end()), error);
            if (!ok) std::cerr << error << "\n";
        }
        const bool endpoints = difference[0] < 1.0 && difference[1] < 1.0;
        if (!ok || !endpoints) ++failed;
        std::cout << transition->id << ": " << (!ok ? "HATA" : endpoints ? "tamam" : "UÇ KARE FARKLI") << " (derleme "
                  << static_cast<int>(compile) << " ms, en yavaş kare " << slowest << " ms, uç farkı "
                  << difference[0] << " / " << difference[1] << ")\n";
    }
    if (tried == 0) {
        std::cerr << (only.empty() ? std::string("Kurulu geçiş yok.") : "Geçiş bulunamadı: " + only) << "\n";
        return 2;
    }
    return failed == 0 ? 0 : 2;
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
        else if (argument == "--katalog-uret") {
            if (i + 2 >= arguments.size()) {
                std::cerr << "--katalog-uret bir eklentiler klasörü ve bir çıktı klasörü bekler.\n";
                return 2;
            }
            return buildCatalog(arguments[i + 1], arguments[i + 2]);
        }
        else if (argument == "--katalog-kur") {
            if (i + 1 >= arguments.size()) {
                std::cerr << "--katalog-kur bir eklenti kimliği bekler.\n";
                return 2;
            }
            return installFromCatalog(arguments[i + 1], i + 2 < arguments.size() ? arguments[i + 2] : "");
        }
        else if (argument == "--katalog-oku") {
            return readCatalog(i + 1 < arguments.size() ? arguments[i + 1] : "");
        }
        else if (argument == "--eklentiler") listOnly = true;
        else if (argument == "--olc") {
            if (i + 1 >= arguments.size()) {
                std::cerr << "--olc bir görsel bekler.\n";
                return 2;
            }
            const Kcore::GpuSelection selection = Kcore::GpuCheck::select(Kcore::GpuPolicy::MOST_CAPABLE, gpu);
            if (!selection.ok()) {
                std::cerr << Kcore::GpuCheck::message(selection, false) << "\n";
                return 3;
            }
            return measureImage({arguments.begin() + static_cast<std::ptrdiff_t>(i) + 1, arguments.end()});
        }
        else if (argument == "--istek") {
            if (i + 2 >= arguments.size()) {
                std::cerr << "--istek bir model dosyası ve bir cümle ya da metin dosyası bekler.\n";
                return 2;
            }
            return understandWishes(arguments[i + 1], arguments[i + 2]);
        }
        else if (argument == "--iste") {
            if (i + 3 >= arguments.size()) {
                std::cerr << "--iste bir model dosyası, bir görsel ve bir cümle bekler.\n";
                return 2;
            }
            const Kcore::GpuSelection selection = Kcore::GpuCheck::select(Kcore::GpuPolicy::MOST_CAPABLE, gpu);
            if (!selection.ok()) {
                std::cerr << Kcore::GpuCheck::message(selection, false) << "\n";
                return 3;
            }
            return applyWishes(arguments[i + 1], arguments[i + 2], arguments[i + 3], i + 4 < arguments.size() ? arguments[i + 4] : "");
        }
        else if (argument == "--gecis-uret") {
            if (i + 3 >= arguments.size()) {
                std::cerr << "--gecis-uret bir geçiş grafiği, bir çıktı klasörü ve bir eklenti kimliği bekler.\n";
                return 2;
            }
            return exportTransition(arguments[i + 1], arguments[i + 2], arguments[i + 3]);
        }
        else if (argument == "--gecis-dene") {
            if (i + 3 >= arguments.size()) {
                std::cerr << "--gecis-dene iki görsel ve bir çıktı klasörü bekler.\n";
                return 2;
            }
            const Kcore::GpuSelection selection = Kcore::GpuCheck::select(Kcore::GpuPolicy::MOST_CAPABLE, gpu);
            if (!selection.ok()) {
                std::cerr << Kcore::GpuCheck::message(selection, false) << "\n";
                return 3;
            }
            return tryTransitions(arguments[i + 1], arguments[i + 2], arguments[i + 3],
                                  i + 4 < arguments.size() ? arguments[i + 4] : "");
        }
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
                     "          KivilcimHeadless --olc <gorsel> [istek] [yon] [guc]\n"
                     "          KivilcimHeadless --istek <model> <cumle|dosya>\n"
                     "          KivilcimHeadless --iste <model> <gorsel> <cumle> [cikti.png]\n"
                     "          KivilcimHeadless --eklenti-kur <klasor|zip>\n"
                     "          KivilcimHeadless --eklenti-kaldir|--eklenti-kapat|--eklenti-ac <kimlik>\n"
                     "          KivilcimHeadless --katalog-uret <eklentiler klasoru> <cikti klasoru>\n"
                     "          KivilcimHeadless --katalog-oku [adres|dosya]\n"
                     "          KivilcimHeadless --katalog-kur <kimlik> [adres|dosya]\n"
                     "          KivilcimHeadless --gecis-dene <eski gorsel> <yeni gorsel> <cikti klasoru> [gecis kimligi]\n"
                     "          KivilcimHeadless --gecis-uret <grafik> <cikti klasoru> <eklenti kimligi>\n";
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
