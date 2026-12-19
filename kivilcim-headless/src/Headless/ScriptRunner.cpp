#include "Headless/ScriptRunner.h"
#include "Headless/CudaImageBackend.h"
#include "Text/FontCatalog.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <system_error>

namespace Kheadless {

namespace {

std::filesystem::path fromUtf8(const std::string& text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

// Çalışma klasörünü geçici olarak değiştirir (göreli yollar betiğe göre çözülsün).
class ScopedDirectory {
public:
    explicit ScopedDirectory(const std::filesystem::path& directory) {
        std::error_code error;
        previous = std::filesystem::current_path(error);
        if (!directory.empty()) std::filesystem::current_path(directory, error);
    }
    ~ScopedDirectory() {
        std::error_code error;
        if (!previous.empty()) std::filesystem::current_path(previous, error);
    }
private:
    std::filesystem::path previous;
};

} // namespace

int ScriptRunner::runFile(const std::string& scriptPathUtf8, const Options& options) {
    const std::filesystem::path path = fromUtf8(scriptPathUtf8);
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        (options.log ? options.log : [](const std::string& line) { std::cout << line << "\n"; })(
            "Betik okunamadı: " + scriptPathUtf8);
        return 2;
    }
    const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    {
        // Gömülü Inter (lib-assets) başlangıç klasörüne göredir; betik klasörüne geçmeden sabitlenir.
        std::error_code error;
        static const bool assetRootSet = (Kutil::FontCatalog::setAssetRoot(std::filesystem::current_path(error)), true);
        (void)assetRootSet;
    }
    ScopedDirectory directory(path.parent_path());
    return runSource(source, scriptPathUtf8, options);
}

int ScriptRunner::runSource(const std::string& source, const std::string& displayName, const Options& options) {
    const auto log = options.log ? options.log : [](const std::string& line) { std::cout << line << std::endl; };

    CudaImageBackend backend;
    Kscript::Interpreter::Callbacks callbacks;
    callbacks.print = log;
    callbacks.cancelled = options.cancelled;
    callbacks.progress = [&log](int done, int total, const std::string& file) {
        if (!file.empty()) log("[" + std::to_string(done + 1) + "/" + std::to_string(total) + "] " + file);
    };

    const auto start = std::chrono::steady_clock::now();
    Kscript::Interpreter interpreter(backend, callbacks);
    const Kscript::Interpreter::Result result = interpreter.run(source, options.language);

    for (const Kscript::Diagnostic& diagnostic : result.diagnostics) {
        log(displayName + ":" + std::to_string(diagnostic.range.line + 1) + ":" + std::to_string(diagnostic.range.column + 1) +
            (diagnostic.severity == Kscript::Severity::FAILURE ? ": hata: " : ": uyarı: ") + diagnostic.message);
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (result.success) {
        log("Bitti: " + std::to_string(result.processedImages) + " resim, " + std::to_string(seconds).substr(0, 5) + " sn");
    }
    return result.success ? 0 : 1;
}

} // namespace Kheadless
