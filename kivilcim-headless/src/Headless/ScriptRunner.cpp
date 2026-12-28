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

std::string toUtf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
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

    if (!options.baseDirectory.empty()) {
        callbacks.resolvePath = [base = fromUtf8(options.baseDirectory)](const std::string& path, bool, std::string& resolved, std::string&) {
            const std::filesystem::path file = fromUtf8(path);
            resolved = path.empty() || file.is_absolute() ? path : toUtf8((base / file).lexically_normal());
            return true;
        };
    }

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
