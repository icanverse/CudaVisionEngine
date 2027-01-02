#include "Inference/ModelStore.h"

#include "Platform/Locale.h"
#include "Plugin/Sha256.h"

#include <cstdlib>
#include <fstream>
#include <system_error>
#include <vector>

using Kcore::tr;

namespace Kinfer {

namespace fs = std::filesystem;

namespace {

fs::path environmentPath(const char* name) {
#ifdef _WIN32
    const std::wstring wide(name, name + std::char_traits<char>::length(name));
    if (const wchar_t* value = _wgetenv(wide.c_str()); value != nullptr && *value != L'\0') return fs::path(value);
#else
    if (const char* value = std::getenv(name); value != nullptr && *value != '\0') return fs::path(value);
#endif
    return {};
}

fs::path folder() {
    if (const fs::path custom = environmentPath("KIVILCIM_MODELLER"); !custom.empty()) return custom;
#ifdef _WIN32
    if (const fs::path local = environmentPath("LOCALAPPDATA"); !local.empty()) return local / "Sirca" / "modeller";
#else
    if (const fs::path home = environmentPath("HOME"); !home.empty()) return home / ".local" / "share" / "sirca" / "modeller";
#endif
    return {};
}

std::string digest(const fs::path& file, const std::atomic<bool>& cancel) {
    std::ifstream stream(file, std::ios::binary);
    if (!stream) return {};
    Kplugin::Sha256 hash;
    std::vector<char> buffer(1 << 20);
    while (stream && !cancel) {
        stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        hash.update(buffer.data(), static_cast<std::size_t>(stream.gcount()));
    }
    return cancel ? std::string() : hash.finishHex();
}

} // namespace

const ModelInfo& ModelStore::subject() {
    // Kaynak: huggingface.co/onnx-community/BiRefNet_lite-ONNX (de15b22), onnx/model_fp16.onnx, değiştirilmeden.
    static constexpr ModelInfo model{
        "birefnet_lite_fp16.onnx",
        "https://github.com/icanverse/K-v-lc-m-Plugins/releases/download/models-1/birefnet_lite_fp16.onnx",
        "d39b897ceb16ae654c1731f3dba0cf9b368d9cae74b5a57459b455cc8bfec402",
        114538221ull,
        "BiRefNet_lite",
        "MIT"};
    return model;
}

const ModelInfo& ModelStore::depth() {
    // Kaynak: huggingface.co/onnx-community/depth-anything-v2-small (4472b73), onnx/model_fp16.onnx, değiştirilmeden.
    static constexpr ModelInfo model{
        "depth_anything_v2_small_fp16.onnx",
        "https://github.com/icanverse/K-v-lc-m-Plugins/releases/download/models-1/depth_anything_v2_small_fp16.onnx",
        "2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04",
        49642442ull,
        "Depth Anything V2 Small",
        "Apache-2.0"};
    return model;
}

std::span<const ModelInfo* const> ModelStore::all() {
    static const ModelInfo* const models[] = {&subject(), &depth()};
    return models;
}

bool ModelStore::uninstall(const ModelInfo& model, std::string& error) {
    const fs::path file = path(model);
    std::error_code code;
    if (file.empty() || fs::remove(file, code) || !code) return true;
    error = tr("Model kaldırılamadı: ") + code.message();
    return false;
}

fs::path ModelStore::path(const ModelInfo& model) {
    const fs::path base = folder();
    return base.empty() ? base : base / model.file;
}

bool ModelStore::installed(const ModelInfo& model) {
    std::error_code error;
    const fs::path file = path(model);
    return !file.empty() && fs::file_size(file, error) == model.bytes && !error;
}

bool ModelStore::install(const ModelInfo& model, Kplugin::DownloadProgress& progress, std::string& error) {
    const fs::path target = path(model);
    if (target.empty()) {
        error = tr("Model klasörü bulunamadı.");
        return false;
    }
    std::error_code code;
    fs::create_directories(target.parent_path(), code);
    if (const fs::space_info space = fs::space(target.parent_path(), code); !code && space.available < model.bytes + (64ull << 20)) {
        error = tr("Diskte yeterli yer yok.");
        return false;
    }
    std::string source = model.url;
    if (const fs::path local = environmentPath("KIVILCIM_MODEL_KAYNAGI"); !local.empty()) {
        const std::u8string text = (local / model.file).u8string();
        source.assign(text.begin(), text.end());
    }
    fs::path incoming = target;
    incoming += ".indirilen";       // özeti denetlenmemiş dosya model adını almaz
    if (!Kplugin::download(source, incoming, model.bytes, &progress, error)) return false;
    if (digest(incoming, progress.cancel) != model.sha256) {
        if (!progress.cancel) error = tr("İnen model dosyası doğrulanamadı. Yeniden deneyin.");
        fs::remove(incoming, code);
        return false;
    }
    fs::rename(incoming, target, code);
    if (code) {
        error = tr("Model dosyası yerine konamadı: ") + code.message();
        return false;
    }
    return true;
}

} // namespace Kinfer
