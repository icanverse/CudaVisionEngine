#include "Render/CubeLut.h"

#include "EngineFactory/EngineFactory.cuh"
#include "Plugin/ContentRegistry.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string_view>
#include <system_error>

namespace Krender {

namespace {

constexpr const char* USER_PREFIX = "kullanici/";
constexpr int ONE_DIMENSIONAL_TARGET = 65;            // 1B tablo bu boyutta 3B'ye çevrilir
constexpr std::uintmax_t MAX_FILE_SIZE = 256ull << 20;

std::string utf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

std::filesystem::path fromUtf8(const std::string& text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

bool isBlank(char c) { return c == ' ' || c == '\t'; }

std::vector<std::string_view> words(std::string_view line) {
    std::vector<std::string_view> result;
    std::size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && isBlank(line[i])) ++i;
        const std::size_t start = i;
        while (i < line.size() && !isBlank(line[i])) ++i;
        if (i > start) result.push_back(line.substr(start, i - start));
    }
    return result;
}

bool readNumber(std::string_view word, float& value) {
    if (!word.empty() && word.front() == '+') word.remove_prefix(1);
    const auto result = std::from_chars(word.data(), word.data() + word.size(), value);
    return result.ec == std::errc() && result.ptr == word.data() + word.size() && std::isfinite(value);
}

bool readTriple(const std::vector<std::string_view>& tokens, std::size_t from, float* out) {
    if (tokens.size() != from + 3) return false;
    return readNumber(tokens[from], out[0]) && readNumber(tokens[from + 1], out[1]) && readNumber(tokens[from + 2], out[2]);
}

struct LibraryState {
    struct Entry {
        std::shared_ptr<const CubeLut> lut;
        std::string error;
        std::filesystem::file_time_type time;
        std::uintmax_t size = 0;
        std::chrono::steady_clock::time_point checked;
    };
    std::mutex mutex;
    std::map<std::string, Entry> cache;               // mutlak yol → tablo
};

LibraryState& state() {
    static LibraryState instance;
    return instance;
}

bool readFile(const std::filesystem::path& file, std::string& text, std::string& error) {
    std::error_code code;
    const std::uintmax_t size = std::filesystem::file_size(file, code);
    if (code) {
        error = "LUT dosyası bulunamadı: " + utf8(file.filename());
        return false;
    }
    if (size > MAX_FILE_SIZE) {
        error = "LUT dosyası çok büyük";
        return false;
    }
    std::ifstream stream(file, std::ios::binary);
    if (!stream) {
        error = "LUT dosyası açılamadı: " + utf8(file.filename());
        return false;
    }
    text.resize(static_cast<std::size_t>(size));
    stream.read(text.data(), static_cast<std::streamsize>(size));
    text.resize(static_cast<std::size_t>(stream.gcount()));
    return true;
}

} // namespace

// ------------------------------------------------------------------ dosya biçimi
bool CubeLut::parse(const std::string& text, CubeLut& out, std::string& error) {
    out = CubeLut{};
    std::string_view rest(text);
    if (rest.substr(0, 3) == "\xEF\xBB\xBF") rest.remove_prefix(3);
    bool oneDimensional = false;
    int lineNumber = 0;
    const auto fail = [&](const std::string& message) {
        error = std::to_string(lineNumber) + ". satır: " + message;
        out = CubeLut{};
        return false;
    };
    while (!rest.empty()) {
        const std::size_t end = rest.find('\n');
        std::string_view line = rest.substr(0, end);
        rest = end == std::string_view::npos ? std::string_view{} : rest.substr(end + 1);
        ++lineNumber;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        const std::vector<std::string_view> tokens = words(line);
        if (tokens.empty() || tokens.front().front() == '#') continue;
        const std::string_view word = tokens.front();
        const char first = word.front();
        const bool numeric = (first >= '0' && first <= '9') || first == '-' || first == '+' || first == '.';
        if (numeric) {
            float color[3];
            if (out.size == 0) return fail("renk satırlarından önce LUT_3D_SIZE olmalı");
            if (!readTriple(tokens, 0, color)) return fail("üç sayı bekleniyor");
            out.values.insert(out.values.end(), color, color + 3);
        } else if (word == "TITLE") {
            const std::size_t open = line.find('"');
            const std::size_t close = line.rfind('"');
            if (open != std::string_view::npos && close > open) out.title = std::string(line.substr(open + 1, close - open - 1));
        } else if (word == "LUT_3D_SIZE" || word == "LUT_1D_SIZE") {
            int size = 0;
            if (tokens.size() != 2 || std::from_chars(tokens[1].data(), tokens[1].data() + tokens[1].size(), size).ec != std::errc()) {
                return fail("tablo boyutu okunamadı");
            }
            if (out.size != 0) return fail("tablo boyutu iki kez yazılmış");
            oneDimensional = word == "LUT_1D_SIZE";
            const int limit = oneDimensional ? 65536 : MAX_SIZE;
            if (size < 2 || size > limit) return fail("tablo boyutu 2 ile " + std::to_string(limit) + " arasında olmalı");
            out.size = size;
            out.values.reserve(oneDimensional ? static_cast<std::size_t>(size) * 3 : static_cast<std::size_t>(size) * size * size * 3);
        } else if (word == "DOMAIN_MIN") {
            if (!readTriple(tokens, 1, out.domainMin)) return fail("DOMAIN_MIN üç sayı ister");
        } else if (word == "DOMAIN_MAX") {
            if (!readTriple(tokens, 1, out.domainMax)) return fail("DOMAIN_MAX üç sayı ister");
        } else if (word == "LUT_3D_INPUT_RANGE" || word == "LUT_1D_INPUT_RANGE") {
            float low = 0.0f, high = 1.0f;
            if (tokens.size() != 3 || !readNumber(tokens[1], low) || !readNumber(tokens[2], high)) return fail("giriş aralığı iki sayı ister");
            std::fill(out.domainMin, out.domainMin + 3, low);
            std::fill(out.domainMax, out.domainMax + 3, high);
        }
        // Diğer anahtar sözcükler (programa özel satırlar) yok sayılır.
    }
    const std::size_t entries = out.values.size() / 3;
    const std::size_t expected = oneDimensional ? static_cast<std::size_t>(out.size)
                                                : static_cast<std::size_t>(out.size) * out.size * out.size;
    if (out.size == 0) return fail("bu dosya bir .cube LUT değil (LUT_3D_SIZE yok)");
    if (entries != expected) {
        return fail("tabloda " + std::to_string(expected) + " renk olmalı, " + std::to_string(entries) + " var");
    }
    for (int c = 0; c < 3; ++c) {
        if (!(out.domainMin[c] < out.domainMax[c])) return fail("giriş aralığı geçersiz");
    }

    if (oneDimensional) {
        // Her kanalın eğrisi kendi ekseninde örneklenir.
        const int source = out.size;
        const int size = std::min(ONE_DIMENSIONAL_TARGET, MAX_SIZE);
        const auto sample = [&](int channel, int index) {
            const float position = static_cast<float>(index) / static_cast<float>(size - 1) * static_cast<float>(source - 1);
            const int low = std::min(static_cast<int>(position), source - 2);
            const float amount = position - static_cast<float>(low);
            return out.values[static_cast<std::size_t>(low) * 3 + channel] * (1.0f - amount) +
                   out.values[static_cast<std::size_t>(low + 1) * 3 + channel] * amount;
        };
        std::vector<float> cube;
        cube.reserve(static_cast<std::size_t>(size) * size * size * 3);
        for (int b = 0; b < size; ++b) {
            for (int g = 0; g < size; ++g) {
                for (int r = 0; r < size; ++r) {
                    cube.push_back(sample(0, r));
                    cube.push_back(sample(1, g));
                    cube.push_back(sample(2, b));
                }
            }
        }
        out.values = std::move(cube);
        out.size = size;
    }
    return true;
}

bool CubeLut::load(const std::filesystem::path& file, CubeLut& out, std::string& error) {
    std::string text;
    out = CubeLut{};
    return readFile(file, text, error) && parse(text, out, error);
}

bool CubeLut::save(const std::filesystem::path& file, std::string& error) const {
    if (size < 2 || values.size() != static_cast<std::size_t>(size) * size * size * 3) {
        error = "kaydedilecek tablo boş";
        return false;
    }
    std::string text = "# Sırça\n";
    std::string safeTitle = title;
    std::replace_if(safeTitle.begin(), safeTitle.end(), [](char c) { return c == '"' || c == '\n' || c == '\r'; }, ' ');
    if (!safeTitle.empty()) text += "TITLE \"" + safeTitle + "\"\n";
    text += "LUT_3D_SIZE " + std::to_string(size) + "\n";
    char line[96];
    std::snprintf(line, sizeof(line), "DOMAIN_MIN %g %g %g\nDOMAIN_MAX %g %g %g\n\n", domainMin[0], domainMin[1], domainMin[2],
                  domainMax[0], domainMax[1], domainMax[2]);
    text += line;
    text.reserve(text.size() + values.size() * 10);
    for (std::size_t i = 0; i < values.size(); i += 3) {
        std::snprintf(line, sizeof(line), "%.6f %.6f %.6f\n", values[i], values[i + 1], values[i + 2]);
        text += line;
    }
    std::error_code code;
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path(), code);
    std::ofstream stream(file, std::ios::binary | std::ios::trunc);
    if (!stream || !stream.write(text.data(), static_cast<std::streamsize>(text.size())) || !stream.flush()) {
        error = "LUT yazılamadı: " + utf8(file.filename());
        return false;
    }
    return true;
}

std::vector<float> CubeLut::latticeImage(int size) {
    size = std::clamp(size, 2, MAX_SIZE);
    std::vector<float> image;
    image.reserve(static_cast<std::size_t>(size) * size * size * 3);
    const float step = 1.0f / static_cast<float>(size - 1);
    for (int b = 0; b < size; ++b) {
        for (int g = 0; g < size; ++g) {
            for (int r = 0; r < size; ++r) {
                image.push_back(static_cast<float>(r) * step);
                image.push_back(static_cast<float>(g) * step);
                image.push_back(static_cast<float>(b) * step);
            }
        }
    }
    return image;
}

bool CubeLut::fromLattice(const std::vector<float>& rgb, int width, int height, CubeLut& out, std::string& error) {
    out = CubeLut{};
    if (height < 2 || height > MAX_SIZE || width != height * height ||
        rgb.size() != static_cast<std::size_t>(width) * height * 3) {
        error = "bu resim bir LUT kafesi değil (genişlik, yüksekliğin karesi olmalı)";
        return false;
    }
    out.size = height;
    out.values = rgb;
    return true;
}

// ------------------------------------------------------------------ kitaplık
std::filesystem::path LutLibrary::userFolder() {
#ifdef _WIN32
    const wchar_t* home = _wgetenv(L"USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    return home == nullptr ? std::filesystem::path() : std::filesystem::path(home) / "Documents" / "KivilcimProjects" / "LUTlar";
}

std::vector<LutItem> LutLibrary::list() {
    std::vector<LutItem> items;
    for (const Kplugin::ContentItem& content : Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::LUT)) {
        items.push_back({content.id, content.nameTr, content.nameEn, content.pluginId, content.file});
    }
    const std::filesystem::path folder = userFolder();
    if (folder.empty()) return items;
    std::vector<LutItem> own;
    std::error_code error;
    for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
        std::string extension = utf8(it->path().extension());
        std::transform(extension.begin(), extension.end(), extension.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; });
        if (extension != ".cube") continue;
        own.push_back({USER_PREFIX + utf8(it->path().filename()), utf8(it->path().stem()), {}, {}, it->path()});
    }
    std::sort(own.begin(), own.end(), [](const LutItem& a, const LutItem& b) { return a.nameTr < b.nameTr; });
    items.insert(items.end(), std::make_move_iterator(own.begin()), std::make_move_iterator(own.end()));
    return items;
}

bool LutLibrary::isLibraryReference(const std::string& reference) {
    if (reference.rfind(USER_PREFIX, 0) == 0) return true;
    const std::vector<Kplugin::ContentItem> contents = Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::LUT);
    return std::any_of(contents.begin(), contents.end(), [&](const Kplugin::ContentItem& item) { return item.id == reference; });
}

std::filesystem::path LutLibrary::resolve(const std::string& reference) {
    if (reference.empty()) return {};
    if (reference.rfind(USER_PREFIX, 0) == 0) {
        // Yalnızca klasörün kendisindeki dosya: proje dosyasından gelen "../" dışarı çıkamaz.
        const std::filesystem::path folder = userFolder();
        const std::filesystem::path name = fromUtf8(reference.substr(std::string_view(USER_PREFIX).size()));
        if (folder.empty() || name.empty() || name != name.filename() || name == "." || name == "..") return {};
        return folder / name;
    }
    for (const Kplugin::ContentItem& item : Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::LUT)) {
        if (item.id == reference) return item.file;
    }
    return fromUtf8(reference);
}

std::string LutLibrary::displayName(const std::string& reference) {
    if (reference.empty()) return {};
    if (reference.rfind(USER_PREFIX, 0) != 0) {
        for (const Kplugin::ContentItem& item : Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::LUT)) {
            if (item.id == reference) return item.nameTr;
        }
    }
    return utf8(fromUtf8(reference).stem());
}

std::shared_ptr<const CubeLut> LutLibrary::load(const std::string& reference, std::string& error) {
    const std::filesystem::path file = resolve(reference);
    if (file.empty()) {
        error = reference.empty() ? "LUT seçilmedi" : "LUT bulunamadı: " + reference;
        return nullptr;
    }
    LibraryState& library = state();
    std::lock_guard lock(library.mutex);
    LibraryState::Entry& entry = library.cache[utf8(file)];
    // Dosya damgasına saniyede en çok bir kez bakılır (kaydırıcı sürüklenirken disk okunmaz).
    const auto now = std::chrono::steady_clock::now();
    if ((entry.lut || !entry.error.empty()) && now - entry.checked < std::chrono::seconds(1)) {
        error = entry.error;
        return entry.lut;
    }
    entry.checked = now;
    std::error_code code;
    const auto time = std::filesystem::last_write_time(file, code);
    const std::uintmax_t size = code ? 0 : std::filesystem::file_size(file, code);
    if (!code && entry.lut && entry.time == time && entry.size == size) {
        error.clear();
        return entry.lut;
    }
    auto lut = std::make_shared<CubeLut>();
    entry.error.clear();
    entry.lut.reset();
    if (CubeLut::load(file, *lut, entry.error)) {
        entry.lut = std::move(lut);
        entry.time = time;
        entry.size = size;
    } else if (entry.error.empty()) {
        entry.error = "LUT okunamadı";
    }
    error = entry.error;
    return entry.lut;
}

std::string LutLibrary::import(const std::filesystem::path& file, std::string& error) {
    CubeLut parsed;
    std::string text;
    if (!readFile(file, text, error) || !CubeLut::parse(text, parsed, error)) return {};
    const std::filesystem::path folder = userFolder();
    if (folder.empty()) {
        error = "LUT klasörü bulunamadı";
        return {};
    }
    std::error_code code;
    std::filesystem::create_directories(folder, code);
    const std::string stem = utf8(file.stem());
    for (int attempt = 1; attempt < 1000; ++attempt) {
        const std::string name = stem + (attempt == 1 ? "" : " " + std::to_string(attempt)) + ".cube";
        const std::filesystem::path target = folder / fromUtf8(name);
        if (std::filesystem::exists(target, code)) {
            std::string existing;
            std::string ignored;
            if (readFile(target, existing, ignored) && existing == text) return USER_PREFIX + name;
            continue;
        }
        std::ofstream stream(target, std::ios::binary);
        if (!stream || !stream.write(text.data(), static_cast<std::streamsize>(text.size())) || !stream.flush()) {
            error = "LUT klasöre kopyalanamadı: " + name;
            return {};
        }
        return USER_PREFIX + name;
    }
    error = "LUT klasöründe aynı adlı çok dosya var";
    return {};
}

// ------------------------------------------------------------------ ayarlardan tablo
bool bakeLut(const std::vector<std::pair<std::string, AdjustmentValues>>& chain, int size, CubeLut& out,
             std::vector<std::string>& skipped, std::string& error) {
    out = CubeLut{};
    if (size < 2 || size > CubeLut::MAX_SIZE) {
        error = "LUT boyutu 2 ile " + std::to_string(CubeLut::MAX_SIZE) + " arasında olmalı";
        return false;
    }
    try {
        std::vector<float> image = CubeLut::latticeImage(size);
        EngineFactory engine(size * size, size, 3);
        engine.uploadFrameFloat(image.data());
        int applied = 0;
        for (const auto& [id, values] : chain) {
            const AdjustmentDefinition* definition = AdjustmentRegistry::find(id);
            if (definition != nullptr && definition->isNeutral(values)) continue;
            if (definition == nullptr || !definition->pointwise) {
                skipped.push_back(definition != nullptr ? definition->nameTr : id);
                continue;
            }
            definition->apply(engine, values);
            ++applied;
        }
        if (applied == 0) {
            error = "LUT'a yazılabilecek ayar yok";
            return false;
        }
        engine.downloadFrameFloat(image.data());
        return CubeLut::fromLattice(image, size * size, size, out, error);
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
}

} // namespace Krender
