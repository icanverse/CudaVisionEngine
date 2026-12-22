#include "Plugin/Catalog.h"

#include "Plugin/KvlcmText.h"
#include "Plugin/PluginRegistry.h"
#include "Plugin/Sha256.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <system_error>

namespace Kplugin {

namespace fs = std::filesystem;

namespace {

constexpr const char* DEFAULT_CATALOG =
        "https://github.com/icanverse/K-v-lc-m-Plugins/releases/latest/download/katalog.kvlcm";
constexpr const char* CATALOG_FILE = "katalog.kvlcm";
constexpr std::uint64_t MAX_ZIP_BYTES = 0x7FFFFFFFu;   // zip64 yok
constexpr std::uint64_t MAX_CATALOG_BYTES = 4ull << 20;
constexpr std::uint64_t MAX_PACKAGE_BYTES = 256ull << 20;

std::string utf8(const fs::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

fs::path fromUtf8(const std::string& text) {
    return fs::path(std::u8string(text.begin(), text.end()));
}

bool isHexDigest(const std::string& text) {
    return text.size() == 64 && std::all_of(text.begin(), text.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

fs::path temporaryFile(const std::string& prefix, const std::string& extension) {
    static std::atomic<unsigned> counter{0};
    std::error_code code;
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    return fs::temp_directory_path(code) /
           fromUtf8(prefix + std::to_string(now) + "_" + std::to_string(counter++) + extension);
}

// ------------------------------------------------------------------ zip
std::array<std::uint32_t, 256> crcTable() {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t value = i;
        for (int bit = 0; bit < 8; ++bit) value = (value & 1u) ? 0xEDB88320u ^ (value >> 1) : value >> 1;
        table[i] = value;
    }
    return table;
}

std::uint32_t crc32(const std::string& data) {
    static const std::array<std::uint32_t, 256> table = crcTable();
    std::uint32_t crc = 0xFFFFFFFFu;
    for (const char c : data) crc = table[(crc ^ static_cast<std::uint8_t>(c)) & 0xFFu] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

void put16(std::string& out, std::uint32_t value) {
    out.push_back(static_cast<char>(value & 0xFFu));
    out.push_back(static_cast<char>((value >> 8) & 0xFFu));
}

void put32(std::string& out, std::uint32_t value) {
    put16(out, value & 0xFFFFu);
    put16(out, value >> 16);
}

constexpr std::uint32_t ZIP_VERSION = 20;
constexpr std::uint32_t ZIP_UTF8_FLAG = 0x0800;
constexpr std::uint32_t ZIP_DATE = (0u << 9) | (1u << 5) | 1u;   // 1980-01-01, saat 00:00

} // namespace

// ------------------------------------------------------------------ katalog
bool Catalog::parse(std::string_view text, Catalog& out, std::string& error, std::vector<std::string>* skipped) {
    std::vector<KvlcmLine> lines;
    if (!parseKvlcmLines(text, lines, error)) return false;
    if (lines.empty() || lines.front().tokens.size() < 2 || lines.front().tokens[0] != "KVLCM_KATALOG") {
        error = "katalog KVLCM_KATALOG satırıyla başlamalı";
        return false;
    }
    int format = 0;
    if (!parseInteger(lines.front().tokens[1], format) || format != 1) {
        error = "desteklenmeyen katalog sürümü: " + lines.front().tokens[1];
        return false;
    }

    Catalog catalog;
    CatalogEntry entry;
    bool inEntry = false;
    std::string entryProblem;
    const auto finishEntry = [&]() {
        std::string problem = entryProblem;
        if (problem.empty() && !isValidPluginId(entry.id)) problem = "geçersiz kimlik";
        if (problem.empty() && entry.archive.empty()) problem = "ARSIV yok";
        if (problem.empty() && !isHexDigest(entry.archiveDigest)) problem = "ARSIV_OZET yok ya da geçersiz";
        if (problem.empty() && !entry.packageDigest.empty() && !isHexDigest(entry.packageDigest)) problem = "OZET geçersiz";
        if (problem.empty() && catalog.find(entry.id) != nullptr) problem = "aynı kimlik iki kez";
        if (problem.empty()) {
            catalog.entries.push_back(entry);
        } else if (skipped != nullptr) {
            skipped->push_back((entry.id.empty() ? std::string("?") : entry.id) + ": " + problem);
        }
    };

    for (std::size_t index = 1; index < lines.size(); ++index) {
        const KvlcmLine& line = lines[index];
        const std::string& key = line.tokens[0];
        const auto value = [&](std::size_t i) { return i < line.tokens.size() ? line.tokens[i] : std::string(); };
        if (key == "EKLENTI") {
            if (inEntry) finishEntry();
            entry = CatalogEntry{};
            entry.id = value(1);
            inEntry = true;
            entryProblem.clear();
            continue;
        }
        if (!inEntry) continue;   // bilinmeyen üst düzey alan
        if (key == "SON") {
            finishEntry();
            inEntry = false;
        } else if (key == "AD") {
            entry.nameTr = value(1);
            entry.nameEn = value(2);
        } else if (key == "ACIKLAMA") {
            entry.descriptionTr = value(1);
            entry.descriptionEn = value(2);
        } else if (key == "SURUM") {
            if (!Version::parse(value(1), entry.version)) entryProblem = "geçersiz SURUM";
        } else if (key == "MOTOR_API") {
            if (!parseInteger(value(1), entry.engineApi)) entryProblem = "geçersiz MOTOR_API";
        } else if (key == "KADEME") {
            const std::string tier = value(1);
            if (tier == "icerik") entry.tier = Tier::CONTENT;
            else if (tier == "cekirdek") entry.tier = Tier::KERNEL;
            else if (tier == "betik") entry.tier = Tier::SCRIPT;
            else if (tier == "yerel") entry.tier = Tier::NATIVE;
            else entryProblem = "bilinmeyen KADEME";
        } else if (key == "YAYINCI") {
            entry.publisher = value(1);
        } else if (key == "LISANS") {
            entry.license = value(1);
        } else if (key == "ARSIV") {
            entry.archive = value(1);
        } else if (key == "BOYUT") {
            const std::string text = value(1);
            char* end = nullptr;
            const unsigned long long size = std::strtoull(text.c_str(), &end, 10);
            if (text.empty() || *end != '\0') entryProblem = "geçersiz BOYUT";
            else entry.size = size;
        } else if (key == "ARSIV_OZET") {
            entry.archiveDigest = value(1);
        } else if (key == "OZET") {
            entry.packageDigest = value(1);
        }
    }
    if (inEntry) finishEntry();
    out = std::move(catalog);
    return true;
}

std::string Catalog::serialize() const {
    std::string text = "KVLCM_KATALOG 1\n";
    for (const CatalogEntry& entry : entries) {
        text += "\nEKLENTI " + entry.id + "\n";
        text += "  AD " + quoteKvlcm(entry.nameTr) + " " + quoteKvlcm(entry.nameEn) + "\n";
        if (!entry.descriptionTr.empty() || !entry.descriptionEn.empty()) {
            text += "  ACIKLAMA " + quoteKvlcm(entry.descriptionTr) + " " + quoteKvlcm(entry.descriptionEn) + "\n";
        }
        text += "  SURUM " + entry.version.text() + "\n";
        text += "  MOTOR_API " + std::to_string(entry.engineApi) + "\n";
        text += std::string("  KADEME ") + tierKeyword(entry.tier) + "\n";
        if (!entry.publisher.empty()) text += "  YAYINCI " + quoteKvlcm(entry.publisher) + "\n";
        if (!entry.license.empty()) text += "  LISANS " + quoteKvlcm(entry.license) + "\n";
        text += "  ARSIV " + quoteKvlcm(entry.archive) + "\n";
        text += "  BOYUT " + std::to_string(entry.size) + "\n";
        text += "  ARSIV_OZET " + entry.archiveDigest + "\n";
        if (!entry.packageDigest.empty()) text += "  OZET " + entry.packageDigest + "\n";
        text += "SON\n";
    }
    return text;
}

const CatalogEntry* Catalog::find(const std::string& id) const {
    for (const CatalogEntry& entry : entries) {
        if (entry.id == id) return &entry;
    }
    return nullptr;
}

std::string catalogSource() {
#ifdef _WIN32
    // _wgetenv: Türkçe karakterli yollar ANSI kod sayfasında bozulmasın.
    if (const wchar_t* value = _wgetenv(L"KIVILCIM_KATALOG"); value != nullptr && *value != L'\0') {
        return utf8(fs::path(value));
    }
#else
    if (const char* value = std::getenv("KIVILCIM_KATALOG"); value != nullptr && *value != '\0') return value;
#endif
    return DEFAULT_CATALOG;
}

bool isRemoteSource(const std::string& source) {
    return source.rfind("https://", 0) == 0 || source.rfind("http://", 0) == 0;
}

std::string resolveArchive(const std::string& catalogSource, const std::string& archive) {
    if (isRemoteSource(archive)) return archive;
    if (isRemoteSource(catalogSource)) {
        const std::size_t slash = catalogSource.rfind('/');
        return catalogSource.substr(0, slash + 1) + archive;
    }
    if (fromUtf8(archive).is_absolute()) return archive;
    return utf8(fromUtf8(catalogSource).parent_path() / fromUtf8(archive));
}

bool fetchCatalog(const std::string& source, Catalog& out, std::string& error, std::vector<std::string>* skipped) {
    const fs::path file = temporaryFile("sirca_katalog_", ".kvlcm");
    if (!download(source, file, MAX_CATALOG_BYTES, nullptr, error)) {
        error = "katalog alınamadı: " + error;
        return false;
    }
    std::ifstream in(file, std::ios::binary);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    in.close();
    std::error_code code;
    fs::remove(file, code);
    if (!Catalog::parse(buffer.str(), out, error, skipped)) {
        error = "katalog okunamadı: " + error;
        return false;
    }
    return true;
}

PackagePreview fetchPackage(const std::string& catalogSource, const CatalogEntry& entry, DownloadProgress* progress) {
    PackagePreview preview;
    const fs::path zip = temporaryFile("sirca_indirme_", ".zip");
    std::error_code code;
    const auto fail = [&](const std::string& message) {
        PluginInstaller::discard(preview);
        preview = PackagePreview{};
        preview.error = message;
        fs::remove(zip, code);
        return preview;
    };
    if (!download(resolveArchive(catalogSource, entry.archive), zip, MAX_PACKAGE_BYTES, progress, preview.error)) {
        return fail("indirilemedi: " + preview.error);
    }
    std::string digest;
    std::string error;
    if (!fileDigest(zip, digest, error)) return fail(error);
    if (digest != entry.archiveDigest) return fail("indirilen dosyanın özeti katalogdakiyle tutmuyor");

    preview = PluginInstaller::inspect(zip);
    fs::remove(zip, code);
    if (!preview.valid) return fail(preview.error);
    if (preview.manifest.id != entry.id) return fail("paketin kimliği katalogdakiyle tutmuyor: " + preview.manifest.id);
    if (preview.manifest.version != entry.version) {
        return fail("paketin sürümü katalogdakiyle tutmuyor: " + preview.manifest.version.text());
    }
    if (!entry.packageDigest.empty()) {
        if (!computePackageDigest(preview.folder, digest, error)) return fail(error);
        if (digest != entry.packageDigest) return fail("paketin özeti katalogdakiyle tutmuyor");
        preview.digestVerified = true;
    }
    return preview;
}

// ------------------------------------------------------------------ zip yazma
bool writeZip(const fs::path& folder, const std::string& rootName, const fs::path& target, std::string& error) {
    std::error_code code;
    std::vector<std::pair<std::string, fs::path>> files;
    for (fs::recursive_directory_iterator it(folder, code), end; !code && it != end; it.increment(code)) {
        if (!it->is_regular_file(code)) continue;
        files.emplace_back(rootName + "/" + utf8(fs::relative(it->path(), folder, code).generic_u8string()), it->path());
    }
    if (code) {
        error = "klasör okunamadı: " + code.message();
        return false;
    }
    std::sort(files.begin(), files.end());

    std::string archive;
    std::string directory;
    for (const auto& [name, path] : files) {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            error = "dosya okunamadı: " + name;
            return false;
        }
        std::ostringstream buffer;
        buffer << file.rdbuf();
        const std::string data = buffer.str();
        if (archive.size() + data.size() + name.size() + 128 > MAX_ZIP_BYTES) {
            error = "paket çok büyük (en çok 2 GB)";
            return false;
        }
        const std::uint32_t crc = crc32(data);
        const auto offset = static_cast<std::uint32_t>(archive.size());
        const auto size = static_cast<std::uint32_t>(data.size());

        put32(archive, 0x04034b50u);
        put16(archive, ZIP_VERSION);
        put16(archive, ZIP_UTF8_FLAG);
        put16(archive, 0);            // sıkıştırmasız
        put16(archive, 0);            // saat
        put16(archive, ZIP_DATE);
        put32(archive, crc);
        put32(archive, size);
        put32(archive, size);
        put16(archive, static_cast<std::uint32_t>(name.size()));
        put16(archive, 0);
        archive += name;
        archive += data;

        put32(directory, 0x02014b50u);
        put16(directory, ZIP_VERSION);
        put16(directory, ZIP_VERSION);
        put16(directory, ZIP_UTF8_FLAG);
        put16(directory, 0);
        put16(directory, 0);
        put16(directory, ZIP_DATE);
        put32(directory, crc);
        put32(directory, size);
        put32(directory, size);
        put16(directory, static_cast<std::uint32_t>(name.size()));
        put16(directory, 0);          // ek alan
        put16(directory, 0);          // yorum
        put16(directory, 0);          // disk
        put16(directory, 0);          // iç öznitelik
        put32(directory, 0);          // dış öznitelik
        put32(directory, offset);
        directory += name;
    }
    if (files.size() > 0xFFFFu) {
        error = "pakette çok fazla dosya";
        return false;
    }
    const auto directoryOffset = static_cast<std::uint32_t>(archive.size());
    archive += directory;
    put32(archive, 0x06054b50u);
    put16(archive, 0);
    put16(archive, 0);
    put16(archive, static_cast<std::uint32_t>(files.size()));
    put16(archive, static_cast<std::uint32_t>(files.size()));
    put32(archive, static_cast<std::uint32_t>(directory.size()));
    put32(archive, directoryOffset);
    put16(archive, 0);

    std::ofstream out(target, std::ios::binary | std::ios::trunc);
    out.write(archive.data(), static_cast<std::streamsize>(archive.size()));
    if (!out) {
        error = "zip yazılamadı: " + utf8(target);
        return false;
    }
    return true;
}

bool fileDigest(const fs::path& file, std::string& hex, std::string& error) {
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        error = "dosya okunamadı: " + utf8(file);
        return false;
    }
    Sha256 sha;
    std::vector<char> chunk(1 << 16);
    while (in) {
        in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        sha.update(chunk.data(), static_cast<std::size_t>(in.gcount()));
    }
    hex = sha.finishHex();
    return true;
}

// ------------------------------------------------------------------ katalog üretme
bool buildCatalog(const fs::path& pluginsFolder, const fs::path& outputFolder, std::string& report, std::string& error) {
    std::error_code code;
    if (!fs::is_directory(pluginsFolder, code)) {
        error = "eklenti klasörü bulunamadı: " + utf8(pluginsFolder);
        return false;
    }
    std::vector<fs::path> folders;
    for (fs::directory_iterator it(pluginsFolder, code), end; !code && it != end; it.increment(code)) {
        if (it->is_directory(code) && fs::is_regular_file(it->path() / MANIFEST_FILE, code)) folders.push_back(it->path());
    }
    std::sort(folders.begin(), folders.end());
    fs::create_directories(outputFolder, code);
    if (code) {
        error = "çıktı klasörü oluşturulamadı: " + code.message();
        return false;
    }

    Catalog catalog;
    for (const fs::path& folder : folders) {
        const std::string folderName = utf8(folder.filename());
        Manifest manifest;
        if (!PluginRegistry::validatePackage(folder, manifest, error)) {
            error = folderName + ": " + error;
            return false;
        }
        if (manifest.id != folderName) {
            error = folderName + ": klasör adı manifestteki KIMLIK (" + manifest.id + ") ile aynı olmalı";
            return false;
        }
        std::string digest;
        if (!computePackageDigest(folder, digest, error)) {
            error = folderName + ": " + error;
            return false;
        }
        if (manifest.digest.empty()) {
            error = folderName + ": manifestte OZET yok (KivilcimHeadless --eklenti-ozet ile ekleyin)";
            return false;
        }
        if (manifest.digest != digest) {
            error = folderName + ": manifestteki OZET pakete uymuyor (" + digest + ")";
            return false;
        }

        const std::string zipName = manifest.id + "-" + manifest.version.text() + ".zip";
        const fs::path zipPath = outputFolder / fromUtf8(zipName);
        if (!writeZip(folder, manifest.id, zipPath, error)) {
            error = folderName + ": " + error;
            return false;
        }
        CatalogEntry entry;
        entry.id = manifest.id;
        entry.nameTr = manifest.nameTr;
        entry.nameEn = manifest.nameEn;
        entry.descriptionTr = manifest.descriptionTr;
        entry.descriptionEn = manifest.descriptionEn;
        entry.version = manifest.version;
        entry.engineApi = manifest.engineApi;
        entry.tier = manifest.tier;
        entry.publisher = manifest.publisher;
        entry.license = manifest.license;
        entry.archive = zipName;
        entry.size = fs::file_size(zipPath, code);
        entry.packageDigest = digest;
        if (!fileDigest(zipPath, entry.archiveDigest, error)) return false;
        report += entry.id + " " + entry.version.text() + "  " + zipName + "  " + std::to_string(entry.size) + " bayt\n";
        catalog.entries.push_back(std::move(entry));
    }

    const std::string text = catalog.serialize();
    std::ofstream out(outputFolder / CATALOG_FILE, std::ios::binary | std::ios::trunc);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!out) {
        error = "katalog yazılamadı";
        return false;
    }
    report += std::to_string(catalog.entries.size()) + " eklenti, " + utf8(outputFolder / CATALOG_FILE) + "\n";
    return true;
}

} // namespace Kplugin
