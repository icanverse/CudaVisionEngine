#include "Text/FontCatalog.h"

#include "Platform/Resources.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <system_error>

namespace Kutil {

namespace {

namespace fs = std::filesystem;

constexpr const char* INTER_DIRECTORY = "font/Inter/static/";   // resources/ altında

// Bir yüzün tablolarından okunan bilgiler.
struct FaceInfo {
    std::string family;
    int weight = 400;
    int widthClass = 5;     // 5 = normal (dar / geniş yüzler aileye düşük öncelikle girer)
    bool italic = false;
    FontFace face;
};

class BigEndianReader {
public:
    explicit BigEndianReader(std::ifstream& stream) : file(stream) {}

    bool bytes(std::uint32_t offset, void* out, std::size_t size) {
        file.clear();
        file.seekg(static_cast<std::streamoff>(offset));
        file.read(static_cast<char*>(out), static_cast<std::streamsize>(size));
        return static_cast<std::size_t>(file.gcount()) == size;
    }

    bool u16(std::uint32_t offset, std::uint16_t& value) {
        unsigned char b[2];
        if (!bytes(offset, b, 2)) return false;
        value = static_cast<std::uint16_t>((b[0] << 8) | b[1]);
        return true;
    }

    bool u32(std::uint32_t offset, std::uint32_t& value) {
        unsigned char b[4];
        if (!bytes(offset, b, 4)) return false;
        value = (std::uint32_t(b[0]) << 24) | (std::uint32_t(b[1]) << 16) | (std::uint32_t(b[2]) << 8) | b[3];
        return true;
    }

private:
    std::ifstream& file;
};

constexpr std::uint32_t tag(const char (&t)[5]) {
    return (std::uint32_t(std::uint8_t(t[0])) << 24) | (std::uint32_t(std::uint8_t(t[1])) << 16) |
           (std::uint32_t(std::uint8_t(t[2])) << 8) | std::uint32_t(std::uint8_t(t[3]));
}

void appendUtf8(std::string& out, std::uint32_t codepoint) {
    if (codepoint < 0x80) out += static_cast<char>(codepoint);
    else if (codepoint < 0x800) {
        out += static_cast<char>(0xC0 | (codepoint >> 6));
        out += static_cast<char>(0x80 | (codepoint & 0x3F));
    } else {
        out += static_cast<char>(0xE0 | (codepoint >> 12));
        out += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (codepoint & 0x3F));
    }
}

// 'name' tablosundan ad: tercih sırası Windows/İngilizce, Windows/herhangi, Mac/Roman.
std::string readName(BigEndianReader& reader, std::uint32_t tableOffset, std::uint16_t nameId) {
    std::uint16_t count = 0, storage = 0;
    if (!reader.u16(tableOffset + 2, count) || !reader.u16(tableOffset + 4, storage)) return {};

    int bestScore = 0;
    std::uint16_t bestLength = 0, bestOffset = 0, bestPlatform = 0;
    for (std::uint16_t i = 0; i < count; ++i) {
        const std::uint32_t record = tableOffset + 6 + i * 12u;
        std::uint16_t platform = 0, encoding = 0, language = 0, id = 0, length = 0, offset = 0;
        if (!reader.u16(record, platform) || !reader.u16(record + 2, encoding) || !reader.u16(record + 4, language) ||
            !reader.u16(record + 6, id) || !reader.u16(record + 8, length) || !reader.u16(record + 10, offset)) break;
        if (id != nameId || length == 0) continue;

        int score = 0;
        if (platform == 3 && (encoding == 1 || encoding == 10)) score = language == 0x0409 ? 3 : 2;
        else if (platform == 1 && encoding == 0) score = 1;
        if (score > bestScore) {
            bestScore = score;
            bestLength = length;
            bestOffset = offset;
            bestPlatform = platform;
        }
    }
    if (bestScore == 0) return {};

    std::vector<unsigned char> raw(bestLength);
    if (!reader.bytes(tableOffset + storage + bestOffset, raw.data(), raw.size())) return {};

    std::string name;
    if (bestPlatform == 3) {
        for (std::size_t i = 0; i + 1 < raw.size(); i += 2) {
            std::uint32_t unit = (raw[i] << 8) | raw[i + 1];
            if (unit >= 0xD800 && unit <= 0xDFFF) continue;   // vekil çiftler (adlarda nadir) atlanır
            appendUtf8(name, unit);
        }
    } else {
        for (unsigned char c : raw) if (c < 0x80) name += static_cast<char>(c);
    }
    return name;
}

bool readFace(BigEndianReader& reader, std::uint32_t fontOffset, FaceInfo& info) {
    std::uint32_t version = 0;
    std::uint16_t tableCount = 0;
    if (!reader.u32(fontOffset, version) || !reader.u16(fontOffset + 4, tableCount)) return false;
    if (version != 0x00010000u && version != tag("OTTO") && version != tag("true")) return false;

    std::uint32_t nameTable = 0, os2Table = 0, headTable = 0;
    for (std::uint16_t i = 0; i < tableCount; ++i) {
        const std::uint32_t record = fontOffset + 12 + i * 16u;
        std::uint32_t tableTag = 0, offset = 0;
        if (!reader.u32(record, tableTag) || !reader.u32(record + 8, offset)) return false;
        if (tableTag == tag("name")) nameTable = offset;
        else if (tableTag == tag("OS/2")) os2Table = offset;
        else if (tableTag == tag("head")) headTable = offset;
    }
    if (nameTable == 0) return false;

    info.family = readName(reader, nameTable, 16);   // tipografik aile
    if (info.family.empty()) info.family = readName(reader, nameTable, 1);
    if (info.family.empty()) return false;

    bool bold = false;
    std::uint16_t value = 0;
    if (os2Table != 0) {
        if (reader.u16(os2Table + 4, value)) info.weight = value;
        if (reader.u16(os2Table + 6, value)) info.widthClass = value;
        if (reader.u16(os2Table + 62, value)) {
            info.italic = (value & 0x0001) != 0 || (value & 0x0200) != 0;   // italik / eğik
            bold = (value & 0x0020) != 0;
        }
    }
    if (headTable != 0 && reader.u16(headTable + 44, value)) {
        bold = bold || (value & 0x0001) != 0;
        info.italic = info.italic || (value & 0x0002) != 0;
    }
    if (os2Table == 0 && bold) info.weight = 700;
    return true;
}

void scanFile(const fs::path& path, std::vector<FaceInfo>& faces) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return;
    BigEndianReader reader(file);

    std::uint32_t header = 0;
    if (!reader.u32(0, header)) return;

    if (header == tag("ttcf")) {
        std::uint32_t count = 0;
        if (!reader.u32(8, count)) return;
        count = std::min<std::uint32_t>(count, 64);
        for (std::uint32_t i = 0; i < count; ++i) {
            std::uint32_t offset = 0;
            FaceInfo info;
            if (!reader.u32(12 + i * 4, offset)) break;
            if (!readFace(reader, offset, info)) continue;
            info.face = {path, static_cast<int>(i)};
            faces.push_back(std::move(info));
        }
    } else {
        FaceInfo info;
        if (!readFace(reader, 0, info)) return;
        info.face = {path, 0};
        faces.push_back(std::move(info));
    }
}

std::vector<fs::path> fontDirectories() {
    std::vector<fs::path> directories;
#ifdef _WIN32
    if (const wchar_t* windows = _wgetenv(L"WINDIR")) directories.emplace_back(fs::path(windows) / "Fonts");
    else directories.emplace_back("C:\\Windows\\Fonts");
    if (const wchar_t* local = _wgetenv(L"LOCALAPPDATA")) directories.emplace_back(fs::path(local) / "Microsoft" / "Windows" / "Fonts");
#else
    directories.emplace_back("/usr/share/fonts");
    directories.emplace_back("/usr/local/share/fonts");
    if (const char* home = std::getenv("HOME")) {
        directories.emplace_back(fs::path(home) / ".local" / "share" / "fonts");
        directories.emplace_back(fs::path(home) / ".fonts");
    }
#endif
    return directories;
}

std::string lowerAscii(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

// Hedef kalınlığa en yakın yüz (yoksa boş).
FontFace pick(const std::vector<const FaceInfo*>& faces, bool italic, bool wantBold) {
    const FaceInfo* best = nullptr;
    int bestDistance = 1 << 30;
    const int target = wantBold ? 700 : 400;
    for (const FaceInfo* face : faces) {
        if (face->italic != italic) continue;
        if (wantBold != (face->weight >= 600)) continue;
        const int distance = std::abs(face->weight - target) + std::abs(face->widthClass - 5) * 150;
        if (distance < bestDistance) {
            bestDistance = distance;
            best = face;
        }
    }
    return best ? best->face : FontFace{};
}

fs::path& assetRoot() {
    static fs::path root = Kcore::Resources::root();
    return root;
}

FontFamily interFamily() {
    FontFamily family;
    family.name = FontCatalog::DEFAULT_FAMILY;
    const fs::path directory = assetRoot() / INTER_DIRECTORY;
    family.regular = {directory / "Inter_18pt-Regular.ttf", 0};
    family.bold = {directory / "Inter_18pt-SemiBold.ttf", 0};
    family.italic = {directory / "Inter_18pt-Italic.ttf", 0};
    family.boldItalic = {directory / "Inter_18pt-SemiBoldItalic.ttf", 0};
    return family;
}

std::vector<FontFamily> scanFamilies() {
    std::vector<FaceInfo> faces;
    for (const fs::path& directory : fontDirectories()) {
        std::error_code error;
        if (!fs::is_directory(directory, error)) continue;
        for (fs::recursive_directory_iterator it(directory, fs::directory_options::skip_permission_denied, error), end;
             !error && it != end; it.increment(error)) {
            if (!it->is_regular_file(error)) continue;
            const std::u8string raw = it->path().extension().u8string();   // string() Windows'ta istisna atabilir
            const std::string extension = lowerAscii(std::string(raw.begin(), raw.end()));
            if (extension == ".ttf" || extension == ".otf" || extension == ".ttc") scanFile(it->path(), faces);
        }
    }

    // Aileye göre grupla (büyük/küçük harf duyarsız)
    std::map<std::string, std::vector<const FaceInfo*>> groups;
    for (const FaceInfo& face : faces) groups[lowerAscii(face.family)].push_back(&face);

    std::vector<FontFamily> families;
    families.push_back(interFamily());
    for (const auto& [key, members] : groups) {
        if (key == lowerAscii(FontCatalog::DEFAULT_FAMILY)) continue;
        FontFamily family;
        family.name = members.front()->family;
        family.regular = pick(members, false, false);
        family.bold = pick(members, false, true);
        family.italic = pick(members, true, false);
        family.boldItalic = pick(members, true, true);
        if (!family.regular.exists()) family.regular = family.bold;    // yalnızca kalın yüzü olan aileler
        if (!family.regular.exists()) continue;                         // dik yüzü olmayan aile listelenmez
        families.push_back(std::move(family));
    }
    return families;   // std::map sırası: ada göre alfabetik (Inter başta)
}

} // namespace

void FontCatalog::setAssetRoot(const std::filesystem::path& root) {
    assetRoot() = root;
}

const std::vector<FontFamily>& FontCatalog::families() {
    static const std::vector<FontFamily> catalog = scanFamilies();
    return catalog;
}

const FontFamily& FontCatalog::find(const std::string& name) {
    const std::vector<FontFamily>& all = families();
    if (!name.empty()) {
        const std::string key = lowerAscii(name);
        for (const FontFamily& family : all) {
            if (lowerAscii(family.name) == key) return family;
        }
    }
    return all.front();
}

const char* FontCatalog::displayName(const std::string& name) {
    return name.empty() ? DEFAULT_FAMILY : name.c_str();
}

} // namespace Kutil
