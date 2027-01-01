#include "Import/PhotoInfo.h"

#include "Codec/HeifCodec.h"

#include <algorithm>
#include <iterator>

#include "Codec/RawDecoder.h"
#include "Import/ImageReader.h"

#include <cmath>
#include <cstdint>
#include <exception>

namespace Kio {

namespace {

constexpr std::size_t MAX_TEXT = 256;
constexpr int MAX_ENTRIES = 512;

// TIFF gövdesi: konumlar gövdenin başından. Sınır dışı okuma 0 döndürür.
class TiffView {
public:
    TiffView(const unsigned char* bytes, std::size_t length) : data(bytes), size(length) {
        if (size < 8) return;
        little = data[0] == 'I' && data[1] == 'I';
        valid = little || (data[0] == 'M' && data[1] == 'M');
        if (valid && u16(2) != 42) valid = false;
    }

    [[nodiscard]] bool isValid() const { return valid; }

    [[nodiscard]] std::uint32_t u16(std::size_t at) const {
        if (at > size || size - at < 2) return 0;
        return little ? data[at] | data[at + 1] << 8 : data[at] << 8 | data[at + 1];
    }
    [[nodiscard]] std::uint32_t u32(std::size_t at) const {
        return little ? u16(at) | u16(at + 2) << 16 : u16(at) << 16 | u16(at + 2);
    }

    void directory(std::uint32_t at, PhotoInfo& info, bool allowNested) const {
        if (at == 0 || at >= size) return;
        const int count = static_cast<int>(u16(at));
        if (count > MAX_ENTRIES) return;
        for (int i = 0; i < count; ++i) {
            const std::size_t entry = static_cast<std::size_t>(at) + 2 + static_cast<std::size_t>(i) * 12;
            if (entry + 12 > size) return;
            switch (u16(entry)) {
                case 0x010F: info.cameraMaker = text(entry); break;
                case 0x0110: info.cameraModel = text(entry); break;
                case 0xA434: info.lensModel = text(entry); break;
                case 0x829D: info.aperture = rational(entry); break;
                case 0x920A: info.focalLength = rational(entry); break;
                case 0x9206: info.distance = rational(entry); break;
                case 0xA405: info.focalLength35 = static_cast<float>(u16(entry + 2) == 3 ? u16(entry + 8) : u32(entry + 8)); break;
                case 0x8769: if (allowNested) directory(u32(entry + 8), info, false); break;
                default: break;
            }
        }
    }

private:
    const unsigned char* data;
    std::size_t size;
    bool little = false;
    bool valid = false;

    [[nodiscard]] std::string text(std::size_t entry) const {
        if (u16(entry + 2) != 2) return {};
        const std::size_t count = u32(entry + 4);
        const std::size_t at = count <= 4 ? entry + 8 : u32(entry + 8);
        if (at >= size || count > size - at) return {};
        std::string result;
        for (std::size_t i = 0; i < count && i < MAX_TEXT && data[at + i] != 0; ++i) {
            const unsigned char c = data[at + i];
            result += c >= 32 && c < 127 ? static_cast<char>(c) : ' ';
        }
        const std::size_t first = result.find_first_not_of(' ');
        if (first == std::string::npos) return {};
        return result.substr(first, result.find_last_not_of(' ') - first + 1);
    }

    [[nodiscard]] float rational(std::size_t entry) const {
        if (u16(entry + 2) != 5) return 0.0f;
        const std::size_t at = u32(entry + 8);
        if (at >= size || size - at < 8) return 0.0f;
        const double top = u32(at), bottom = u32(at + 4);
        // 0/x ve x/0 "bilinmiyor", 0xFFFFFFFF "sonsuz" demektir.
        return top <= 0.0 || bottom <= 0.0 || top >= 4294967295.0 ? 0.0f : static_cast<float>(top / bottom);
    }
};

} // namespace

PhotoInfo PhotoInfoReader::parse(const std::vector<unsigned char>& bytes) {
    PhotoInfo info;
    const auto tiff = [&](std::size_t at, std::size_t length) {
        const TiffView view(bytes.data() + at, length);
        if (view.isValid()) view.directory(view.u32(4), info, true);
    };
    if (bytes.size() < 12) return info;
    if (HeifCodec::isHeif(bytes)) {
        // Exif bölümü: "Exif", iki sıfır, ardından TIFF.
        static constexpr unsigned char MARK[] = {'E', 'x', 'i', 'f', 0, 0};
        for (auto at = bytes.begin(); (at = std::search(at, bytes.end(), std::begin(MARK), std::end(MARK))) != bytes.end(); ++at) {
            const auto start = static_cast<std::size_t>(at - bytes.begin()) + 6;
            if (start + 8 > bytes.size()) break;
            if ((bytes[start] == 'I' && bytes[start + 1] == 'I') || (bytes[start] == 'M' && bytes[start + 1] == 'M')) {
                tiff(start, bytes.size() - start);
                break;
            }
        }
        return info;
    }
    if (bytes[0] != 0xFF || bytes[1] != 0xD8) {
        tiff(0, bytes.size());
        return info;
    }
    std::size_t at = 2;
    while (at + 4 <= bytes.size() && bytes[at] == 0xFF) {
        const unsigned char marker = bytes[at + 1];
        if (marker == 0xFF) { ++at; continue; }
        if (marker == 0xDA || marker == 0xD9) break;                       // görüntü verisi başladı
        const std::size_t length = static_cast<std::size_t>(bytes[at + 2]) << 8 | bytes[at + 3];
        if (length < 2 || length > bytes.size() - at - 2) break;
        const unsigned char* body = bytes.data() + at + 4;
        if (marker == 0xE1 && length > 16 && body[0] == 'E' && body[1] == 'x' && body[2] == 'i' && body[3] == 'f' && body[4] == 0) {
            tiff(at + 10, length - 8);
            break;
        }
        at += 2 + length;
    }
    return info;
}

PhotoInfo PhotoInfoReader::read(const std::string& pathUtf8) {
    try {
        std::vector<unsigned char> bytes;
        if (!ImageReader::readFile(pathUtf8, bytes)) return {};
        PhotoInfo info;
        if (RawDecoder::isRawPath(pathUtf8) && RawDecoder::readInfo(bytes, info)) return info;
        return parse(bytes);
    } catch (const std::exception&) {
        return {};
    }
}

} // namespace Kio
