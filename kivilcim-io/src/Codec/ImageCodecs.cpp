#include "Codec/ImageCodecs.h"

#include "stb_image.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

// stb_image_write'ın zlib sıkıştırıcısı (stb_impl.cpp'de derlenir; başlıkta bildirilmez).
extern "C" unsigned char* stbi_zlib_compress(unsigned char* data, int data_len, int* out_len, int quality);

namespace Kio {

namespace {

// ---------------------------------------------------------------- ortak
std::uint32_t crc32(const unsigned char* data, std::size_t size, std::uint32_t crc = 0) {
    static std::uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        ready = true;
    }
    crc ^= 0xFFFFFFFFu;
    for (std::size_t i = 0; i < size; ++i) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

std::vector<unsigned char> zlibCompress(std::vector<unsigned char>& data) {
    int length = 0;
    unsigned char* packed = stbi_zlib_compress(data.data(), static_cast<int>(data.size()), &length, 8);
    std::vector<unsigned char> out;
    if (packed != nullptr) {
        out.assign(packed, packed + length);
        std::free(packed);
    }
    return out;
}

// ---------------------------------------------------------------- TIFF okuma
class TiffReader {
public:
    TiffReader(const std::vector<unsigned char>& bytes) : data(bytes) {}

    bool read(RawImage& image, std::string& error) {
        if (data.size() < 8) return fail(error, "TIFF çok kısa");
        if (data[0] == 'I' && data[1] == 'I') little = true;
        else if (data[0] == 'M' && data[1] == 'M') little = false;
        else return fail(error, "TIFF değil");
        if (u16(2) == 43) return fail(error, "BigTIFF desteklenmiyor");
        if (u16(2) != 42) return fail(error, "TIFF değil");
        const std::uint32_t ifd = u32(4);
        if (ifd + 2 > data.size()) return fail(error, "bozuk TIFF");

        const int count = u16(ifd);
        for (int i = 0; i < count; ++i) {
            const std::size_t entry = ifd + 2 + static_cast<std::size_t>(i) * 12;
            if (entry + 12 > data.size()) return fail(error, "bozuk TIFF");
            readTag(entry);
        }

        if (width <= 0 || height <= 0 || width > 65535 || height > 65535) return fail(error, "geçersiz TIFF boyutu");
        if (sampleFormat != 1) return fail(error, "float / işaretli TIFF desteklenmiyor");
        if (planar != 1) return fail(error, "düzlemsel (planar) TIFF desteklenmiyor");
        if (bits.empty()) bits.push_back(1);
        const int bitDepth = bits[0];
        if (bitDepth != 8 && bitDepth != 16) return fail(error, "yalnızca 8 ve 16 bit TIFF desteklenir");
        for (int b : bits) if (b != bitDepth) return fail(error, "kanallar farklı bit derinliğinde");
        if (photometric != 0 && photometric != 1 && photometric != 2) return fail(error, "CMYK / palet / Lab TIFF desteklenmiyor");
        if (samplesPerPixel < 1 || samplesPerPixel > 4) return fail(error, "desteklenmeyen kanal sayısı");
        if (photometric == 2 && samplesPerPixel < 3) return fail(error, "bozuk RGB TIFF");
        if (compression != 1 && compression != 5 && compression != 8 && compression != 32946 && compression != 32773) {
            return fail(error, "desteklenmeyen TIFF sıkıştırması (" + std::to_string(compression) + ")");
        }

        const int bytesPerSample = bitDepth / 8;
        const std::size_t pixelBytes = static_cast<std::size_t>(samplesPerPixel) * bytesPerSample;
        std::vector<unsigned char> pixels(static_cast<std::size_t>(width) * height * pixelBytes);

        const bool tiled = tileWidth > 0 && tileHeight > 0 && !tileOffsets.empty();
        const int blockWidth = tiled ? tileWidth : width;
        const int blockHeight = tiled ? tileHeight : std::min(rowsPerStrip > 0 ? rowsPerStrip : height, height);
        const std::vector<std::uint32_t>& offsets = tiled ? tileOffsets : stripOffsets;
        const std::vector<std::uint32_t>& counts = tiled ? tileCounts : stripCounts;
        if (offsets.empty() || offsets.size() != counts.size()) return fail(error, "TIFF şerit bilgisi eksik");
        const int blocksAcross = tiled ? (width + blockWidth - 1) / blockWidth : 1;

        const std::size_t blockRowBytes = static_cast<std::size_t>(blockWidth) * pixelBytes;
        for (std::size_t b = 0; b < offsets.size(); ++b) {
            if (static_cast<std::size_t>(offsets[b]) + counts[b] > data.size()) return fail(error, "bozuk TIFF şeridi");
            std::vector<unsigned char> block;
            const std::size_t expected = blockRowBytes * blockHeight;
            if (!decompress(&data[offsets[b]], counts[b], expected, block)) return fail(error, "TIFF şeridi çözülemedi");
            if (block.size() < expected) block.resize(expected, 0);
            if (predictor == 2) undoPredictor(block, blockWidth, blockHeight, bytesPerSample);

            const int originX = tiled ? static_cast<int>(b % blocksAcross) * blockWidth : 0;
            const int originY = tiled ? static_cast<int>(b / blocksAcross) * blockHeight : static_cast<int>(b) * blockHeight;
            for (int y = 0; y < blockHeight; ++y) {
                const int row = originY + y;
                if (row >= height) break;
                const int columns = std::min(blockWidth, width - originX);
                if (columns <= 0) continue;
                std::memcpy(&pixels[(static_cast<std::size_t>(row) * width + originX) * pixelBytes],
                            &block[static_cast<std::size_t>(y) * blockRowBytes], static_cast<std::size_t>(columns) * pixelBytes);
            }
        }

        image.width = width;
        image.height = height;
        image.channels = samplesPerPixel;
        image.bitsPerSample = bitDepth;
        image.iccProfile = icc;
        const std::size_t samples = static_cast<std::size_t>(width) * height * samplesPerPixel;
        if (bitDepth == 8) {
            image.samples8.assign(pixels.begin(), pixels.end());
            if (photometric == 0) for (auto& v : image.samples8) v = static_cast<std::uint8_t>(255 - v);
        } else {
            image.samples16.resize(samples);
            for (std::size_t i = 0; i < samples; ++i) {
                const unsigned char* p = &pixels[i * 2];
                image.samples16[i] = little ? static_cast<std::uint16_t>(p[0] | (p[1] << 8))
                                            : static_cast<std::uint16_t>((p[0] << 8) | p[1]);
            }
            if (photometric == 0) for (auto& v : image.samples16) v = static_cast<std::uint16_t>(65535 - v);
        }
        return true;
    }

private:
    const std::vector<unsigned char>& data;
    bool little = true;
    int width = 0, height = 0, compression = 1, photometric = 2, samplesPerPixel = 1, planar = 1, predictor = 1;
    int sampleFormat = 1, rowsPerStrip = 0, tileWidth = 0, tileHeight = 0;
    std::vector<int> bits;
    std::vector<std::uint32_t> stripOffsets, stripCounts, tileOffsets, tileCounts;
    std::vector<unsigned char> icc;

    static bool fail(std::string& error, const std::string& message) {
        error = message;
        return false;
    }

    std::uint16_t u16(std::size_t at) const {
        if (at + 2 > data.size()) return 0;
        return little ? static_cast<std::uint16_t>(data[at] | (data[at + 1] << 8))
                      : static_cast<std::uint16_t>((data[at] << 8) | data[at + 1]);
    }
    std::uint32_t u32(std::size_t at) const {
        if (at + 4 > data.size()) return 0;
        return little ? static_cast<std::uint32_t>(data[at] | (data[at + 1] << 8) | (data[at + 2] << 16) | (static_cast<std::uint32_t>(data[at + 3]) << 24))
                      : static_cast<std::uint32_t>((static_cast<std::uint32_t>(data[at]) << 24) | (data[at + 1] << 16) | (data[at + 2] << 8) | data[at + 3]);
    }

    std::vector<std::uint32_t> values(std::size_t entry) const {
        const int type = u16(entry + 2);
        const std::uint32_t count = u32(entry + 4);
        const int size = type == 3 ? 2 : type == 4 ? 4 : type == 1 ? 1 : 0;
        std::vector<std::uint32_t> out;
        if (size == 0 || count > 10'000'000) return out;
        const std::size_t at = static_cast<std::size_t>(size) * count <= 4 ? entry + 8 : u32(entry + 8);
        out.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::size_t p = at + static_cast<std::size_t>(i) * size;
            out.push_back(size == 2 ? u16(p) : size == 4 ? u32(p) : (p < data.size() ? data[p] : 0));
        }
        return out;
    }

    void readTag(std::size_t entry) {
        const int tag = u16(entry);
        if (tag == 34675) {   // ICC
            const std::uint32_t count = u32(entry + 4);
            const std::size_t at = count <= 4 ? entry + 8 : u32(entry + 8);
            if (at + count <= data.size()) icc.assign(data.begin() + at, data.begin() + at + count);
            return;
        }
        const std::vector<std::uint32_t> v = values(entry);
        if (v.empty()) return;
        switch (tag) {
            case 256: width = static_cast<int>(v[0]); break;
            case 257: height = static_cast<int>(v[0]); break;
            case 258: bits.assign(v.begin(), v.end()); break;
            case 259: compression = static_cast<int>(v[0]); break;
            case 262: photometric = static_cast<int>(v[0]); break;
            case 273: stripOffsets = v; break;
            case 277: samplesPerPixel = static_cast<int>(v[0]); break;
            case 278: rowsPerStrip = static_cast<int>(v[0]); break;
            case 279: stripCounts = v; break;
            case 284: planar = static_cast<int>(v[0]); break;
            case 317: predictor = static_cast<int>(v[0]); break;
            case 322: tileWidth = static_cast<int>(v[0]); break;
            case 323: tileHeight = static_cast<int>(v[0]); break;
            case 324: tileOffsets = v; break;
            case 325: tileCounts = v; break;
            case 339: sampleFormat = static_cast<int>(v[0]); break;
            default: break;
        }
    }

    bool decompress(const unsigned char* in, std::size_t size, std::size_t expected, std::vector<unsigned char>& out) const {
        switch (compression) {
            case 1:
                out.assign(in, in + size);
                return true;
            case 8:
            case 32946: {
                out.resize(expected);
                const int written = stbi_zlib_decode_buffer(reinterpret_cast<char*>(out.data()), static_cast<int>(expected),
                                                            reinterpret_cast<const char*>(in), static_cast<int>(size));
                if (written < 0) return false;
                out.resize(static_cast<std::size_t>(written));
                return true;
            }
            case 32773: {   // PackBits
                out.clear();
                out.reserve(expected);
                std::size_t i = 0;
                while (i < size && out.size() < expected) {
                    const int n = static_cast<signed char>(in[i++]);
                    if (n >= 0) {
                        const std::size_t length = static_cast<std::size_t>(n) + 1;
                        if (i + length > size) return false;
                        out.insert(out.end(), in + i, in + i + length);
                        i += length;
                    } else if (n != -128) {
                        if (i >= size) return false;
                        out.insert(out.end(), static_cast<std::size_t>(1 - n), in[i++]);
                    }
                }
                return true;
            }
            case 5: return lzw(in, size, expected, out);
            default: return false;
        }
    }

    // TIFF LZW (MSB önce, erken kod genişliği değişimi).
    static bool lzw(const unsigned char* in, std::size_t size, std::size_t expected, std::vector<unsigned char>& out) {
        out.clear();
        out.reserve(expected);
        std::vector<std::vector<unsigned char>> table;
        auto reset = [&] {
            table.assign(258, {});
            for (int i = 0; i < 256; ++i) table[i] = {static_cast<unsigned char>(i)};
        };
        reset();
        int codeWidth = 9;
        std::size_t bitPosition = 0;
        int previous = -1;
        const std::size_t totalBits = size * 8;
        while (bitPosition + codeWidth <= totalBits && out.size() < expected) {
            int code = 0;
            for (int k = 0; k < codeWidth; ++k, ++bitPosition) {
                code = (code << 1) | ((in[bitPosition >> 3] >> (7 - (bitPosition & 7))) & 1);
            }
            if (code == 257) break;
            if (code == 256) {
                reset();
                codeWidth = 9;
                previous = -1;
                continue;
            }
            std::vector<unsigned char> entry;
            if (code < static_cast<int>(table.size())) {
                entry = table[code];
                if (previous >= 0) {
                    std::vector<unsigned char> added = table[previous];
                    added.push_back(entry[0]);
                    table.push_back(std::move(added));
                }
            } else if (previous >= 0 && code == static_cast<int>(table.size())) {
                entry = table[previous];
                entry.push_back(table[previous][0]);
                table.push_back(entry);
            } else {
                return false;
            }
            out.insert(out.end(), entry.begin(), entry.end());
            previous = code;
            const std::size_t next = table.size() + 1;
            if (next >= 4096) codeWidth = 12;
            else if (next >= 2048) codeWidth = 12;
            else if (next >= 1024) codeWidth = 11;
            else if (next >= 512) codeWidth = 10;
        }
        return true;
    }

    void undoPredictor(std::vector<unsigned char>& block, int blockWidth, int blockHeight, int bytesPerSample) const {
        const int stride = samplesPerPixel;
        for (int y = 0; y < blockHeight; ++y) {
            if (bytesPerSample == 1) {
                unsigned char* row = &block[static_cast<std::size_t>(y) * blockWidth * stride];
                for (int i = stride; i < blockWidth * stride; ++i) row[i] = static_cast<unsigned char>(row[i] + row[i - stride]);
            } else {
                unsigned char* row = &block[static_cast<std::size_t>(y) * blockWidth * stride * 2];
                for (int i = stride; i < blockWidth * stride; ++i) {
                    unsigned char* cur = &row[i * 2];
                    const unsigned char* prev = &row[(i - stride) * 2];
                    const int a = little ? (cur[0] | (cur[1] << 8)) : ((cur[0] << 8) | cur[1]);
                    const int b = little ? (prev[0] | (prev[1] << 8)) : ((prev[0] << 8) | prev[1]);
                    const int sum = (a + b) & 0xFFFF;
                    if (little) { cur[0] = sum & 0xFF; cur[1] = static_cast<unsigned char>(sum >> 8); }
                    else { cur[0] = static_cast<unsigned char>(sum >> 8); cur[1] = sum & 0xFF; }
                }
            }
        }
    }
};

// ---------------------------------------------------------------- TIFF yazma (küçük uçlu)
class TiffWriter {
public:
    std::vector<unsigned char> write(const RawImage& image, int dpi) {
        const int bytesPerSample = image.bitsPerSample / 8;
        const std::size_t rowBytes = static_cast<std::size_t>(image.width) * image.channels * bytesPerSample;
        std::vector<unsigned char> raw(rowBytes * image.height);
        const std::size_t samples = static_cast<std::size_t>(image.width) * image.height * image.channels;
        if (bytesPerSample == 1) {
            std::memcpy(raw.data(), image.samples8.data(), samples);
        } else {
            for (std::size_t i = 0; i < samples; ++i) {
                raw[i * 2] = image.samples16[i] & 0xFF;
                raw[i * 2 + 1] = static_cast<unsigned char>(image.samples16[i] >> 8);
            }
        }
        // Tahmin edici 2 (yatay fark): sıkıştırmayı belirgin iyileştirir.
        const int stride = image.channels;
        for (int y = 0; y < image.height; ++y) {
            unsigned char* row = &raw[static_cast<std::size_t>(y) * rowBytes];
            if (bytesPerSample == 1) {
                for (int i = image.width * stride - 1; i >= stride; --i) row[i] = static_cast<unsigned char>(row[i] - row[i - stride]);
            } else {
                for (int i = image.width * stride - 1; i >= stride; --i) {
                    const int a = row[i * 2] | (row[i * 2 + 1] << 8);
                    const int b = row[(i - stride) * 2] | (row[(i - stride) * 2 + 1] << 8);
                    const int d = (a - b) & 0xFFFF;
                    row[i * 2] = d & 0xFF;
                    row[i * 2 + 1] = static_cast<unsigned char>(d >> 8);
                }
            }
        }
        const std::vector<unsigned char> packed = zlibCompress(raw);
        if (packed.empty()) return {};

        // Düzen: başlık (8) | görüntü | bit derinlikleri | çözünürlük | ICC | IFD
        bytes.clear();
        put("II", 2); u16(42); u32(0);
        const std::uint32_t imageOffset = 8;
        bytes.insert(bytes.end(), packed.begin(), packed.end());
        align();
        const std::uint32_t bitsOffset = static_cast<std::uint32_t>(bytes.size());
        for (int c = 0; c < image.channels; ++c) u16(static_cast<std::uint16_t>(image.bitsPerSample));
        align();
        const std::uint32_t resolutionOffset = static_cast<std::uint32_t>(bytes.size());
        u32(static_cast<std::uint32_t>(std::max(dpi, 1))); u32(1);
        const std::uint32_t iccOffset = static_cast<std::uint32_t>(bytes.size());
        bytes.insert(bytes.end(), image.iccProfile.begin(), image.iccProfile.end());
        align();

        struct Tag { std::uint16_t tag, type; std::uint32_t count, value; };
        std::vector<Tag> tags = {
            {256, 4, 1, static_cast<std::uint32_t>(image.width)},
            {257, 4, 1, static_cast<std::uint32_t>(image.height)},
            {258, 3, static_cast<std::uint32_t>(image.channels),
             image.channels <= 2 ? static_cast<std::uint32_t>(image.bitsPerSample | (image.channels == 2 ? image.bitsPerSample << 16 : 0)) : bitsOffset},
            {259, 3, 1, 8},
            {262, 3, 1, image.isCmyk ? 5u : image.channels >= 3 ? 2u : 1u},
            {273, 4, 1, imageOffset},
            {277, 3, 1, static_cast<std::uint32_t>(image.channels)},
            {278, 4, 1, static_cast<std::uint32_t>(image.height)},
            {279, 4, 1, static_cast<std::uint32_t>(packed.size())},
            {282, 5, 1, resolutionOffset},
            {283, 5, 1, resolutionOffset},
            {284, 3, 1, 1},
            {296, 3, 1, 2},
            {317, 3, 1, 2},
        };
        if (image.channels == 2 || (image.channels == 4 && !image.isCmyk)) tags.push_back({338, 3, 1, 2});   // ilişkisiz alfa
        if (!image.iccProfile.empty()) tags.push_back({34675, 7, static_cast<std::uint32_t>(image.iccProfile.size()), iccOffset});
        std::sort(tags.begin(), tags.end(), [](const Tag& a, const Tag& b) { return a.tag < b.tag; });

        const std::uint32_t ifdOffset = static_cast<std::uint32_t>(bytes.size());
        u16(static_cast<std::uint16_t>(tags.size()));
        for (const Tag& tag : tags) {
            u16(tag.tag); u16(tag.type); u32(tag.count);
            if (tag.type == 3 && tag.count == 1) { u16(static_cast<std::uint16_t>(tag.value)); u16(0); }
            else u32(tag.value);
        }
        u32(0);
        std::memcpy(&bytes[4], &ifdOffset, 4);
        return std::move(bytes);
    }

private:
    std::vector<unsigned char> bytes;
    void put(const char* s, std::size_t n) { bytes.insert(bytes.end(), s, s + n); }
    void u16(std::uint16_t v) { bytes.push_back(v & 0xFF); bytes.push_back(static_cast<unsigned char>(v >> 8)); }
    void u32(std::uint32_t v) { u16(static_cast<std::uint16_t>(v & 0xFFFF)); u16(static_cast<std::uint16_t>(v >> 16)); }
    void align() { if (bytes.size() & 1) bytes.push_back(0); }
};

// ---------------------------------------------------------------- PNG (16 bit)
void pngChunk(std::vector<unsigned char>& out, const char* type, const std::vector<unsigned char>& body) {
    const std::uint32_t length = static_cast<std::uint32_t>(body.size());
    out.push_back(length >> 24); out.push_back((length >> 16) & 0xFF); out.push_back((length >> 8) & 0xFF); out.push_back(length & 0xFF);
    const std::size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), body.begin(), body.end());
    const std::uint32_t crc = crc32(&out[start], out.size() - start);
    out.push_back(crc >> 24); out.push_back((crc >> 16) & 0xFF); out.push_back((crc >> 8) & 0xFF); out.push_back(crc & 0xFF);
}

void be32(std::vector<unsigned char>& out, std::uint32_t v) {
    out.push_back(v >> 24); out.push_back((v >> 16) & 0xFF); out.push_back((v >> 8) & 0xFF); out.push_back(v & 0xFF);
}

std::uint32_t readBe32(const unsigned char* p) {
    return (static_cast<std::uint32_t>(p[0]) << 24) | (p[1] << 16) | (p[2] << 8) | p[3];
}

} // namespace

bool ImageCodecs::isTiff(const std::vector<unsigned char>& bytes) {
    return bytes.size() >= 4 && ((bytes[0] == 'I' && bytes[1] == 'I' && bytes[2] == 42 && bytes[3] == 0) ||
                                 (bytes[0] == 'M' && bytes[1] == 'M' && bytes[2] == 0 && bytes[3] == 42));
}

bool ImageCodecs::decodeTiff(const std::vector<unsigned char>& bytes, RawImage& image, std::string& error) {
    TiffReader reader(bytes);
    return reader.read(image, error);
}

std::vector<unsigned char> ImageCodecs::encodeTiff(const RawImage& image, int dpi) {
    if (image.width <= 0 || image.height <= 0 || (image.bitsPerSample != 8 && image.bitsPerSample != 16)) return {};
    TiffWriter writer;
    return writer.write(image, dpi);
}

std::vector<unsigned char> ImageCodecs::encodePng16(const RawImage& image, int dpi) {
    if (image.width <= 0 || image.height <= 0 || image.channels < 1 || image.channels > 4) return {};
    const int colorType = image.channels == 1 ? 0 : image.channels == 2 ? 4 : image.channels == 3 ? 2 : 6;
    const std::size_t rowBytes = static_cast<std::size_t>(image.width) * image.channels * 2;
    const int bpp = image.channels * 2;

    // Satır başına filtre: 0 (yok) ve 1 (sol fark) arasından mutlak toplamı küçük olan.
    std::vector<unsigned char> filtered;
    filtered.reserve((rowBytes + 1) * image.height);
    std::vector<unsigned char> row(rowBytes), sub(rowBytes);
    for (int y = 0; y < image.height; ++y) {
        const std::uint16_t* in = &image.samples16[static_cast<std::size_t>(y) * image.width * image.channels];
        for (int i = 0; i < image.width * image.channels; ++i) {
            row[i * 2] = static_cast<unsigned char>(in[i] >> 8);
            row[i * 2 + 1] = in[i] & 0xFF;
        }
        long long costNone = 0, costSub = 0;
        for (std::size_t i = 0; i < rowBytes; ++i) {
            sub[i] = static_cast<unsigned char>(row[i] - (i >= static_cast<std::size_t>(bpp) ? row[i - bpp] : 0));
            costNone += static_cast<signed char>(row[i]) < 0 ? -static_cast<signed char>(row[i]) : static_cast<signed char>(row[i]);
            costSub += static_cast<signed char>(sub[i]) < 0 ? -static_cast<signed char>(sub[i]) : static_cast<signed char>(sub[i]);
        }
        const bool useSub = costSub < costNone;
        filtered.push_back(useSub ? 1 : 0);
        const std::vector<unsigned char>& chosen = useSub ? sub : row;
        filtered.insert(filtered.end(), chosen.begin(), chosen.end());
    }
    const std::vector<unsigned char> packed = zlibCompress(filtered);
    if (packed.empty()) return {};

    std::vector<unsigned char> out = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    std::vector<unsigned char> header;
    be32(header, static_cast<std::uint32_t>(image.width));
    be32(header, static_cast<std::uint32_t>(image.height));
    header.insert(header.end(), {16, static_cast<unsigned char>(colorType), 0, 0, 0});
    pngChunk(out, "IHDR", header);
    if (dpi > 0) {
        std::vector<unsigned char> phys;
        const std::uint32_t perMeter = static_cast<std::uint32_t>(dpi / 0.0254 + 0.5);
        be32(phys, perMeter); be32(phys, perMeter); phys.push_back(1);
        pngChunk(out, "pHYs", phys);
    }
    if (!image.iccProfile.empty()) {
        std::vector<unsigned char> icc = image.iccProfile;
        std::vector<unsigned char> body = {'I', 'C', 'C', 0, 0};
        const std::vector<unsigned char> zipped = zlibCompress(icc);
        body.insert(body.end(), zipped.begin(), zipped.end());
        pngChunk(out, "iCCP", body);
    }
    pngChunk(out, "IDAT", packed);
    pngChunk(out, "IEND", {});
    return out;
}

std::vector<unsigned char> ImageCodecs::extractIcc(const std::vector<unsigned char>& bytes) {
    // PNG: iCCP (ad, 0, yöntem, zlib)
    if (bytes.size() > 8 && bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G') {
        std::size_t at = 8;
        while (at + 12 <= bytes.size()) {
            const std::uint32_t length = readBe32(&bytes[at]);
            if (at + 12 + length > bytes.size()) break;
            const unsigned char* type = &bytes[at + 4];
            const unsigned char* body = &bytes[at + 8];
            if (std::memcmp(type, "iCCP", 4) == 0) {
                std::size_t name = 0;
                while (name < length && body[name] != 0) ++name;
                if (name + 2 >= length) return {};
                int outLength = 0;
                char* icc = stbi_zlib_decode_malloc(reinterpret_cast<const char*>(body + name + 2),
                                                    static_cast<int>(length - name - 2), &outLength);
                if (icc == nullptr) return {};
                std::vector<unsigned char> out(icc, icc + outLength);
                std::free(icc);
                return out;
            }
            if (std::memcmp(type, "IDAT", 4) == 0) break;
            at += 12 + length;
        }
        return {};
    }
    // JPEG: APP2 "ICC_PROFILE\0" parçaları (sıra numarasıyla)
    if (bytes.size() > 4 && bytes[0] == 0xFF && bytes[1] == 0xD8) {
        std::vector<std::vector<unsigned char>> parts;
        std::size_t at = 2;
        while (at + 4 <= bytes.size() && bytes[at] == 0xFF) {
            const unsigned char marker = bytes[at + 1];
            if (marker == 0xDA || marker == 0xD9) break;
            const std::size_t length = (static_cast<std::size_t>(bytes[at + 2]) << 8) | bytes[at + 3];
            if (at + 2 + length > bytes.size() || length < 2) break;
            const unsigned char* body = &bytes[at + 4];
            if (marker == 0xE2 && length >= 16 && std::memcmp(body, "ICC_PROFILE\0", 12) == 0) {
                const int index = body[12];
                const int total = body[13];
                if (index >= 1 && index <= total) {
                    if (parts.size() < static_cast<std::size_t>(total)) parts.resize(total);
                    parts[index - 1].assign(body + 14, body + (length - 2));
                }
            }
            at += 2 + length;
        }
        std::vector<unsigned char> out;
        for (const auto& part : parts) {
            if (part.empty()) return {};
            out.insert(out.end(), part.begin(), part.end());
        }
        return out;
    }
    return {};
}

} // namespace Kio
