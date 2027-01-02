#include "Import/ImageReader.h"

#include "Codec/HeifCodec.h"
#include "Codec/ImageCodecs.h"
#include "Codec/RawDecoder.h"
#include "Codec/WebpCodec.h"
#include "Import/PsdReader.h"
#include "stb_image.h"
#include "stb_image_resize.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace Kio {

namespace {

// RawImage (n kanal, 8/16 bit, üst satır önce) → float, istenen kanal sayısı ve satır düzeni.
void toFloat(const RawImage& raw, int channels, bool bottomUp, FloatImage& out) {
    out.width = raw.width;
    out.height = raw.height;
    out.channels = channels;
    out.sourceBits = raw.bitsPerSample;
    out.iccProfile = raw.iccProfile;
    out.pixels.resize(static_cast<std::size_t>(raw.width) * raw.height * channels);
    const float scale = raw.bitsPerSample == 16 ? 1.0f / 65535.0f : 1.0f / 255.0f;
    const int n = raw.channels;
    for (int y = 0; y < raw.height; ++y) {
        const int targetRow = bottomUp ? raw.height - 1 - y : y;
        float* row = &out.pixels[static_cast<std::size_t>(targetRow) * raw.width * channels];
        for (int x = 0; x < raw.width; ++x) {
            const std::size_t at = (static_cast<std::size_t>(y) * raw.width + x) * n;
            const auto sample = [&](int c) {
                return raw.bitsPerSample == 16 ? raw.samples16[at + c] * scale : raw.samples8[at + c] * scale;
            };
            float r, g, b, a = 1.0f;
            if (n <= 2) {
                r = g = b = sample(0);
                if (n == 2) a = sample(1);
            } else {
                r = sample(0); g = sample(1); b = sample(2);
                if (n == 4) a = sample(3);
            }
            float* p = &row[static_cast<std::size_t>(x) * channels];
            p[0] = r; p[1] = g; p[2] = b;
            if (channels == 4) p[3] = a;
        }
    }
}

bool decodeWithStb(const std::vector<unsigned char>& bytes, RawImage& raw, std::string& error) {
    // Satır düzeni burada üst satır önce istenir; çevirme toFloat'ta yapılır. Bayrak iş parçacığına
    // özeldir: aynı anda okunan görseller (küçük resimler arka planda) birbirini ters çevirmez.
    stbi_set_flip_vertically_on_load_thread(false);
    int width = 0, height = 0, components = 0;
    const auto* data = bytes.data();
    const int size = static_cast<int>(bytes.size());
    bool ok = false;
    if (stbi_is_16_bit_from_memory(data, size)) {
        stbi_us* pixels = stbi_load_16_from_memory(data, size, &width, &height, &components, 0);
        if (pixels != nullptr) {
            raw.bitsPerSample = 16;
            raw.samples16.assign(pixels, pixels + static_cast<std::size_t>(width) * height * components);
            stbi_image_free(pixels);
            ok = true;
        }
    } else {
        stbi_uc* pixels = stbi_load_from_memory(data, size, &width, &height, &components, 0);
        if (pixels != nullptr) {
            raw.bitsPerSample = 8;
            raw.samples8.assign(pixels, pixels + static_cast<std::size_t>(width) * height * components);
            stbi_image_free(pixels);
            ok = true;
        }
    }
    stbi_set_flip_vertically_on_load_thread(true);
    if (!ok) {
        error = stbi_failure_reason() ? stbi_failure_reason() : "görsel çözülemedi";
        return false;
    }
    raw.width = width;
    raw.height = height;
    raw.channels = components;
    raw.iccProfile = ImageCodecs::extractIcc(bytes);
    return true;
}

// Geçerli UTF-8 mi (Windows'ta ANSI kod sayfasıyla gelen yolları ayırmak için).
bool isValidUtf8(const std::string& text) {
    std::size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        int extra = 0;
        if (c < 0x80) extra = 0;
        else if ((c & 0xE0) == 0xC0 && c >= 0xC2) extra = 1;
        else if ((c & 0xF0) == 0xE0) extra = 2;
        else if ((c & 0xF8) == 0xF0 && c <= 0xF4) extra = 3;
        else return false;
        for (int k = 1; k <= extra; ++k) {
            if (i + k >= text.size() || (static_cast<unsigned char>(text[i + k]) & 0xC0) != 0x80) return false;
        }
        i += static_cast<std::size_t>(extra) + 1;
    }
    return true;
}

} // namespace

bool ImageReader::readFile(const std::string& pathUtf8, std::vector<unsigned char>& bytes) {
    // Yol UTF-8 beklenir; geçerli UTF-8 değilse sistem kod sayfası (ANSI) kabul edilir: arayüzün eski
    // dosya diyaloğu (OPENFILENAMEA) ve kayıtlı proje kütüphanesi yolları böyle gelir ("Duvar Kağıdı").
    try {
        const std::filesystem::path path = isValidUtf8(pathUtf8)
            ? std::filesystem::path(std::u8string(pathUtf8.begin(), pathUtf8.end()))
            : std::filesystem::path(pathUtf8);
        std::ifstream file(path, std::ios::binary);
        if (!file) return false;
        bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

std::string ImageReader::helpFor(const std::string& pathUtf8) {
    std::vector<unsigned char> bytes;
    if (!readFile(pathUtf8, bytes) || !HeifCodec::isHeif(bytes)) return {};
    RawImage raw;
    std::string error;
    bool codecMissing = false;
    try {
        HeifCodec::decode(bytes, raw, error, &codecMissing);
    } catch (const std::exception&) {
        return {};
    }
    return codecMissing ? error : std::string();
}

bool ImageReader::read(const std::string& pathUtf8, int channels, bool bottomUp, FloatImage& image, std::string& error) {
    int fullWidth = 0, fullHeight = 0;
    try {
        return readInternal(pathUtf8, channels, bottomUp, false, image, fullWidth, fullHeight, error);
    } catch (const std::exception& exception) {   // bellek yetersizliği vb.: çağıranın iş parçacığı düşmesin
        error = exception.what();
        return false;
    }
}

bool ImageReader::readInternal(const std::string& pathUtf8, int channels, bool bottomUp, bool halfSizeRaw, FloatImage& image,
                               int& rawFullWidth, int& rawFullHeight, std::string& error) {
    rawFullWidth = rawFullHeight = 0;
    if (channels != 3 && channels != 4) {
        error = "geçersiz kanal sayısı";
        return false;
    }
    std::vector<unsigned char> bytes;
    if (!readFile(pathUtf8, bytes)) {
        error = "dosya açılamadı";
        return false;
    }
    return decodeBytes(bytes, pathUtf8, channels, bottomUp, halfSizeRaw, image, rawFullWidth, rawFullHeight, error);
}

bool ImageReader::readMemory(const std::vector<unsigned char>& bytes, const std::string& nameUtf8, int channels, bool bottomUp,
                             FloatImage& image, std::string& error) {
    int fullWidth = 0, fullHeight = 0;
    try {
        return decodeBytes(bytes, nameUtf8, channels, bottomUp, false, image, fullWidth, fullHeight, error);
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
}

bool ImageReader::decodeBytes(const std::vector<unsigned char>& bytes, const std::string& nameUtf8, int channels, bool bottomUp,
                              bool halfSizeRaw, FloatImage& image, int& rawFullWidth, int& rawFullHeight, std::string& error) {
    RawImage raw;
    bool decoded = false;
    if (RawDecoder::isRawPath(nameUtf8)) {
        // RAW (DNG/NEF/ARW TIFF tabanlıdır: TIFF çözücüye düşerse gömülü önizleme okunurdu).
        int fullWidth = 0, fullHeight = 0;
        decoded = RawDecoder::decode(bytes, halfSizeRaw, raw, fullWidth, fullHeight, error);
        rawFullWidth = fullWidth;
        rawFullHeight = fullHeight;
    } else if (WebpCodec::isWebp(bytes)) {
        decoded = WebpCodec::decode(bytes, raw, error);
    } else if (HeifCodec::isHeif(bytes)) {
        decoded = HeifCodec::decode(bytes, raw, error);
    } else if (PsdReader::isPsd(bytes)) {
        decoded = PsdReader::decodeMerged(bytes, raw, error);
    } else {
        decoded = ImageCodecs::isTiff(bytes) ? ImageCodecs::decodeTiff(bytes, raw, error) : decodeWithStb(bytes, raw, error);
    }
    if (!decoded) return false;
    toFloat(raw, channels, bottomUp, image);
    return true;
}

bool ImageReader::readFitted(const std::string& pathUtf8, int maxSide, int channels, bool bottomUp, FloatImage& image,
                             int& originalWidth, int& originalHeight, std::string& error) {
    try {
        return readFittedInternal(pathUtf8, maxSide, channels, bottomUp, image, originalWidth, originalHeight, error);
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
}

bool ImageReader::readFittedInternal(const std::string& pathUtf8, int maxSide, int channels, bool bottomUp, FloatImage& image,
                                     int& originalWidth, int& originalHeight, std::string& error) {
    // RAW: hedef yarım boyuttan küçükse demozaik yerine yarım boyut çözülür (~4 kat hızlı).
    // Boyut çözmeden bilinmediği için önce yarım boyut denenir; maxSide'ı karşılamıyorsa tam çözülür.
    const bool halfSize = maxSide > 0 && RawDecoder::isRawPath(pathUtf8);
    FloatImage full;
    int rawWidth = 0, rawHeight = 0;
    if (!readInternal(pathUtf8, channels, bottomUp, halfSize, full, rawWidth, rawHeight, error)) return false;
    if (halfSize && std::max(full.width, full.height) < maxSide && std::max(rawWidth, rawHeight) > std::max(full.width, full.height)) {
        // Yarım boyut proxy için yetersiz: tam çözülür.
        if (!readInternal(pathUtf8, channels, bottomUp, false, full, rawWidth, rawHeight, error)) return false;
    }
    originalWidth = rawWidth > 0 ? rawWidth : full.width;
    originalHeight = rawHeight > 0 ? rawHeight : full.height;

    const int longSide = std::max(full.width, full.height);
    if (maxSide <= 0 || longSide <= maxSide) {
        image = std::move(full);
        return true;
    }
    const double scale = static_cast<double>(maxSide) / longSide;
    const int width = std::max(1, static_cast<int>(full.width * scale + 0.5));
    const int height = std::max(1, static_cast<int>(full.height * scale + 0.5));
    image.width = width;
    image.height = height;
    image.channels = channels;
    image.sourceBits = full.sourceBits;
    image.iccProfile = std::move(full.iccProfile);
    image.pixels.resize(static_cast<std::size_t>(width) * height * channels);
    if (!stbir_resize_float(full.pixels.data(), full.width, full.height, 0, image.pixels.data(), width, height, 0, channels)) {
        error = "görsel küçültülemedi";
        return false;
    }
    return true;
}

} // namespace Kio
