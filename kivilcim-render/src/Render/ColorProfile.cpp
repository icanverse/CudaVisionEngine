#include "Render/ColorProfile.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace Krender {

namespace {

std::uint32_t be32(const unsigned char* p) {
    return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
           (static_cast<std::uint32_t>(p[2]) << 8) | p[3];
}
std::uint16_t be16(const unsigned char* p) { return static_cast<std::uint16_t>((p[0] << 8) | p[1]); }
float s15f16(const unsigned char* p) { return static_cast<float>(static_cast<std::int32_t>(be32(p)) / 65536.0); }

bool readCurve(const unsigned char* data, std::size_t size, ColorProfile::Curve& curve) {
    if (size < 12) return false;
    if (std::memcmp(data, "curv", 4) == 0) {
        const std::uint32_t count = be32(data + 8);
        if (12 + static_cast<std::size_t>(count) * 2 > size) return false;
        if (count == 0) { curve.kind = ColorProfile::CurveKind::GAMMA; curve.gamma = 1.0f; return true; }
        if (count == 1) { curve.kind = ColorProfile::CurveKind::GAMMA; curve.gamma = be16(data + 12) / 256.0f; return true; }
        curve.kind = ColorProfile::CurveKind::TABLE;
        curve.table.resize(count);
        for (std::uint32_t i = 0; i < count; ++i) curve.table[i] = be16(data + 12 + i * 2) / 65535.0f;
        return true;
    }
    if (std::memcmp(data, "para", 4) == 0) {
        const int type = be16(data + 8);
        static const int counts[] = {1, 3, 4, 5, 7};
        if (type < 0 || type > 4 || 12 + static_cast<std::size_t>(counts[type]) * 4 > size) return false;
        curve.kind = ColorProfile::CurveKind::PARAMETRIC;
        curve.functionType = type;
        curve.params = {};
        for (int i = 0; i < counts[type]; ++i) curve.params[i] = s15f16(data + 12 + i * 4);
        return true;
    }
    return false;
}

ColorProfile::Curve srgbCurve() {
    ColorProfile::Curve curve;
    curve.kind = ColorProfile::CurveKind::PARAMETRIC;
    curve.functionType = 3;
    curve.params = {2.4f, 1.0f / 1.055f, 0.055f / 1.055f, 1.0f / 12.92f, 0.04045f, 0.0f, 0.0f};
    return curve;
}

ColorProfile::Curve gammaCurve(float gamma) {
    ColorProfile::Curve curve;
    curve.gamma = gamma;
    return curve;
}

// 3x3 ters matris (satır düzeni).
std::array<float, 9> invert(const std::array<float, 9>& m) {
    const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (std::fabs(det) < 1e-12) return {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double s = 1.0 / det;
    return {static_cast<float>((e * i - f * h) * s), static_cast<float>((c * h - b * i) * s), static_cast<float>((b * f - c * e) * s),
            static_cast<float>((f * g - d * i) * s), static_cast<float>((a * i - c * g) * s), static_cast<float>((c * d - a * f) * s),
            static_cast<float>((d * h - e * g) * s), static_cast<float>((b * g - a * h) * s), static_cast<float>((a * e - b * d) * s)};
}

std::array<float, 9> multiply(const std::array<float, 9>& x, const std::array<float, 9>& y) {
    std::array<float, 9> r{};
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            r[row * 3 + col] = x[row * 3] * y[col] + x[row * 3 + 1] * y[3 + col] + x[row * 3 + 2] * y[6 + col];
    return r;
}

// ---------------------------------------------------------------- ICC v2 yazımı (yerleşik profiller)
class IccWriter {
public:
    std::vector<unsigned char> write(const ColorProfile& profile) {
        struct Tag { const char* signature; std::vector<unsigned char> data; };
        std::vector<Tag> tags;
        tags.push_back({"desc", description(profile.name)});
        tags.push_back({"cprt", text("No copyright, use freely")});
        tags.push_back({"wtpt", xyz(0.9642f, 1.0f, 0.8249f)});
        tags.push_back({"rXYZ", xyz(profile.toXyz[0], profile.toXyz[3], profile.toXyz[6])});
        tags.push_back({"gXYZ", xyz(profile.toXyz[1], profile.toXyz[4], profile.toXyz[7])});
        tags.push_back({"bXYZ", xyz(profile.toXyz[2], profile.toXyz[5], profile.toXyz[8])});
        const std::vector<unsigned char> trc = curve(profile.curves[0]);
        tags.push_back({"rTRC", trc});
        tags.push_back({"gTRC", trc});
        tags.push_back({"bTRC", trc});

        std::vector<unsigned char> out(128, 0);
        put32(out, static_cast<std::uint32_t>(tags.size()));
        const std::size_t tableStart = out.size();
        out.resize(tableStart + tags.size() * 12, 0);
        for (std::size_t t = 0; t < tags.size(); ++t) {
            while (out.size() % 4) out.push_back(0);
            const std::uint32_t offset = static_cast<std::uint32_t>(out.size());
            out.insert(out.end(), tags[t].data.begin(), tags[t].data.end());
            unsigned char* entry = &out[tableStart + t * 12];
            std::memcpy(entry, tags[t].signature, 4);
            set32(entry + 4, offset);
            set32(entry + 8, static_cast<std::uint32_t>(tags[t].data.size()));
        }
        while (out.size() % 4) out.push_back(0);

        unsigned char* h = out.data();
        set32(h, static_cast<std::uint32_t>(out.size()));
        set32(h + 8, 0x02100000u);                         // sürüm 2.1
        std::memcpy(h + 12, "mntr", 4);
        std::memcpy(h + 16, "RGB ", 4);
        std::memcpy(h + 20, "XYZ ", 4);
        const std::uint16_t date[6] = {2026, 12, 20, 0, 0, 0};
        for (int i = 0; i < 6; ++i) { h[24 + i * 2] = static_cast<unsigned char>(date[i] >> 8); h[25 + i * 2] = date[i] & 0xFF; }
        std::memcpy(h + 36, "acsp", 4);
        set32(h + 68, fixed(0.9642f)); set32(h + 72, fixed(1.0f)); set32(h + 76, fixed(0.8249f));
        return out;
    }

private:
    static std::uint32_t fixed(float v) { return static_cast<std::uint32_t>(static_cast<std::int32_t>(std::lround(v * 65536.0))); }
    static void set32(unsigned char* p, std::uint32_t v) { p[0] = v >> 24; p[1] = (v >> 16) & 0xFF; p[2] = (v >> 8) & 0xFF; p[3] = v & 0xFF; }
    static void put32(std::vector<unsigned char>& out, std::uint32_t v) { unsigned char b[4]; set32(b, v); out.insert(out.end(), b, b + 4); }
    static void put16(std::vector<unsigned char>& out, std::uint16_t v) { out.push_back(v >> 8); out.push_back(v & 0xFF); }

    static std::vector<unsigned char> xyz(float x, float y, float z) {
        std::vector<unsigned char> d = {'X', 'Y', 'Z', ' ', 0, 0, 0, 0};
        put32(d, fixed(x)); put32(d, fixed(y)); put32(d, fixed(z));
        return d;
    }
    static std::vector<unsigned char> text(const std::string& value) {
        std::vector<unsigned char> d = {'t', 'e', 'x', 't', 0, 0, 0, 0};
        d.insert(d.end(), value.begin(), value.end());
        d.push_back(0);
        return d;
    }
    static std::vector<unsigned char> description(const std::string& value) {
        std::vector<unsigned char> d = {'d', 'e', 's', 'c', 0, 0, 0, 0};
        put32(d, static_cast<std::uint32_t>(value.size() + 1));
        d.insert(d.end(), value.begin(), value.end());
        d.push_back(0);
        put32(d, 0); put32(d, 0);          // Unicode: dil, uzunluk
        put16(d, 0); d.push_back(0);       // ScriptCode
        d.insert(d.end(), 67, 0);
        return d;
    }
    static std::vector<unsigned char> curve(const ColorProfile::Curve& c) {
        std::vector<unsigned char> d = {'c', 'u', 'r', 'v', 0, 0, 0, 0};
        if (c.kind == ColorProfile::CurveKind::GAMMA) {
            put32(d, 1);
            put16(d, static_cast<std::uint16_t>(std::lround(c.gamma * 256.0f)));
            return d;
        }
        constexpr int COUNT = 1024;
        put32(d, COUNT);
        for (int i = 0; i < COUNT; ++i) {
            const float v = std::clamp(c.evaluate(i / static_cast<float>(COUNT - 1)), 0.0f, 1.0f);
            put16(d, static_cast<std::uint16_t>(std::lround(v * 65535.0f)));
        }
        return d;
    }
};

ColorProfile makeBuiltin(const char* name, const ColorProfile::Curve& curve, const std::array<float, 9>& toXyz) {
    ColorProfile profile;
    profile.name = name;
    profile.curves = {curve, curve, curve};
    profile.toXyz = toXyz;
    IccWriter writer;
    profile.bytes = writer.write(profile);
    return profile;
}

} // namespace

float ColorProfile::Curve::evaluate(float x) const {
    x = std::clamp(x, 0.0f, 1.0f);
    switch (kind) {
        case CurveKind::GAMMA:
            return std::pow(x, gamma);
        case CurveKind::TABLE: {
            if (table.empty()) return x;
            if (table.size() == 1) return table[0];
            const float position = x * static_cast<float>(table.size() - 1);
            const std::size_t index = std::min(static_cast<std::size_t>(position), table.size() - 2);
            const float t = position - static_cast<float>(index);
            return table[index] * (1.0f - t) + table[index + 1] * t;
        }
        case CurveKind::PARAMETRIC: {
            const float g = params[0], a = params[1], b = params[2], c = params[3], d = params[4], e = params[5], f = params[6];
            switch (functionType) {
                case 0: return std::pow(x, g);
                case 1: return x >= -b / a ? std::pow(std::max(a * x + b, 0.0f), g) : 0.0f;
                case 2: return x >= -b / a ? std::pow(std::max(a * x + b, 0.0f), g) + c : c;
                case 3: return x >= d ? std::pow(std::max(a * x + b, 0.0f), g) : c * x;
                case 4: return x >= d ? std::pow(std::max(a * x + b, 0.0f), g) + e : c * x + f;
                default: return x;
            }
        }
    }
    return x;
}

bool ColorProfile::parse(const std::vector<unsigned char>& icc, ColorProfile& profile, std::string& error) {
    if (icc.size() < 132) { error = "ICC çok kısa"; return false; }
    if (std::memcmp(&icc[36], "acsp", 4) != 0) { error = "ICC değil"; return false; }
    if (std::memcmp(&icc[16], "RGB ", 4) != 0) { error = "RGB olmayan profil desteklenmiyor"; return false; }
    if (std::memcmp(&icc[20], "XYZ ", 4) != 0 && std::memcmp(&icc[20], "Lab ", 4) != 0) { error = "bilinmeyen PCS"; return false; }

    const std::uint32_t count = be32(&icc[128]);
    if (128 + 4 + static_cast<std::size_t>(count) * 12 > icc.size()) { error = "bozuk ICC"; return false; }
    bool hasCurve[3] = {false, false, false};
    bool hasColorant[3] = {false, false, false};
    static const char* const trcTags[] = {"rTRC", "gTRC", "bTRC"};
    static const char* const xyzTags[] = {"rXYZ", "gXYZ", "bXYZ"};
    for (std::uint32_t t = 0; t < count; ++t) {
        const unsigned char* entry = &icc[132 + t * 12];
        const std::uint32_t offset = be32(entry + 4);
        const std::uint32_t size = be32(entry + 8);
        if (static_cast<std::size_t>(offset) + size > icc.size()) continue;
        const unsigned char* data = &icc[offset];
        for (int c = 0; c < 3; ++c) {
            if (std::memcmp(entry, trcTags[c], 4) == 0) hasCurve[c] = readCurve(data, size, profile.curves[c]);
            if (std::memcmp(entry, xyzTags[c], 4) == 0 && size >= 20 && std::memcmp(data, "XYZ ", 4) == 0) {
                profile.toXyz[c] = s15f16(data + 8);
                profile.toXyz[3 + c] = s15f16(data + 12);
                profile.toXyz[6 + c] = s15f16(data + 16);
                hasColorant[c] = true;
            }
        }
        if (std::memcmp(entry, "desc", 4) == 0 && size > 12 && std::memcmp(data, "desc", 4) == 0) {
            const std::uint32_t length = be32(data + 8);
            if (12 + static_cast<std::size_t>(length) <= size && length > 0) profile.name.assign(reinterpret_cast<const char*>(data + 12), length - 1);
        }
    }
    for (int c = 0; c < 3; ++c) {
        if (!hasCurve[c] || !hasColorant[c]) {
            error = "matris/TRC olmayan (LUT) profil desteklenmiyor";
            return false;
        }
    }
    profile.bytes = icc;
    return true;
}

ColorProfile ColorProfile::srgb() {
    static const ColorProfile profile = makeBuiltin("sRGB IEC61966-2.1 (Kivilcim)", srgbCurve(),
        {0.4361f, 0.3851f, 0.1431f, 0.2225f, 0.7169f, 0.0606f, 0.0139f, 0.0971f, 0.7141f});
    return profile;
}

ColorProfile ColorProfile::displayP3() {
    static const ColorProfile profile = makeBuiltin("Display P3 (Kivilcim)", srgbCurve(),
        {0.5151f, 0.2920f, 0.1571f, 0.2412f, 0.6922f, 0.0666f, -0.0011f, 0.0419f, 0.7841f});
    return profile;
}

ColorProfile ColorProfile::adobeRgb() {
    static const ColorProfile profile = makeBuiltin("Adobe RGB (1998) uyumlu (Kivilcim)", gammaCurve(563.0f / 256.0f),
        {0.6097f, 0.2053f, 0.1492f, 0.3111f, 0.6257f, 0.0632f, 0.0195f, 0.0609f, 0.7446f});
    return profile;
}

bool ColorProfile::isSrgbEquivalent() const {
    const ColorProfile reference = srgb();
    for (int i = 0; i < 9; ++i) if (std::fabs(toXyz[i] - reference.toXyz[i]) > 0.003f) return false;
    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i <= 16; ++i) {
            const float x = i / 16.0f;
            if (std::fabs(curves[c].evaluate(x) - reference.curves[0].evaluate(x)) > 0.004f) return false;
        }
    }
    return true;
}

ColorTransform::ColorTransform(const ColorProfile& source, const ColorProfile& destination) {
    identity = (source.isSrgbEquivalent() && destination.isSrgbEquivalent()) || source.bytes == destination.bytes;
    linearMatrix = multiply(invert(destination.toXyz), source.toXyz);
    decode.resize(3 * LUT_SIZE);
    encode.resize(3 * LUT_SIZE);
    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < LUT_SIZE; ++i) decode[c * LUT_SIZE + i] = source.curves[c].evaluate(i / static_cast<float>(LUT_SIZE - 1));
        // Ters eğri: hedef eğrinin yoğun örneklenmiş halinden ikili arama (eğri tekdüze kabul edilir).
        // Yoğun örnekleme de karesel aralıklı: siyaha yakın bölge ince çözülür.
        constexpr int DENSE = 262144;
        std::vector<float> forward(DENSE);
        std::vector<float> forwardX(DENSE);
        for (int i = 0; i < DENSE; ++i) {
            const float t = i / static_cast<float>(DENSE - 1);
            forwardX[i] = t * t * t;   // kodlanmış eksen, sıfıra yakın yoğun
            forward[i] = destination.curves[c].evaluate(forwardX[i]);
        }
        const bool increasing = forward.back() >= forward.front();
        for (int i = 0; i < LUT_SIZE; ++i) {
            const float u = i / static_cast<float>(LUT_SIZE - 1);
            const float y = u * u;   // sqrt(doğrusal) ekseni
            int low = 0, high = DENSE - 1;
            while (low < high) {
                const int middle = (low + high) / 2;
                const bool below = increasing ? forward[middle] < y : forward[middle] > y;
                if (below) low = middle + 1; else high = middle;
            }
            float x = forwardX[low];
            if (low > 0 && forward[low] != forward[low - 1]) {
                const float t = std::clamp((y - forward[low - 1]) / (forward[low] - forward[low - 1]), 0.0f, 1.0f);
                x = forwardX[low - 1] + (forwardX[low] - forwardX[low - 1]) * t;
            }
            encode[c * LUT_SIZE + i] = x;
        }
    }
}

namespace {
inline float lookup(const float* table, float x) {
    const float position = std::clamp(x, 0.0f, 1.0f) * (ColorTransform::LUT_SIZE - 1);
    const int index = std::min(static_cast<int>(position), ColorTransform::LUT_SIZE - 2);
    const float t = position - static_cast<float>(index);
    return table[index] * (1.0f - t) + table[index + 1] * t;
}
} // namespace

void ColorTransform::apply(float* pixels, std::size_t pixelCount, int channels) const {
    if (identity || decode.empty()) return;
    const float* m = linearMatrix.data();
    for (std::size_t p = 0; p < pixelCount; ++p) {
        float* px = pixels + p * channels;
        const float r = lookup(&decode[0], px[0]);
        const float g = lookup(&decode[LUT_SIZE], px[1]);
        const float b = lookup(&decode[2 * LUT_SIZE], px[2]);
        const auto encodeAt = [](float linear) { return std::sqrt(std::max(linear, 0.0f)); };
        px[0] = lookup(&encode[0], encodeAt(m[0] * r + m[1] * g + m[2] * b));
        px[1] = lookup(&encode[LUT_SIZE], encodeAt(m[3] * r + m[4] * g + m[5] * b));
        px[2] = lookup(&encode[2 * LUT_SIZE], encodeAt(m[6] * r + m[7] * g + m[8] * b));
    }
}

bool ColorManagement::toWorkingSpace(float* pixels, std::size_t pixelCount, int channels,
                                     const std::vector<unsigned char>& icc, std::string& note) {
    note.clear();
    if (icc.empty()) return true;
    ColorProfile source;
    std::string error;
    if (!ColorProfile::parse(icc, source, error)) {
        note = "gömülü profil kullanılamadı (" + error + "), sRGB kabul edildi";
        return false;
    }
    if (source.isSrgbEquivalent()) return true;
    const ColorTransform transform(source, ColorProfile::srgb());
    transform.apply(pixels, pixelCount, channels);
    note = "profil " + (source.name.empty() ? std::string("(adsız)") : source.name) + " -> sRGB";
    return true;
}

ColorProfile ColorManagement::output(OutputProfile profile) {
    switch (profile) {
        case OutputProfile::DISPLAY_P3: return ColorProfile::displayP3();
        case OutputProfile::ADOBE_RGB: return ColorProfile::adobeRgb();
        default: return ColorProfile::srgb();
    }
}

void ColorManagement::toOutput(float* pixels, std::size_t pixelCount, int channels, OutputProfile profile) {
    if (profile == OutputProfile::SRGB) return;
    const ColorTransform transform(ColorProfile::srgb(), output(profile));
    transform.apply(pixels, pixelCount, channels);
}

const char* ColorManagement::outputName(OutputProfile profile) {
    switch (profile) {
        case OutputProfile::DISPLAY_P3: return "Display P3";
        case OutputProfile::ADOBE_RGB: return "Adobe RGB";
        default: return "sRGB";
    }
}

} // namespace Krender
