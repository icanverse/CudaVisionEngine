#include "Render/PrintProfile.h"

#include "Render/ColorProfile.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>

namespace Krender {

namespace {

constexpr std::array<float, 3> WHITE = {0.9642f, 1.0f, 0.8249f};     // D50
constexpr std::size_t MAX_GRID = 40'000'000;

using Stage = PrintProfile::Stage;
using Table = PrintProfile::Table;
using Lab = std::array<float, 3>;
using Xyz = std::array<float, 3>;
constexpr Lab WHITE_LAB = {100.0f, 0.0f, 0.0f};

std::uint32_t be32(const unsigned char* p) {
    return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) | (static_cast<std::uint32_t>(p[2]) << 8) | p[3];
}
std::uint16_t be16(const unsigned char* p) { return static_cast<std::uint16_t>((p[0] << 8) | p[1]); }
float s15f16(const unsigned char* p) { return static_cast<float>(static_cast<std::int32_t>(be32(p)) / 65536.0); }

// Dosyadan gelen her uzunluk sınanır.
struct Reader {
    const unsigned char* data = nullptr;
    std::size_t size = 0;
    [[nodiscard]] bool has(std::size_t at, std::size_t count) const { return at <= size && count <= size - at; }
};

bool curveAt(const Reader& reader, std::size_t& at, std::vector<float>& curve) {
    if (!reader.has(at, 12)) return false;
    const unsigned char* p = reader.data + at;
    ColorProfile::Curve parsed;
    std::size_t length = 0;
    if (std::memcmp(p, "curv", 4) == 0) {
        const std::size_t count = be32(p + 8);
        if (count > 65536 || !reader.has(at, 12 + count * 2)) return false;
        length = 12 + count * 2;
        if (count <= 1) {
            parsed.gamma = count == 0 ? 1.0f : be16(p + 12) / 256.0f;
        } else {
            parsed.kind = ColorProfile::CurveKind::TABLE;
            parsed.table.resize(count);
            for (std::size_t i = 0; i < count; ++i) parsed.table[i] = be16(p + 12 + i * 2) / 65535.0f;
        }
    } else if (std::memcmp(p, "para", 4) == 0) {
        static constexpr int COUNTS[] = {1, 3, 4, 5, 7};
        const int type = be16(p + 8);
        if (type > 4 || !reader.has(at, 12 + static_cast<std::size_t>(COUNTS[type]) * 4)) return false;
        length = 12 + static_cast<std::size_t>(COUNTS[type]) * 4;
        parsed.kind = ColorProfile::CurveKind::PARAMETRIC;
        parsed.functionType = type;
        for (int i = 0; i < COUNTS[type]; ++i) parsed.params[i] = s15f16(p + 12 + i * 4);
    } else {
        return false;
    }
    constexpr int SAMPLES = 1024;
    curve.resize(SAMPLES);
    for (int i = 0; i < SAMPLES; ++i) {
        const float value = parsed.evaluate(static_cast<float>(i) / (SAMPLES - 1));
        curve[i] = std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f;
    }
    at += (length + 3) / 4 * 4;
    return true;
}

bool curvesAt(const Reader& reader, std::size_t at, int count, Table& table) {
    Stage stage;
    stage.inputs = stage.outputs = count;
    stage.curves.resize(count);
    for (std::vector<float>& curve : stage.curves) {
        if (!curveAt(reader, at, curve)) return false;
    }
    table.stages.push_back(std::move(stage));
    return true;
}

bool gridSize(const std::vector<int>& points, int outputs, std::size_t& total) {
    total = static_cast<std::size_t>(outputs);
    for (const int count : points) {
        if (count < 2) return false;
        total *= static_cast<std::size_t>(count);
        if (total > MAX_GRID) return false;
    }
    return true;
}

// mft1 / mft2: girdi tabloları → ızgara → çıktı tabloları (PCS Lab olduğundan matris kullanılmaz)
bool readLut(const Reader& reader, int inputs, int outputs, Table& table) {
    if (!reader.has(0, 52)) return false;
    const unsigned char* p = reader.data;
    const bool wide = std::memcmp(p, "mft2", 4) == 0;
    if (p[8] != inputs || p[9] != outputs) return false;
    const int inputEntries = wide ? be16(p + 48) : 256, outputEntries = wide ? be16(p + 50) : 256;
    if (inputEntries < 2 || outputEntries < 2 || inputEntries > 4096 || outputEntries > 4096) return false;
    const std::vector<int> points(inputs, p[10]);
    std::size_t total = 0;
    if (!gridSize(points, outputs, total)) return false;
    std::size_t at = wide ? 52 : 48;
    const std::size_t sample = wide ? 2 : 1;
    if (!reader.has(at, (static_cast<std::size_t>(inputEntries) * inputs + total + static_cast<std::size_t>(outputEntries) * outputs) * sample)) return false;
    const auto take = [&](std::vector<float>& values, std::size_t count) {
        values.resize(count);
        for (std::size_t i = 0; i < count; ++i, at += sample) values[i] = wide ? be16(p + at) / 65535.0f : p[at] / 255.0f;
    };
    Stage before, grid, after;
    before.inputs = before.outputs = inputs;
    before.curves.resize(inputs);
    for (std::vector<float>& curve : before.curves) take(curve, inputEntries);
    grid.kind = Stage::Kind::GRID;
    grid.inputs = inputs;
    grid.outputs = outputs;
    grid.points = points;
    take(grid.grid, total);
    after.inputs = after.outputs = outputs;
    after.curves.resize(outputs);
    for (std::vector<float>& curve : after.curves) take(curve, outputEntries);
    table.stages = {std::move(before), std::move(grid), std::move(after)};
    table.legacyLab = wide;
    return true;
}

// mAB: A → ızgara → M → matris → B; mBA tersi
bool readLutAb(const Reader& reader, int inputs, int outputs, Table& table) {
    if (!reader.has(0, 32)) return false;
    const unsigned char* p = reader.data;
    if (p[8] != inputs || p[9] != outputs) return false;
    const bool toPcs = std::memcmp(p, "mAB ", 4) == 0;
    const std::size_t b = be32(p + 12), matrix = be32(p + 16), m = be32(p + 20), grid = be32(p + 24), a = be32(p + 28);
    const auto addMatrix = [&] {
        if (matrix == 0) return true;
        if (!reader.has(matrix, 48)) return false;
        Stage stage;
        stage.kind = Stage::Kind::MATRIX;
        stage.inputs = stage.outputs = 3;
        for (int i = 0; i < 12; ++i) stage.matrix[i] = s15f16(p + matrix + i * 4);
        table.stages.push_back(std::move(stage));
        return true;
    };
    const auto addGrid = [&] {
        if (grid == 0 || !reader.has(grid, 20)) return false;
        Stage stage;
        stage.kind = Stage::Kind::GRID;
        stage.inputs = inputs;
        stage.outputs = outputs;
        for (int i = 0; i < inputs; ++i) stage.points.push_back(p[grid + i]);
        const int sample = p[grid + 16];
        std::size_t total = 0;
        if ((sample != 1 && sample != 2) || !gridSize(stage.points, outputs, total) || !reader.has(grid + 20, total * sample)) return false;
        stage.grid.resize(total);
        for (std::size_t i = 0; i < total; ++i) stage.grid[i] = sample == 2 ? be16(p + grid + 20 + i * 2) / 65535.0f : p[grid + 20 + i] / 255.0f;
        table.stages.push_back(std::move(stage));
        return true;
    };
    const auto addCurves = [&](std::size_t at, int count) { return at == 0 || curvesAt(reader, at, count, table); };
    table.legacyLab = false;
    return toPcs ? addCurves(a, inputs) && addGrid() && addCurves(m, 3) && addMatrix() && addCurves(b, 3)
                 : addCurves(b, 3) && addMatrix() && addCurves(m, 3) && addGrid() && addCurves(a, outputs);
}

bool readTable(const Reader& reader, int inputs, int outputs, Table& table) {
    if (!reader.has(0, 4)) return false;
    table = {};
    if (std::memcmp(reader.data, "mft1", 4) == 0 || std::memcmp(reader.data, "mft2", 4) == 0) return readLut(reader, inputs, outputs, table);
    if (std::memcmp(reader.data, "mAB ", 4) == 0 || std::memcmp(reader.data, "mBA ", 4) == 0) return readLutAb(reader, inputs, outputs, table);
    return false;
}

float curveValue(const std::vector<float>& curve, float x) {
    const float position = std::clamp(x, 0.0f, 1.0f) * static_cast<float>(curve.size() - 1);
    const std::size_t index = std::min(static_cast<std::size_t>(position), curve.size() - 2);
    const float t = position - static_cast<float>(index);
    return curve[index] * (1.0f - t) + curve[index + 1] * t;
}

// values: en çok 4 kanal
void evaluate(const Table& table, std::array<float, 4>& values) {
    for (const Stage& stage : table.stages) {
        if (stage.kind == Stage::Kind::CURVES) {
            for (int c = 0; c < stage.inputs; ++c) values[c] = curveValue(stage.curves[c], values[c]);
        } else if (stage.kind == Stage::Kind::MATRIX) {
            const std::array<float, 4> v = values;
            for (int r = 0; r < 3; ++r) values[r] = stage.matrix[r * 3] * v[0] + stage.matrix[r * 3 + 1] * v[1] + stage.matrix[r * 3 + 2] * v[2] + stage.matrix[9 + r];
        } else {
            std::array<std::size_t, 4> low{}, step{};
            std::array<float, 4> part{};
            std::size_t stride = static_cast<std::size_t>(stage.outputs);
            for (int i = stage.inputs - 1; i >= 0; --i) {
                const float position = std::clamp(values[i], 0.0f, 1.0f) * static_cast<float>(stage.points[i] - 1);
                const int index = std::min(static_cast<int>(position), stage.points[i] - 2);
                part[i] = position - static_cast<float>(index);
                low[i] = static_cast<std::size_t>(index) * stride;
                step[i] = stride;
                stride *= static_cast<std::size_t>(stage.points[i]);
            }
            std::array<float, 4> sum{};
            for (int corner = 0; corner < (1 << stage.inputs); ++corner) {
                float weight = 1.0f;
                std::size_t at = 0;
                for (int i = 0; i < stage.inputs; ++i) {
                    const bool high = (corner >> i) & 1;
                    weight *= high ? part[i] : 1.0f - part[i];
                    at += low[i] + (high ? step[i] : 0);
                }
                if (weight <= 0.0f) continue;
                for (int c = 0; c < stage.outputs; ++c) sum[c] += weight * stage.grid[at + c];
            }
            values = sum;
        }
    }
}

Xyz xyzOf(const Lab& lab) {
    const float fy = (lab[0] + 16.0f) / 116.0f;
    const float f[3] = {fy + lab[1] / 500.0f, fy, fy - lab[2] / 200.0f};
    Xyz xyz{};
    for (int i = 0; i < 3; ++i) xyz[i] = WHITE[i] * (f[i] > 6.0f / 29.0f ? f[i] * f[i] * f[i] : (f[i] - 4.0f / 29.0f) * 3.0f * 36.0f / 841.0f);
    return xyz;
}

Lab labOf(const Xyz& xyz) {
    float f[3];
    for (int i = 0; i < 3; ++i) {
        const float t = xyz[i] / WHITE[i];
        f[i] = t > 216.0f / 24389.0f ? std::cbrt(t) : t * 841.0f / 108.0f + 4.0f / 29.0f;
    }
    return {116.0f * f[1] - 16.0f, 500.0f * (f[0] - f[1]), 200.0f * (f[1] - f[2])};
}

// Siyah nokta eşleme: tam siyah ↔ baskının siyahı, beyaz yerinde kalır.
Xyz liftBlack(const Xyz& xyz, float black) {
    return {xyz[0] * (1.0f - black) + black * WHITE[0], xyz[1] * (1.0f - black) + black * WHITE[1], xyz[2] * (1.0f - black) + black * WHITE[2]};
}
Xyz dropBlack(const Xyz& xyz, float black) {
    const float scale = 1.0f / (1.0f - black);
    return {(xyz[0] - black * WHITE[0]) * scale, (xyz[1] - black * WHITE[1]) * scale, (xyz[2] - black * WHITE[2]) * scale};
}

struct Srgb {
    ColorProfile profile = ColorProfile::srgb();
    std::array<float, 9> back{};

    Srgb() {
        const std::array<float, 9>& m = profile.toXyz;
        const float det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
        back = {(m[4] * m[8] - m[5] * m[7]) / det, (m[2] * m[7] - m[1] * m[8]) / det, (m[1] * m[5] - m[2] * m[4]) / det,
                (m[5] * m[6] - m[3] * m[8]) / det, (m[0] * m[8] - m[2] * m[6]) / det, (m[2] * m[3] - m[0] * m[5]) / det,
                (m[3] * m[7] - m[4] * m[6]) / det, (m[1] * m[6] - m[0] * m[7]) / det, (m[0] * m[4] - m[1] * m[3]) / det};
    }
    [[nodiscard]] Xyz toXyz(float r, float g, float b) const {
        const float v[3] = {profile.curves[0].evaluate(r), profile.curves[1].evaluate(g), profile.curves[2].evaluate(b)};
        Xyz xyz{};
        for (int i = 0; i < 3; ++i) xyz[i] = profile.toXyz[i * 3] * v[0] + profile.toXyz[i * 3 + 1] * v[1] + profile.toXyz[i * 3 + 2] * v[2];
        return xyz;
    }
    [[nodiscard]] std::array<float, 3> fromXyz(const Xyz& xyz) const {
        std::array<float, 3> rgb{};
        for (int i = 0; i < 3; ++i) {
            const float v = std::clamp(back[i * 3] * xyz[0] + back[i * 3 + 1] * xyz[1] + back[i * 3 + 2] * xyz[2], 0.0f, 1.0f);
            rgb[i] = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
        }
        return rgb;
    }
};

// size³ noktanın her biri için body(r, g, b, sıra); dilimler iş parçacıklarına bölünür.
template <typename Body>
void eachPoint(int size, const Body& body) {
    const int workers = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8);
    std::vector<std::thread> threads;
    for (int w = 0; w < workers; ++w) {
        threads.emplace_back([=, &body] {
            const float unit = 1.0f / static_cast<float>(size - 1);
            for (int b = w; b < size; b += workers) {
                for (int g = 0; g < size; ++g) {
                    for (int r = 0; r < size; ++r) {
                        body(r * unit, g * unit, b * unit, (static_cast<std::size_t>(b) * size + g) * size + r);
                    }
                }
            }
        });
    }
    for (std::thread& thread : threads) thread.join();
}

} // namespace

bool PrintProfile::parse(const std::vector<unsigned char>& icc, PrintProfile& profile, std::string& error) {
    profile = {};
    if (icc.size() < 132 || std::memcmp(&icc[36], "acsp", 4) != 0) { error = "renk profili (ICC) değil"; return false; }
    if (std::memcmp(&icc[16], "CMYK", 4) != 0) { error = "CMYK profili değil"; return false; }
    if (std::memcmp(&icc[20], "Lab ", 4) != 0) { error = "bu profil türü desteklenmiyor"; return false; }
    const std::size_t count = be32(&icc[128]);
    if (count > 1000 || 132 + count * 12 > icc.size()) { error = "profil bozuk"; return false; }
    const auto tag = [&](const char* signature) {
        for (std::size_t t = 0; t < count; ++t) {
            const unsigned char* entry = &icc[132 + t * 12];
            const std::size_t offset = be32(entry + 4), size = be32(entry + 8);
            if (std::memcmp(entry, signature, 4) == 0 && offset <= icc.size() && size <= icc.size() - offset && size > 0) return Reader{&icc[offset], size};
        }
        return Reader{};
    };
    // 1: göreli kolorimetrik; yoksa 0: algısal
    if (!readTable(tag("A2B1"), 4, 3, profile.inkToLab) && !readTable(tag("A2B0"), 4, 3, profile.inkToLab)) { error = "profilde mürekkep tablosu yok"; return false; }
    if (!readTable(tag("B2A1"), 3, 4, profile.labToInk) && !readTable(tag("B2A0"), 3, 4, profile.labToInk)) { error = "profil yalnızca okumak için; baskı tablosu yok"; return false; }
    if (const Reader white = tag("wtpt"); white.has(0, 20)) {
        for (int i = 0; i < 3; ++i) profile.paper[i] = std::clamp(s15f16(white.data + 8 + i * 4), 0.1f, 1.2f);
    }
    if (const Reader text = tag("desc"); text.has(0, 12)) {
        if (std::memcmp(text.data, "desc", 4) == 0) {
            const std::size_t length = be32(text.data + 8);
            if (length > 1 && text.has(12, length)) profile.name.assign(reinterpret_cast<const char*>(text.data + 12), length - 1);
        } else if (std::memcmp(text.data, "mluc", 4) == 0 && text.has(0, 28)) {
            const std::size_t length = be32(text.data + 20), offset = be32(text.data + 24);
            if (text.has(offset, length)) {
                for (std::size_t i = 0; i + 1 < length; i += 2) {
                    const std::uint16_t letter = be16(text.data + offset + i);
                    if (letter >= 32 && letter < 127) profile.name += static_cast<char>(letter);
                }
            }
        }
    }
    while (!profile.name.empty() && (profile.name.back() == 0 || profile.name.back() == ' ')) profile.name.pop_back();
    const Xyz blank = xyzOf(profile.toLab({0.0f, 0.0f, 0.0f, 0.0f}));
    for (int i = 0; i < 3; ++i) profile.unprinted[i] = std::clamp(WHITE[i] / std::max(blank[i], 0.01f), 0.8f, 1.25f);
    // Baskının en koyusu: siyahın karşılığı (renksiz kabul edilir)
    const Lab darkest = profile.toLab(profile.toInk({0.0f, 0.0f, 0.0f}));
    profile.black = std::clamp(xyzOf({std::clamp(darkest[0], 0.0f, 50.0f), 0.0f, 0.0f})[1], 0.0f, 0.2f);
    profile.bytes = icc;
    return true;
}

std::array<float, 4> PrintProfile::toInk(const std::array<float, 3>& lab) const {
    std::array<float, 4> values{};
    if (labToInk.legacyLab) values = {lab[0] / 100.0f * 65280.0f / 65535.0f, (lab[1] + 128.0f) * 256.0f / 65535.0f, (lab[2] + 128.0f) * 256.0f / 65535.0f, 0.0f};
    else values = {lab[0] / 100.0f, (lab[1] + 128.0f) / 255.0f, (lab[2] + 128.0f) / 255.0f, 0.0f};
    evaluate(labToInk, values);
    for (float& value : values) value = std::clamp(value, 0.0f, 1.0f);
    return values;
}

std::array<float, 3> PrintProfile::toLab(const std::array<float, 4>& ink) const {
    std::array<float, 4> values = ink;
    evaluate(inkToLab, values);
    Lab lab{};
    if (inkToLab.legacyLab) lab = {values[0] * 65535.0f / 65280.0f * 100.0f, values[1] * 65535.0f / 256.0f - 128.0f, values[2] * 65535.0f / 256.0f - 128.0f};
    else lab = {values[0] * 100.0f, values[1] * 255.0f - 128.0f, values[2] * 255.0f - 128.0f};
    Xyz xyz = xyzOf(lab);
    for (int i = 0; i < 3; ++i) xyz[i] *= unprinted[i];
    return labOf(xyz);
}

std::vector<float> PrintProof::table(const PrintProfile& profile, bool paperColor) {
    const Srgb srgb;
    const float black = profile.getBlack();
    const std::array<float, 3>& paper = profile.getPaper();
    std::vector<float> result(static_cast<std::size_t>(SIZE) * SIZE * SIZE * 4);
    eachPoint(SIZE, [&](float r, float g, float b, std::size_t index) {
        const Lab wanted = labOf(liftBlack(srgb.toXyz(r, g, b), black));
        const Lab printed = r + g + b >= 3.0f ? WHITE_LAB : profile.toLab(profile.toInk(wanted));
        Xyz seen = xyzOf(printed);
        if (paperColor) {
            for (int i = 0; i < 3; ++i) seen[i] *= paper[i] / WHITE[i];
        } else {
            seen = dropBlack(seen, black);
        }
        const std::array<float, 3> rgb = srgb.fromXyz(seen);
        float* out = &result[index * 4];
        for (int c = 0; c < 3; ++c) out[c] = rgb[c];
        out[3] = std::sqrt((wanted[0] - printed[0]) * (wanted[0] - printed[0]) + (wanted[1] - printed[1]) * (wanted[1] - printed[1]) +
                           (wanted[2] - printed[2]) * (wanted[2] - printed[2]));
    });
    return result;
}

InkTransform::InkTransform(const PrintProfile& profile) : table(static_cast<std::size_t>(SIZE) * SIZE * SIZE * 4) {
    const Srgb srgb;
    eachPoint(SIZE, [&](float r, float g, float b, std::size_t index) {
        const std::array<float, 4> ink = profile.toInk(labOf(liftBlack(srgb.toXyz(r, g, b), profile.getBlack())));
        if (r + g + b >= 3.0f) return;      // beyaz: kâğıt boş kalır
        std::copy(ink.begin(), ink.end(), table.begin() + static_cast<std::ptrdiff_t>(index * 4));
    });
}

void InkTransform::apply(const float* rgb, float* cmyk, std::size_t count) const {
    static constexpr std::size_t STRIDE[3] = {4, SIZE * 4, static_cast<std::size_t>(SIZE) * SIZE * 4};
    for (std::size_t p = 0; p < count; ++p, rgb += 3, cmyk += 4) {
        std::size_t low = 0;
        float part[3];
        for (int i = 0; i < 3; ++i) {
            const float position = std::clamp(rgb[i], 0.0f, 1.0f) * (SIZE - 1);
            const int index = std::min(static_cast<int>(position), SIZE - 2);
            part[i] = position - static_cast<float>(index);
            low += static_cast<std::size_t>(index) * STRIDE[i];
        }
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int corner = 0; corner < 8; ++corner) {
            float weight = 1.0f;
            std::size_t at = low;
            for (int i = 0; i < 3; ++i) {
                const bool high = (corner >> i) & 1;
                weight *= high ? part[i] : 1.0f - part[i];
                if (high) at += STRIDE[i];
            }
            for (int c = 0; c < 4; ++c) sum[c] += weight * table[at + c];
        }
        for (int c = 0; c < 4; ++c) cmyk[c] = sum[c];
    }
}

} // namespace Krender
