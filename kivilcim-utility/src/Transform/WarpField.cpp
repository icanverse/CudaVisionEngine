#include "Transform/WarpField.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <sstream>

namespace Kutil {

namespace {

constexpr float NOTHING = 1e-6f;            // uzun kenarın oranı: bundan küçük kayma görünmez
constexpr int LIMIT = 32000;                // dosyada 16 bit: en büyük kayma bu sayıya ölçeklenir
constexpr int ZERO_RUN = 32767;             // ardından gelen sayı kadar hücre sıfır
constexpr char DIGITS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::uint64_t nextRevision() {
    static std::atomic<std::uint64_t> counter{0};
    return ++counter;
}

std::string toText(const std::vector<std::uint16_t>& words) {
    std::string text;
    text.reserve(words.size() * 3);
    unsigned int bits = 0;
    int held = 0;
    const auto push = [&](unsigned int byte) {
        bits = bits << 8 | byte;
        for (held += 8; held >= 6; held -= 6) text += DIGITS[bits >> (held - 6) & 63];
    };
    for (const std::uint16_t word : words) {
        push(word & 0xFF);
        push(word >> 8);
    }
    if (held > 0) text += DIGITS[bits << (6 - held) & 63];
    return text;
}

bool fromText(const std::string& text, std::vector<std::uint16_t>& words) {
    int table[256];
    std::fill(std::begin(table), std::end(table), -1);
    for (int i = 0; i < 64; ++i) table[static_cast<unsigned char>(DIGITS[i])] = i;
    std::vector<unsigned char> bytes;
    unsigned int bits = 0;
    int held = 0;
    for (const char c : text) {
        const int value = table[static_cast<unsigned char>(c)];
        if (value < 0) return false;
        bits = bits << 6 | static_cast<unsigned int>(value);
        held += 6;
        if (held >= 8) {
            held -= 8;
            bytes.push_back(static_cast<unsigned char>(bits >> held));
        }
    }
    words.resize(bytes.size() / 2);
    for (std::size_t i = 0; i < words.size(); ++i) words[i] = static_cast<std::uint16_t>(bytes[i * 2] | bytes[i * 2 + 1] << 8);
    return true;
}

} // namespace

WarpField::WarpField(int imageWidth, int imageHeight) {
    const float side = static_cast<float>(std::max({imageWidth, imageHeight, 1}));
    scaleX = std::max(imageWidth, 1) / side;
    scaleY = std::max(imageHeight, 1) / side;
    width = std::max(4, static_cast<int>(std::lround(LONG_SIDE * scaleX)));
    height = std::max(4, static_cast<int>(std::lround(LONG_SIDE * scaleY)));
    offsets.assign(static_cast<std::size_t>(width) * height * 2, 0.0f);
    touch();
}

void WarpField::touch() {
    revision = nextRevision();
}

void WarpField::sampleAt(const std::vector<float>& values, float x, float y, float& dx, float& dy) const {
    x = std::clamp(x, 0.0f, width - 1.0f);
    y = std::clamp(y, 0.0f, height - 1.0f);
    const int x0 = std::min(static_cast<int>(x), width - 2), y0 = std::min(static_cast<int>(y), height - 2);
    const float fx = x - x0, fy = y - y0;
    const float* low = values.data() + (static_cast<std::size_t>(y0) * width + x0) * 2;
    const float* high = low + static_cast<std::size_t>(width) * 2;
    const auto mix = [&](int c) {
        return (low[c] * (1.0f - fx) + low[c + 2] * fx) * (1.0f - fy) + (high[c] * (1.0f - fx) + high[c + 2] * fx) * fy;
    };
    dx = mix(0);
    dy = mix(1);
}

void WarpField::apply(const WarpBrush& brush, const RoiPoint& center, const RoiPoint& move, const std::function<float(const RoiPoint&)>& limit) {
    if (offsets.empty() || brush.radius <= 0.0f) return;
    // Uzun kenar oranında çalışılır: fırça dairedir, görüntünün en boyundan etkilenmez.
    const float moveX = move.x * scaleX * brush.strength, moveY = move.y * scaleY * brush.strength;
    const float length = std::hypot(moveX, moveY);
    if (brush.mode == WarpBrushMode::PUSH && length <= 0.0f) return;
    // Uzun hareket bölünür: tek adımda yarıçapın çeyreğinden fazla itmek görüntüyü katlar.
    const int steps = brush.mode == WarpBrushMode::PUSH ? std::clamp(static_cast<int>(std::ceil(length / (brush.radius * 0.25f))), 1, 64) : 1;
    const float cell = scaleX / width, cellY = scaleY / height;

    for (int step = 0; step < steps; ++step) {
        const std::vector<float> before = offsets;
        const float along = (step + 0.5f) / steps - 1.0f;   // merkez hareketin sonundadır
        const bool pushing = brush.mode == WarpBrushMode::PUSH;
        const float cx = center.x * scaleX + (pushing ? move.x * scaleX * along : 0.0f);
        const float cy = center.y * scaleY + (pushing ? move.y * scaleY * along : 0.0f);
        const int left = std::max(0, static_cast<int>((cx - brush.radius) / cell)), right = std::min(width - 1, static_cast<int>((cx + brush.radius) / cell) + 1);
        const int top = std::max(0, static_cast<int>((cy - brush.radius) / cellY)), bottom = std::min(height - 1, static_cast<int>((cy + brush.radius) / cellY) + 1);
        for (int j = top; j <= bottom; ++j) {
            for (int i = left; i <= right; ++i) {
                const float px = (i + 0.5f) * cell, py = (j + 0.5f) * cellY;
                const float rx = px - cx, ry = py - cy;
                const float ratio = (rx * rx + ry * ry) / (brush.radius * brush.radius);
                if (ratio >= 1.0f) continue;
                float weight = (1.0f - ratio) * (1.0f - ratio);
                if (limit) weight *= std::clamp(limit({px / scaleX, py / scaleY}), 0.0f, 1.0f);
                if (weight <= 0.0f) continue;
                float* target = offsets.data() + (static_cast<std::size_t>(j) * width + i) * 2;
                if (brush.mode == WarpBrushMode::RESTORE) {
                    const float keep = 1.0f - std::min(weight * brush.strength, 1.0f);
                    target[0] *= keep;
                    target[1] *= keep;
                    if (std::fabs(target[0]) < 1e-5f && std::fabs(target[1]) < 1e-5f) target[0] = target[1] = 0.0f;
                    continue;
                }
                // Adımın kendi kayması; önceki kaymayla bileşke alınır: yeni(p) = adım(p) + eski(p + adım(p)).
                float sx = 0.0f, sy = 0.0f;
                switch (brush.mode) {
                    case WarpBrushMode::PUSH:
                        sx = -moveX / steps * weight;
                        sy = -moveY / steps * weight;
                        break;
                    case WarpBrushMode::BLOAT:
                    case WarpBrushMode::PINCH: {
                        const float amount = std::clamp(brush.strength, 0.0f, 0.5f) * weight * (brush.mode == WarpBrushMode::BLOAT ? -1.0f : 1.0f);
                        sx = rx * amount;
                        sy = ry * amount;
                        break;
                    }
                    default: {
                        const float angle = -std::clamp(brush.strength, -0.5f, 0.5f) * weight;
                        sx = rx * (std::cos(angle) - 1.0f) - ry * std::sin(angle);
                        sy = rx * std::sin(angle) + ry * (std::cos(angle) - 1.0f);
                        break;
                    }
                }
                float ox = 0.0f, oy = 0.0f;
                sampleAt(before, (px + sx) / cell - 0.5f, (py + sy) / cellY - 0.5f, ox, oy);
                target[0] = std::clamp(sx + ox, -0.499f, 0.499f);
                target[1] = std::clamp(sy + oy, -0.499f, 0.499f);
            }
        }
    }
    touch();
}

RoiPoint WarpField::source(const RoiPoint& point) const {
    if (offsets.empty()) return point;
    float dx = 0.0f, dy = 0.0f;
    sampleAt(offsets, point.x * width - 0.5f, point.y * height - 0.5f, dx, dy);
    return {point.x + dx / scaleX, point.y + dy / scaleY};
}

bool WarpField::isIdentity() const {
    return std::all_of(offsets.begin(), offsets.end(), [](float value) { return std::fabs(value) < NOTHING; });
}

std::string WarpField::encode() const {
    std::vector<std::uint16_t> words;
    float peak = NOTHING;
    for (const float value : offsets) peak = std::max(peak, std::fabs(value));
    const auto quantize = [&](float value) { return std::clamp(static_cast<int>(std::lround(value / peak * LIMIT)), -LIMIT, LIMIT); };
    const std::size_t cells = offsets.size() / 2;
    for (std::size_t i = 0; i < cells;) {
        const int x = quantize(offsets[i * 2]), y = quantize(offsets[i * 2 + 1]);
        if (x != 0 || y != 0) {
            words.push_back(static_cast<std::uint16_t>(static_cast<std::int16_t>(x)));
            words.push_back(static_cast<std::uint16_t>(static_cast<std::int16_t>(y)));
            ++i;
            continue;
        }
        std::size_t run = 1;
        while (i + run < cells && run < 65535 && quantize(offsets[(i + run) * 2]) == 0 && quantize(offsets[(i + run) * 2 + 1]) == 0) ++run;
        words.push_back(ZERO_RUN);
        words.push_back(static_cast<std::uint16_t>(run));
        i += run;
    }
    std::ostringstream text;
    text.precision(9);
    text << width << " " << height << " " << scaleX << " " << scaleY << " " << peak << " " << toText(words);
    return text.str();
}

bool WarpField::decode(const std::string& text, WarpField& out) {
    std::istringstream stream(text);
    WarpField field;
    std::string data;
    float peak = 0.0f;
    if (!(stream >> field.width >> field.height >> field.scaleX >> field.scaleY >> peak >> data)) return false;
    if (field.width < 4 || field.height < 4 || field.width > 4096 || field.height > 4096 || !(field.scaleX > 0.0f) || !(field.scaleY > 0.0f) || !(peak > 0.0f) || peak > 0.5f) return false;
    std::vector<std::uint16_t> words;
    if (!fromText(data, words)) return false;
    const std::size_t cells = static_cast<std::size_t>(field.width) * field.height;
    field.offsets.reserve(cells * 2);
    for (std::size_t i = 0; i + 1 < words.size(); i += 2) {
        if (words[i] == ZERO_RUN) {
            if (field.offsets.size() / 2 + words[i + 1] > cells) return false;
            field.offsets.insert(field.offsets.end(), static_cast<std::size_t>(words[i + 1]) * 2, 0.0f);
        } else {
            field.offsets.push_back(static_cast<std::int16_t>(words[i]) * peak / LIMIT);
            field.offsets.push_back(static_cast<std::int16_t>(words[i + 1]) * peak / LIMIT);
        }
    }
    if (field.offsets.size() != cells * 2) return false;
    field.touch();
    out = std::move(field);
    return true;
}

} // namespace Kutil
