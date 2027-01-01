#include "Shape/GradientRasterizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <thread>

namespace Kutil {

namespace {

constexpr int TABLE = 4096;
constexpr float TWO_PI = 6.28318531f;

// Pikselin geçişteki yeri (0-1).
struct Ramp {
    GradientKind kind;
    float startX, startY, dx, dy, lengthSquared;

    Ramp(GradientKind kind, const RoiPoint& start, const RoiPoint& end, int width, int height)
        : kind(kind), startX(start.x * width), startY(start.y * height), dx((end.x - start.x) * width), dy((end.y - start.y) * height),
          lengthSquared(std::max(dx * dx + dy * dy, 1e-6f)) {}

    [[nodiscard]] float at(float x, float y) const {
        const float px = x - startX, py = y - startY;
        switch (kind) {
            case GradientKind::RADIAL:
                return std::min(std::sqrt((px * px + py * py) / lengthSquared), 1.0f);
            case GradientKind::REFLECTED:
                return std::min(std::fabs(px * dx + py * dy) / lengthSquared, 1.0f);
            case GradientKind::ANGULAR: {
                const float turn = std::atan2(dx * py - dy * px, dx * px + dy * py) / TWO_PI;
                return turn < 0.0f ? turn + 1.0f : turn;
            }
            default:
                return std::clamp((px * dx + py * dy) / lengthSquared, 0.0f, 1.0f);
        }
    }
};

// [0, 1) düzenli gürültü; aşağı yuvarlamadan önce eklenir.
float dither(int x, int y) {
    const float inner = 0.06711056f * x + 0.00583715f * y;
    const float outer = 52.9829189f * (inner - std::floor(inner));
    return outer - std::floor(outer);
}

unsigned char quantize(float value, float noise) {
    return static_cast<unsigned char>(std::clamp(static_cast<int>(value + 0.001f + noise * 0.998f), 0, 255));
}

template <typename RowWork>
void forEachRow(int height, const RowWork& work) {
    const int workers = std::clamp(std::min(static_cast<int>(std::thread::hardware_concurrency()), height / 64), 1, 8);
    std::vector<std::thread> threads;
    const auto run = [&](int worker) {
        for (int row = worker; row < height; row += workers) work(row);
    };
    for (int i = 1; i < workers; ++i) threads.emplace_back(run, i);
    run(0);
    for (std::thread& thread : threads) thread.join();
}

} // namespace

void GradientStyle::sample(float t, float (&color)[4]) const {
    const GradientStop* before = nullptr;
    const GradientStop* after = nullptr;
    for (const GradientStop& stop : stops) {
        if (stop.position <= t && (before == nullptr || stop.position >= before->position)) before = &stop;
        if (stop.position > t && (after == nullptr || stop.position < after->position)) after = &stop;
    }
    if (before == nullptr) before = after;
    if (after == nullptr) after = before;
    const float span = before != nullptr ? after->position - before->position : 0.0f;
    const float mix = span > 0.0f ? (t - before->position) / span : 0.0f;
    for (int c = 0; c < 4; ++c) {
        color[c] = before != nullptr ? std::clamp(before->color[c] + (after->color[c] - before->color[c]) * mix, 0.0f, 1.0f) : 0.0f;
    }
}

void GradientStyle::reverse() {
    std::reverse(stops.begin(), stops.end());
    for (GradientStop& stop : stops) stop.position = 1.0f - stop.position;
}

void GradientRasterizer::render(const GradientStyle& style, const RoiPoint& start, const RoiPoint& end, int width, int height,
                                std::vector<unsigned char>& rgba) {
    rgba.resize(static_cast<std::size_t>(std::max(width, 0)) * std::max(height, 0) * 4);
    if (rgba.empty()) return;
    std::vector<std::array<float, 4>> table(TABLE + 1);
    for (int i = 0; i <= TABLE; ++i) {
        float color[4];
        style.sample(static_cast<float>(i) / TABLE, color);
        for (int c = 0; c < 4; ++c) table[i][c] = color[c] * 255.0f;
    }
    const Ramp ramp(style.kind, start, end, width, height);
    forEachRow(height, [&](int row) {
        unsigned char* pixel = rgba.data() + static_cast<std::size_t>(height - 1 - row) * width * 4;
        for (int x = 0; x < width; ++x, pixel += 4) {
            const std::array<float, 4>& color = table[static_cast<int>(ramp.at(x + 0.5f, row + 0.5f) * TABLE + 0.5f)];
            const float noise = dither(x, row);
            for (int c = 0; c < 4; ++c) pixel[c] = quantize(color[c], noise);
        }
    });
}

void GradientRasterizer::mask(GradientKind kind, const RoiPoint& start, const RoiPoint& end, bool reversed, int width, int height,
                              std::vector<unsigned char>& values) {
    values.resize(static_cast<std::size_t>(std::max(width, 0)) * std::max(height, 0));
    if (values.empty()) return;
    const Ramp ramp(kind, start, end, width, height);
    forEachRow(height, [&](int row) {
        unsigned char* value = values.data() + static_cast<std::size_t>(height - 1 - row) * width;
        for (int x = 0; x < width; ++x) {
            const float t = ramp.at(x + 0.5f, row + 0.5f);
            value[x] = quantize((reversed ? t : 1.0f - t) * 255.0f, dither(x, row));
        }
    });
}

} // namespace Kutil
