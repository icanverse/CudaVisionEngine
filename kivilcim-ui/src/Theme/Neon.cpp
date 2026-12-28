#include "Theme/Neon.h"

#include <algorithm>
#include <cmath>

namespace Kui::Neon {

namespace {

constexpr float PI = 3.14159265f;

// Çizginin kesiti: ortadan uzaklık (px), saydamlık ve renk.
struct Band {
    float distance;
    float alpha;
    ImVec4 color;
};
constexpr Band BANDS[] = {
    {0.0f, 1.00f, {1.00f, 0.94f, 0.84f, 1.0f}},
    {0.8f, 0.92f, {1.00f, 0.72f, 0.38f, 1.0f}},
    {1.7f, 0.46f, {1.00f, 0.54f, 0.13f, 1.0f}},
    {3.2f, 0.21f, {1.00f, 0.45f, 0.06f, 1.0f}},
    {5.4f, 0.09f, {1.00f, 0.41f, 0.03f, 1.0f}},
    {10.0f, 0.00f, {1.00f, 0.38f, 0.00f, 1.0f}},
};
constexpr int BAND_COUNT = static_cast<int>(std::size(BANDS));
constexpr int COLUMNS = BAND_COUNT * 2 - 1;

ImVec4 mix(const ImVec4& a, const ImVec4& b, float t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, 1.0f};
}

ImU32 color(ImVec4 value, float alpha) {
    value.w = std::clamp(alpha, 0.0f, 1.0f);
    return ImGui::GetColorU32(value);
}

} // namespace

void stroke(ImDrawList* drawList, const std::vector<ImVec2>& points, const Style& style) {
    const int count = static_cast<int>(points.size());
    if (count < 2 || style.power <= 0.0f) return;
    const int segments = style.closed ? count : count - 1;
    const ImVec2 uv = ImGui::GetFontTexUvWhitePixel();

    drawList->PrimReserve(segments * (COLUMNS - 1) * 6, count * COLUMNS);
    const unsigned int first = drawList->_VtxCurrentIdx;
    for (int i = 0; i < count; ++i) {
        const ImVec2& previous = points[i > 0 ? i - 1 : style.closed ? count - 1 : 0];
        const ImVec2& next = points[i + 1 < count ? i + 1 : style.closed ? 0 : count - 1];
        ImVec2 normal(previous.y - next.y, next.x - previous.x);
        const float length = std::max(std::sqrt(normal.x * normal.x + normal.y * normal.y), 1e-4f);
        normal = ImVec2(normal.x / length, normal.y / length);

        const float u = static_cast<float>(i) / static_cast<float>(count);
        const float fade = style.tapered ? std::clamp(std::min(u * 5.0f, (1.0f - u) * 7.0f), 0.0f, 1.0f) : 1.0f;
        float spark = 0.0f;
        if (style.light >= 0.0f) {
            float distance = std::fabs(u - style.light);
            if (style.closed) distance = std::min(distance, 1.0f - distance);
            spark = std::exp(-distance * distance * 260.0f);
        }
        const float width = style.scale * (1.0f + spark * 0.6f);
        for (int column = 0; column < COLUMNS; ++column) {
            const int side = column - (BAND_COUNT - 1);
            const Band& band = BANDS[std::abs(side)];
            const float offset = band.distance * width * (side < 0 ? -1.0f : 1.0f);
            ImVec4 tint = band.color;
            if (style.onLight && band.distance < 1.0f) tint = ImVec4(1.0f, 0.50f, 0.10f, 1.0f);
            tint = mix(tint, style.onLight ? ImVec4(1.0f, 0.68f, 0.26f, 1.0f) : ImVec4(1.0f, 0.90f, 0.70f, 1.0f), spark * 0.7f);
            drawList->PrimWriteVtx(ImVec2(points[i].x + normal.x * offset, points[i].y + normal.y * offset), uv,
                                   color(tint, band.alpha * fade * (style.power + spark * 1.2f)));
        }
    }
    for (int i = 0; i < segments; ++i) {
        const unsigned int a = first + static_cast<unsigned int>(i * COLUMNS);
        const unsigned int b = first + static_cast<unsigned int>((i + 1) % count * COLUMNS);
        for (unsigned int column = 0; column + 1 < COLUMNS; ++column) {
            for (const unsigned int index : {a + column, b + column, b + column + 1, a + column, b + column + 1, a + column + 1}) {
                drawList->PrimWriteIdx(static_cast<ImDrawIdx>(index));
            }
        }
    }
}

void glow(ImDrawList* drawList, const ImVec2& center, float radius, float alpha) {
    constexpr int SIDES = 40;
    constexpr struct { float distance, alpha; } RINGS[] = {{0.25f, 0.80f}, {0.5f, 0.38f}, {0.75f, 0.12f}, {1.0f, 0.0f}};
    constexpr int RING_COUNT = static_cast<int>(std::size(RINGS));
    if (alpha <= 0.0f || radius <= 0.0f) return;
    const ImVec2 uv = ImGui::GetFontTexUvWhitePixel();
    const ImVec4 tint(1.0f, 0.44f, 0.04f, 1.0f);
    drawList->PrimReserve(SIDES * 3 + SIDES * (RING_COUNT - 1) * 6, 1 + SIDES * RING_COUNT);
    const unsigned int first = drawList->_VtxCurrentIdx;
    drawList->PrimWriteVtx(center, uv, color(tint, alpha));
    for (const auto& ring : RINGS) {
        for (int i = 0; i < SIDES; ++i) {
            const float angle = 2.0f * PI * static_cast<float>(i) / SIDES;
            drawList->PrimWriteVtx(ImVec2(center.x + std::cos(angle) * radius * ring.distance, center.y + std::sin(angle) * radius * ring.distance),
                                   uv, color(tint, alpha * ring.alpha));
        }
    }
    const auto vertex = [&](int ring, int side) { return first + 1 + static_cast<unsigned int>(ring * SIDES + side % SIDES); };
    const auto triangle = [&](unsigned int a, unsigned int b, unsigned int c) {
        for (const unsigned int index : {a, b, c}) drawList->PrimWriteIdx(static_cast<ImDrawIdx>(index));
    };
    for (int i = 0; i < SIDES; ++i) {
        triangle(first, vertex(0, i), vertex(0, i + 1));
        for (int ring = 0; ring + 1 < RING_COUNT; ++ring) {
            triangle(vertex(ring, i), vertex(ring + 1, i), vertex(ring + 1, i + 1));
            triangle(vertex(ring, i), vertex(ring + 1, i + 1), vertex(ring, i + 1));
        }
    }
}

void sparkle(ImDrawList* drawList, const ImVec2& center, float radius, float alpha) {
    const ImU32 tint = color(ImVec4(1.0f, 0.96f, 0.86f, 1.0f), alpha);
    drawList->AddLine(ImVec2(center.x - radius, center.y), ImVec2(center.x + radius, center.y), tint, 1.3f);
    drawList->AddLine(ImVec2(center.x, center.y - radius), ImVec2(center.x, center.y + radius), tint, 1.3f);
}

std::vector<ImVec2> roundedRect(const ImVec2& min, const ImVec2& max, float rounding) {
    const float radius = std::min({rounding, (max.x - min.x) * 0.5f, (max.y - min.y) * 0.5f});
    const ImVec2 centers[] = {{max.x - radius, min.y + radius}, {max.x - radius, max.y - radius}, {min.x + radius, max.y - radius}, {min.x + radius, min.y + radius}};
    std::vector<ImVec2> points;
    constexpr int CORNER = 10;
    constexpr float STEP = 12.0f;
    for (int corner = 0; corner < 4; ++corner) {
        const float start = -PI * 0.5f + PI * 0.5f * static_cast<float>(corner);
        for (int i = 0; i <= CORNER; ++i) {
            const float angle = start + PI * 0.5f * static_cast<float>(i) / CORNER;
            points.push_back(ImVec2(centers[corner].x + radius * std::cos(angle), centers[corner].y + radius * std::sin(angle)));
        }
        // Işığın düz kenarda da aynı hızla koşması için kenar da parçalanır.
        const float next = start + PI * 0.5f;
        const ImVec2 from = points.back();
        const ImVec2& center = centers[(corner + 1) % 4];
        const ImVec2 to(center.x + radius * std::cos(next), center.y + radius * std::sin(next));
        const int parts = std::max(1, static_cast<int>(std::hypot(to.x - from.x, to.y - from.y) / STEP));
        for (int i = 1; i < parts; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(parts);
            points.push_back(ImVec2(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t));
        }
    }
    return points;
}

} // namespace Kui::Neon
