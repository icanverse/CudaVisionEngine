#include "Render/ToneCurve.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>

namespace Krender {

namespace {

constexpr float EPSILON = 1e-4f;

bool isSeparator(char c) {
    return c == ';' || c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

} // namespace

ToneCurve::ToneCurve(CurveKind kind) : curveKind(kind) {
    reset();
}

void ToneCurve::reset() {
    if (curveKind == CurveKind::TONE) list = {{0.0f, 0.0f}, {1.0f, 1.0f}};
    else if (curveKind == CurveKind::FLAT) list = {{0.0f, 0.5f}, {1.0f, 0.5f}};
    // Renk çemberinde altı ana renkte birer nokta: birini oynatmak ötekileri yerinde bırakır.
    else list = {{0.0f, 0.5f}, {1.0f / 6.0f, 0.5f}, {2.0f / 6.0f, 0.5f}, {0.5f, 0.5f}, {4.0f / 6.0f, 0.5f}, {5.0f / 6.0f, 0.5f}};
    updateSlopes();
}

bool ToneCurve::parse(std::string_view text, CurveKind kind, ToneCurve& out, std::string& error) {
    out = ToneCurve(kind);
    std::vector<CurvePoint> points;
    const char* cursor = text.data();
    const char* end = cursor + text.size();
    const auto number = [&](float& value) {
        const auto result = std::from_chars(cursor, end, value);
        if (result.ec != std::errc() || !std::isfinite(value)) return false;
        cursor = result.ptr;
        return true;
    };
    while (true) {
        while (cursor != end && isSeparator(*cursor)) ++cursor;
        if (cursor == end) break;
        CurvePoint point;
        bool ok = number(point.x);
        if (ok && (cursor == end || *cursor != ',')) ok = false;
        if (ok) {
            ++cursor;
            ok = number(point.y) && (cursor == end || isSeparator(*cursor));
        }
        if (!ok) {
            error = "eğri noktaları \"0,0;0.5,0.6;1,1\" biçiminde olmalı";
            return false;
        }
        if (point.x < 0.0f || point.x > 1.0f || point.y < 0.0f || point.y > 1.0f) {
            error = "eğri noktaları 0 ile 1 arasında olmalı";
            return false;
        }
        points.push_back(point);
    }
    if (points.empty()) return true;
    if (points.size() > static_cast<std::size_t>(MAX_POINTS)) {
        error = "eğride en çok " + std::to_string(MAX_POINTS) + " nokta olabilir";
        return false;
    }
    if (kind == CurveKind::TONE && points.size() < 2) {
        error = "eğri en az 2 nokta ister";
        return false;
    }
    std::sort(points.begin(), points.end(), [](const CurvePoint& a, const CurvePoint& b) { return a.x < b.x; });
    for (std::size_t i = 1; i < points.size(); ++i) {
        if (points[i].x - points[i - 1].x < EPSILON) {
            error = "eğride aynı yatay konumda iki nokta var";
            return false;
        }
    }
    out.list = std::move(points);
    out.updateSlopes();
    return true;
}

std::string ToneCurve::text() const {
    if (list == ToneCurve(curveKind).list) return {};
    std::string result;
    char buffer[48];
    for (const CurvePoint& point : list) {
        std::snprintf(buffer, sizeof(buffer), "%s%.4g,%.4g", result.empty() ? "" : ";", point.x, point.y);
        result += buffer;
    }
    return result;
}

bool ToneCurve::isNeutral() const {
    if (curveKind != CurveKind::TONE) {
        return std::all_of(list.begin(), list.end(), [](const CurvePoint& p) { return std::fabs(p.y - 0.5f) < EPSILON; });
    }
    // Uçlar köşede değilse eğri uçlarda düzleşir (etkisiz değildir).
    return list.front().x < EPSILON && list.back().x > 1.0f - EPSILON &&
           std::all_of(list.begin(), list.end(), [](const CurvePoint& p) { return std::fabs(p.y - p.x) < EPSILON; });
}

void ToneCurve::updateSlopes() {
    const std::size_t count = list.size();
    slopes.assign(count, 0.0f);
    if (count < 2) return;
    const bool ring = curveKind == CurveKind::HUE;

    // Aralık i: nokta i → i + 1 (çemberde son aralık başa döner).
    const std::size_t spans = ring ? count : count - 1;
    std::vector<float> width(spans);
    std::vector<float> secant(spans);
    for (std::size_t i = 0; i < spans; ++i) {
        const std::size_t next = (i + 1) % count;
        width[i] = list[next].x - list[i].x + (next == 0 ? 1.0f : 0.0f);
        secant[i] = width[i] > 0.0f ? (list[next].y - list[i].y) / width[i] : 0.0f;
    }
    // Komşu aralıkların ağırlıklı harmonik ortalaması: monoton, tepe / çukur noktalarında 0.
    const auto inner = [&](std::size_t before, std::size_t after) {
        const float a = secant[before];
        const float b = secant[after];
        if (a * b <= 0.0f) return 0.0f;
        const float w1 = 2.0f * width[after] + width[before];
        const float w2 = width[after] + 2.0f * width[before];
        return (w1 + w2) / (w1 / a + w2 / b);
    };
    for (std::size_t i = 0; i < count; ++i) {
        if (ring) slopes[i] = inner((i + count - 1) % count, i);
        else if (i > 0 && i + 1 < count) slopes[i] = inner(i - 1, i);
    }
    if (ring) return;
    if (count == 2) {
        slopes[0] = slopes[1] = secant[0];
        return;
    }
    // Uçlar: üç noktalı tek yanlı türev, monotonluğu bozmayacak kadar.
    const auto edge = [](float h0, float h1, float d0, float d1) {
        float slope = ((2.0f * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if (slope * d0 <= 0.0f) return 0.0f;
        if (d0 * d1 <= 0.0f && std::fabs(slope) > std::fabs(3.0f * d0)) slope = 3.0f * d0;
        return slope;
    };
    slopes[0] = edge(width[0], width[1], secant[0], secant[1]);
    slopes[count - 1] = edge(width[spans - 1], width[spans - 2], secant[spans - 1], secant[spans - 2]);
}

float ToneCurve::evaluate(float x) const {
    const std::size_t count = list.size();
    if (count == 1) return list.front().y;
    std::size_t index = 0;
    std::size_t next = 0;
    float offset = 0.0f;
    float width = 1.0f;
    if (curveKind == CurveKind::HUE) {
        x -= std::floor(x);
        index = count - 1;                       // ilk noktadan öncesi: son aralığın devamı
        for (std::size_t i = 0; i < count; ++i) {
            if (list[i].x <= x) index = i;
        }
        if (x < list.front().x) index = count - 1;
        next = (index + 1) % count;
        offset = x - list[index].x + (x < list[index].x ? 1.0f : 0.0f);
        width = list[next].x - list[index].x + (next == 0 ? 1.0f : 0.0f);
    } else {
        if (x <= list.front().x) return list.front().y;
        if (x >= list.back().x) return list.back().y;
        while (index + 2 < count && list[index + 1].x <= x) ++index;
        next = index + 1;
        offset = x - list[index].x;
        width = list[next].x - list[index].x;
    }
    const float t = std::clamp(offset / width, 0.0f, 1.0f);
    const float t2 = t * t;
    const float t3 = t2 * t;
    const float value = (2.0f * t3 - 3.0f * t2 + 1.0f) * list[index].y + (t3 - 2.0f * t2 + t) * width * slopes[index] +
                        (-2.0f * t3 + 3.0f * t2) * list[next].y + (t3 - t2) * width * slopes[next];
    return std::clamp(value, 0.0f, 1.0f);
}

std::vector<float> ToneCurve::table(int samples) const {
    std::vector<float> result(static_cast<std::size_t>(std::max(samples, 2)));
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = evaluate(static_cast<float>(i) / static_cast<float>(result.size() - 1));
    }
    // Renk çemberinde x = 1, x = 0 ile aynıdır.
    if (curveKind == CurveKind::HUE) result.back() = result.front();
    return result;
}

int ToneCurve::add(float x, float y) {
    if (list.size() >= static_cast<std::size_t>(MAX_POINTS)) return -1;
    x = std::clamp(x, 0.0f, 1.0f);
    const auto position = std::lower_bound(list.begin(), list.end(), x, [](const CurvePoint& p, float value) { return p.x < value; });
    const int index = static_cast<int>(position - list.begin());
    if (index < static_cast<int>(list.size()) && list[index].x - x < MIN_GAP) return -1;
    if (index > 0 && x - list[index - 1].x < MIN_GAP) return -1;
    list.insert(position, {x, std::clamp(y, 0.0f, 1.0f)});
    updateSlopes();
    return index;
}

void ToneCurve::move(int index, float x, float y) {
    if (index < 0 || index >= static_cast<int>(list.size())) return;
    const float low = index > 0 ? list[index - 1].x + MIN_GAP : 0.0f;
    const float high = index + 1 < static_cast<int>(list.size()) ? list[index + 1].x - MIN_GAP : 1.0f;
    list[index] = {low <= high ? std::clamp(x, low, high) : list[index].x, std::clamp(y, 0.0f, 1.0f)};
    updateSlopes();
}

void ToneCurve::remove(int index) {
    const std::size_t minimum = curveKind == CurveKind::TONE ? 2 : 1;
    if (index < 0 || index >= static_cast<int>(list.size()) || list.size() <= minimum) return;
    list.erase(list.begin() + index);
    updateSlopes();
}

} // namespace Krender
