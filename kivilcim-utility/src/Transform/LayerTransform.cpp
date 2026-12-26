#include "Transform/LayerTransform.h"

#include "TransformMath.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace Kutil {

namespace {

constexpr float EPSILON = 1.0e-6f;
constexpr float MIN_BOX = 1.0e-4f;
constexpr float MIN_SCALE = 1.0e-4f;      // sıfır ölçek tersinir kalsın
constexpr double PI = 3.14159265358979323846;

bool near(float a, float b) { return std::fabs(a - b) <= EPSILON; }

float safeScale(float value) {
    return std::fabs(value) >= MIN_SCALE ? value : (value < 0.0f ? -MIN_SCALE : MIN_SCALE);
}

TransformMath::Step makeStep(const LayerTransform& transform, float aspect) {
    TransformMath::Step step{};
    const double angle = transform.rotation * PI / 180.0;
    const double c = std::cos(angle), s = std::sin(angle);
    const double sx = safeScale(transform.scaleX), sy = safeScale(transform.scaleY);
    // Piksel uzayı: x·aspect, y. Sonuç yeniden normalize edilir.
    const double m0 = c * sx, m1 = -s * sy / aspect;
    const double m3 = s * sx * aspect, m4 = c * sy;
    const double px = transform.pivotX, py = transform.pivotY;
    step.m[0] = static_cast<float>(m0);
    step.m[1] = static_cast<float>(m1);
    step.m[2] = static_cast<float>(px + transform.posX - m0 * px - m1 * py);
    step.m[3] = static_cast<float>(m3);
    step.m[4] = static_cast<float>(m4);
    step.m[5] = static_cast<float>(py + transform.posY - m3 * px - m4 * py);
    step.warped = transform.isWarped() ? 1.0f : 0.0f;
    step.left = transform.warp.left;
    step.top = transform.warp.top;
    step.right = std::max(transform.warp.right, transform.warp.left + MIN_BOX);
    step.bottom = std::max(transform.warp.bottom, transform.warp.top + MIN_BOX);
    for (std::size_t i = 0; i < transform.warp.points.size(); ++i) {
        step.points[i * 2] = transform.warp.points[i].x;
        step.points[i * 2 + 1] = transform.warp.points[i].y;
    }
    return step;
}

} // namespace

void WarpMesh::reset(float newLeft, float newTop, float newRight, float newBottom) {
    left = newLeft;
    top = newTop;
    right = std::max(newRight, newLeft + MIN_BOX);
    bottom = std::max(newBottom, newTop + MIN_BOX);
    for (int i = 0; i < SIDE * SIDE; ++i) points[i] = restPoint(i);
}

RoiPoint WarpMesh::restPoint(int index) const {
    return {left + (right - left) * static_cast<float>(index % SIDE) / (SIDE - 1),
            top + (bottom - top) * static_cast<float>(index / SIDE) / (SIDE - 1)};
}

bool WarpMesh::isNeutral() const {
    for (int i = 0; i < SIDE * SIDE; ++i) {
        const RoiPoint rest = restPoint(i);
        if (!near(points[i].x, rest.x) || !near(points[i].y, rest.y)) return false;
    }
    return true;
}

bool WarpMesh::operator==(const WarpMesh& other) const {
    if (active != other.active) return false;
    if (!active) return true;
    if (left != other.left || top != other.top || right != other.right || bottom != other.bottom) return false;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (points[i].x != other.points[i].x || points[i].y != other.points[i].y) return false;
    }
    return true;
}

bool LayerTransform::isIdentity() const {
    return near(posX, 0.0f) && near(posY, 0.0f) && near(scaleX, 1.0f) && near(scaleY, 1.0f) &&
           near(std::remainder(rotation, 360.0f), 0.0f) && !isWarped();
}

bool LayerTransform::operator==(const LayerTransform& other) const {
    return posX == other.posX && posY == other.posY && scaleX == other.scaleX && scaleY == other.scaleY &&
           rotation == other.rotation && pivotX == other.pivotX && pivotY == other.pivotY && warp == other.warp;
}

void LayerTransform::applyPreset(WarpMesh& warp, WarpPreset preset, float amount, float aspect) {
    warp.active = true;
    amount = std::clamp(amount, -1.0f, 1.0f);
    const float width = warp.right - warp.left;
    const float height = warp.bottom - warp.top;
    const float centerX = (warp.left + warp.right) * 0.5f;
    const float centerY = (warp.top + warp.bottom) * 0.5f;
    for (int i = 0; i < WarpMesh::SIDE * WarpMesh::SIDE; ++i) {
        const RoiPoint rest = warp.restPoint(i);
        const float u = (rest.x - warp.left) / width;       // 0-1
        const float v = (rest.y - warp.top) / height;
        const float across = u * 2.0f - 1.0f;               // -1 … 1
        const float down = v * 2.0f - 1.0f;
        const bool innerColumn = i % WarpMesh::SIDE == 1 || i % WarpMesh::SIDE == 2;
        const bool innerRow = i / WarpMesh::SIDE == 1 || i / WarpMesh::SIDE == 2;
        RoiPoint point = rest;
        switch (preset) {
            case WarpPreset::ARC: {
                // Kutu çember yayına sarılır; üst kenar açılır, alt kenar toplanır.
                const float shift = amount * 0.5f * height;
                point.y += innerColumn ? -shift : shift * 0.5f;
                point.x += across * -down * amount * 0.18f * width;
                break;
            }
            case WarpPreset::ARCH:
                point.y += (innerColumn ? -0.6f : 0.0f) * amount * height;
                break;
            case WarpPreset::WAVE:
                if (innerColumn) point.y += (i % WarpMesh::SIDE == 1 ? -0.8f : 0.8f) * amount * height;
                break;
            case WarpPreset::FLAG:
                if (innerColumn) point.y += (i % WarpMesh::SIDE == 1 ? -0.8f : 0.8f) * amount * height;
                point.x += (i % WarpMesh::SIDE == 1 ? 0.0f : across) * -0.04f * std::fabs(amount) * width;
                break;
            case WarpPreset::BULGE:
            case WarpPreset::PINCH: {
                const float strength = (preset == WarpPreset::BULGE ? 0.5f : -0.45f) * amount;
                if (innerRow) point.x += (across < 0.0f ? -1.0f : 1.0f) * strength * width * (innerColumn ? 0.35f : 0.5f);
                if (innerColumn) point.y += (down < 0.0f ? -1.0f : 1.0f) * strength * height * (innerRow ? 0.35f : 0.5f);
                break;
            }
            case WarpPreset::TWIST: {
                // İç noktalar merkez çevresinde döner, köşeler yerinde kalır.
                const float weight = innerColumn && innerRow ? 1.0f : (innerColumn || innerRow ? 0.35f : 0.0f);
                const float angle = amount * weight * 2.2f;
                const float dx = (rest.x - centerX) * aspect, dy = rest.y - centerY;
                point.x = centerX + (std::cos(angle) * dx - std::sin(angle) * dy) / aspect;
                point.y = centerY + std::sin(angle) * dx + std::cos(angle) * dy;
                break;
            }
        }
        warp.points[i] = point;
    }
}

void TransformChain::add(const LayerTransform& transform) {
    if (!transform.isIdentity()) steps.push_back(transform);
}

bool TransformChain::isAffine() const {
    return std::none_of(steps.begin(), steps.end(), [](const LayerTransform& step) { return step.isWarped(); });
}

RoiPoint TransformChain::map(const RoiPoint& layer) const {
    float x = layer.x, y = layer.y;
    for (const LayerTransform& transform : steps) TransformMath::applyStep(makeStep(transform, aspect), x, y);
    return {x, y};
}

RoiPoint TransformChain::unmap(const RoiPoint& canvas) const {
    RoiPoint point = canvas;
    for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
        const TransformMath::Step step = makeStep(*it, aspect);
        const double determinant = static_cast<double>(step.m[0]) * step.m[4] - static_cast<double>(step.m[1]) * step.m[3];
        const double dx = point.x - step.m[2], dy = point.y - step.m[5];
        const double x = (dx * step.m[4] - dy * step.m[1]) / determinant;
        const double y = (dy * step.m[0] - dx * step.m[3]) / determinant;
        point = {static_cast<float>(x), static_cast<float>(y)};
        if (step.warped < 0.5f) continue;

        // Bükmenin tersi: yalnızca yüzey (matris birim) Newton adımlarıyla çözülür; birkaç başlangıçtan en iyisi alınır.
        TransformMath::Step surface = step;
        const float identity[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        std::copy(identity, identity + 6, surface.m);
        const RoiPoint goal = point;
        RoiPoint best = goal;
        float bestError = 1.0e30f;
        const float boxWidth = step.right - step.left, boxHeight = step.bottom - step.top;
        // En yakın ızgara noktası iyi bir başlangıçtır.
        RoiPoint start = goal;
        for (int row = 0; row <= 12; ++row) {
            for (int column = 0; column <= 12; ++column) {
                const RoiPoint candidate{step.left + boxWidth * (column / 12.0f * 1.5f - 0.25f), step.top + boxHeight * (row / 12.0f * 1.5f - 0.25f)};
                float mx = candidate.x, my = candidate.y;
                TransformMath::applyStep(surface, mx, my);
                const float error = std::hypot(mx - goal.x, my - goal.y);
                if (error < bestError) { bestError = error; best = start = candidate; }
            }
        }
        float px = start.x, py = start.y;
        const float hx = boxWidth * 1.0e-3f, hy = boxHeight * 1.0e-3f;
        for (int iteration = 0; iteration < 24 && bestError > 1.0e-6f; ++iteration) {
            float fx = px, fy = py, ax = px + hx, ay = py, bx = px, by = py + hy;
            TransformMath::applyStep(surface, fx, fy);
            TransformMath::applyStep(surface, ax, ay);
            TransformMath::applyStep(surface, bx, by);
            const float j00 = (ax - fx) / hx, j10 = (ay - fy) / hx, j01 = (bx - fx) / hy, j11 = (by - fy) / hy;
            const float jacobian = j00 * j11 - j01 * j10;
            if (std::fabs(jacobian) < 1.0e-9f) break;
            const float ex = goal.x - fx, ey = goal.y - fy;
            float stepX = (ex * j11 - ey * j01) / jacobian, stepY = (ey * j00 - ex * j10) / jacobian;
            stepX = std::clamp(stepX, -boxWidth, boxWidth);
            stepY = std::clamp(stepY, -boxHeight, boxHeight);
            float weight = 1.0f, error = 0.0f;
            for (int half = 0; half < 6; ++half, weight *= 0.5f) {
                float tx = px + stepX * weight, ty = py + stepY * weight;
                TransformMath::applyStep(surface, tx, ty);
                error = std::hypot(tx - goal.x, ty - goal.y);
                if (error < bestError) break;
            }
            px += stepX * weight;
            py += stepY * weight;
            if (error >= bestError) break;
            bestError = error;
            best = {px, py};
        }
        point = best;
    }
    return point;
}

float TransformChain::magnification() const {
    float result = 1.0f;
    for (const LayerTransform& step : steps) {
        result *= std::max(std::fabs(step.scaleX), std::fabs(step.scaleY));
        if (!step.isWarped()) continue;
        // Bükmenin yerel büyütmesi denetim noktalarının aralığından.
        const WarpMesh& warp = step.warp;
        const float cellX = (warp.right - warp.left) / (WarpMesh::SIDE - 1) * aspect;
        const float cellY = (warp.bottom - warp.top) / (WarpMesh::SIDE - 1);
        float stretch = 1.0f;
        for (int i = 0; i < WarpMesh::SIDE * WarpMesh::SIDE; ++i) {
            const RoiPoint& p = warp.points[i];
            if (i % WarpMesh::SIDE < WarpMesh::SIDE - 1) {
                const RoiPoint& q = warp.points[i + 1];
                stretch = std::max(stretch, std::hypot((q.x - p.x) * aspect, q.y - p.y) / cellX);
            }
            if (i / WarpMesh::SIDE < WarpMesh::SIDE - 1) {
                const RoiPoint& q = warp.points[i + WarpMesh::SIDE];
                stretch = std::max(stretch, std::hypot((q.x - p.x) * aspect, q.y - p.y) / cellY);
            }
        }
        result *= stretch;
    }
    return result;
}

std::vector<float> TransformChain::packed() const {
    std::vector<float> values(steps.size() * TransformMath::STEP_FLOATS);
    for (std::size_t i = 0; i < steps.size(); ++i) {
        const TransformMath::Step step = makeStep(steps[i], aspect);
        std::memcpy(&values[i * TransformMath::STEP_FLOATS], &step, sizeof(step));
    }
    return values;
}

std::uint64_t TransformChain::signature() const {
    if (steps.empty()) return 0;
    std::uint64_t hash = 1469598103934665603ull;
    for (const float value : packed()) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ull;
    }
    return hash | 1;
}

} // namespace Kutil
