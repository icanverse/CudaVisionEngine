#include "Inference/SceneDepth.h"

#include "Platform/Locale.h"

#include <algorithm>
#include <cmath>

using Kcore::tr;

namespace Kinfer {

namespace {

constexpr int PATCH = 14;               // model görüntüyü bu boyda karelere böler
constexpr float MAX_ASPECT = 2.0f;      // daha uzun görüntüde kısa kenar küçülür: bellek sınırlı kalır
constexpr float TAIL = 0.005f;          // iki uçta aralığa katılmayan piksel oranı

// Kanallı görüntüyü (satır satır, kanallar yan yana) doğrusal aradeğerle yeniden boyutlar. flip: satır sırası ters döner.
void resize(const float* source, int width, int height, int channels, float* target, int newWidth, int newHeight, bool flip) {
    for (int y = 0; y < newHeight; ++y) {
        const float sy = std::clamp((static_cast<float>(y) + 0.5f) * height / newHeight - 0.5f, 0.0f, static_cast<float>(height - 1));
        const int y0 = static_cast<int>(sy), y1 = std::min(y0 + 1, height - 1);
        const float fy = sy - y0;
        float* row = target + static_cast<std::size_t>(flip ? newHeight - 1 - y : y) * newWidth * channels;
        for (int x = 0; x < newWidth; ++x) {
            const float sx = std::clamp((static_cast<float>(x) + 0.5f) * width / newWidth - 0.5f, 0.0f, static_cast<float>(width - 1));
            const int x0 = static_cast<int>(sx), x1 = std::min(x0 + 1, width - 1);
            const float fx = sx - x0;
            for (int c = 0; c < channels; ++c) {
                const auto at = [&](int px, int py) { return source[(static_cast<std::size_t>(py) * width + px) * channels + c]; };
                const float top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
                const float bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
                row[static_cast<std::size_t>(x) * channels + c] = top + (bottom - top) * fy;
            }
        }
    }
}

int roundToPatch(float length) { return std::max(1, static_cast<int>(std::lround(length / PATCH))) * PATCH; }

} // namespace

bool SceneDepth::run(ModelSession& session, const std::vector<float>& rgb, int width, int height, int shortSide,
                     std::vector<float>& depth, std::string& error) {
    constexpr float MEAN[3] = {0.485f, 0.456f, 0.406f};
    constexpr float DEVIATION[3] = {0.229f, 0.224f, 0.225f};
    if (width <= 0 || height <= 0 || rgb.size() != static_cast<std::size_t>(width) * height * 3) return false;

    const float scale = std::min(static_cast<float>(shortSide) / std::min(width, height), shortSide * MAX_ASPECT / std::max(width, height));
    const int modelWidth = roundToPatch(width * scale), modelHeight = roundToPatch(height * scale);
    const std::size_t plane = static_cast<std::size_t>(modelWidth) * modelHeight;
    std::vector<float> resized(plane * 3), input(plane * 3);
    resize(rgb.data(), width, height, 3, resized.data(), modelWidth, modelHeight, true);      // model üst satırdan başlar
    for (std::size_t i = 0; i < plane; ++i) {
        for (int c = 0; c < 3; ++c) input[plane * c + i] = (std::clamp(resized[i * 3 + c], 0.0f, 1.0f) - MEAN[c]) / DEVIATION[c];
    }
    std::vector<float> output;
    if (!session.run(input, {1, 3, modelHeight, modelWidth}, output, error)) return false;
    if (output.size() != plane || !std::all_of(output.begin(), output.end(), [](float value) { return std::isfinite(value); })) {
        error = tr("Model geçersiz sonuç verdi.");
        return false;
    }

    std::vector<float> sorted = output;
    const std::size_t tail = static_cast<std::size_t>(plane * TAIL);
    std::nth_element(sorted.begin(), sorted.begin() + tail, sorted.end());
    const float farthest = sorted[tail];
    std::nth_element(sorted.begin(), sorted.end() - 1 - tail, sorted.end());
    const float nearest = *(sorted.end() - 1 - tail);
    const float range = nearest - farthest;
    for (float& value : output) value = range > 1e-4f ? std::clamp((value - farthest) / range, 0.0f, 1.0f) : 0.0f;   // düz görüntü: her yer uzak
    depth.resize(static_cast<std::size_t>(width) * height);
    resize(output.data(), modelWidth, modelHeight, 1, depth.data(), width, height, true);
    return true;
}

float SceneDepth::centerFocus(const std::vector<float>& depth, int width, int height) {
    constexpr int BINS = 100;
    constexpr float SPREAD = 0.18f;         // ağırlığın görüntü boyuna oranla yayılımı
    constexpr float BACKGROUND = 0.15f;     // bundan uzaktakiler arka plandır
    double near[BINS] = {}, nearTotal = 0.0, total = 0.0, sum = 0.0;
    for (int y = 0; y < height; ++y) {
        const float dy = ((static_cast<float>(y) + 0.5f) / height - 0.5f) / SPREAD;
        for (int x = 0; x < width; ++x) {
            const float dx = ((static_cast<float>(x) + 0.5f) / width - 0.5f) / SPREAD;
            const double weight = std::exp(-0.5f * (dx * dx + dy * dy));
            const float value = depth[static_cast<std::size_t>(y) * width + x];
            total += weight;
            sum += weight * value;
            if (value <= BACKGROUND) continue;
            near[std::min(BINS - 1, static_cast<int>(value * BINS))] += weight;
            nearTotal += weight;
        }
    }
    if (total <= 0.0) return 0.5f;
    if (nearTotal < total * 0.1) return static_cast<float>(sum / total);        // ortada yakın bir şey yok
    double passed = 0.0;
    for (int i = 0; i < BINS; ++i) {
        passed += near[i];
        if (passed >= nearTotal * 0.5) return (i + 0.5f) / BINS;
    }
    return 0.5f;
}

} // namespace Kinfer
