#include "Inference/SubjectMatte.h"

#include <algorithm>
#include <cmath>

namespace Kinfer {

bool SubjectMatte::run(ModelSession& session, const unsigned char* rgba, int width, int height, bool bottomUp,
                       std::vector<float>& matte, std::string& error) {
    constexpr float MEAN[3] = {0.485f, 0.456f, 0.406f};
    constexpr float DEVIATION[3] = {0.229f, 0.224f, 0.225f};
    constexpr std::size_t PLANE = static_cast<std::size_t>(SIDE) * SIDE;
    std::vector<float> input(PLANE * 3);
    for (int y = 0; y < SIDE; ++y) {
        const int row = bottomUp ? SIDE - 1 - y : y;
        const int y0 = static_cast<int>(static_cast<long long>(row) * height / SIDE);
        const int y1 = std::max(y0 + 1, static_cast<int>(static_cast<long long>(row + 1) * height / SIDE));
        for (int x = 0; x < SIDE; ++x) {
            const int x0 = static_cast<int>(static_cast<long long>(x) * width / SIDE);
            const int x1 = std::max(x0 + 1, static_cast<int>(static_cast<long long>(x + 1) * width / SIDE));
            float sum[3] = {};
            for (int sy = y0; sy < y1; ++sy) {
                const unsigned char* p = rgba + (static_cast<std::size_t>(sy) * width + x0) * 4;
                for (int sx = x0; sx < x1; ++sx, p += 4) {
                    const float alpha = p[3] / 255.0f;          // saydam yer gri sayılır
                    for (int c = 0; c < 3; ++c) sum[c] += p[c] * alpha + 127.0f * (1.0f - alpha);
                }
            }
            const float scale = 1.0f / (255.0f * (x1 - x0) * (y1 - y0));
            for (int c = 0; c < 3; ++c) input[PLANE * c + static_cast<std::size_t>(y) * SIDE + x] = (sum[c] * scale - MEAN[c]) / DEVIATION[c];
        }
    }
    std::vector<float> output;
    if (!session.run(input, {1, 3, SIDE, SIDE}, output, error)) return false;
    if (output.size() != PLANE) return false;
    matte.resize(PLANE);
    for (int y = 0; y < SIDE; ++y) {
        const int row = bottomUp ? SIDE - 1 - y : y;
        for (int x = 0; x < SIDE; ++x) {
            const float value = output[static_cast<std::size_t>(y) * SIDE + x];
            matte[static_cast<std::size_t>(row) * SIDE + x] = std::isfinite(value) ? 1.0f / (1.0f + std::exp(-std::clamp(value, -60.0f, 60.0f))) : 0.0f;
        }
    }
    return true;
}

bool SubjectMatte::found(const std::vector<float>& matte) {
    const auto solid = std::count_if(matte.begin(), matte.end(), [](float value) { return value > 0.5f; });
    return static_cast<std::size_t>(solid) * 2000 > matte.size();      // görüntünün on binde beşinden çoğu
}

} // namespace Kinfer
