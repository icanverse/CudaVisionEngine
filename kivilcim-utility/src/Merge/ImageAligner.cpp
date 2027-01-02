#include "Merge/ImageAligner.h"

#include <algorithm>
#include <cmath>

namespace Kutil {

namespace {

constexpr int COARSEST_SIDE = 48;
constexpr int SEARCH = 8;               // kaba arama: en küçük katta ± piksel
constexpr int ITERATIONS = 12;
constexpr int PARAMETERS = 6;           // a, b, x, y, parlaklık çarpanı ve ekleme

struct Level {
    int width = 0;
    int height = 0;
    std::vector<float> pixels;
    [[nodiscard]] float at(int x, int y) const {
        return pixels[static_cast<std::size_t>(std::clamp(y, 0, height - 1)) * width + std::clamp(x, 0, width - 1)];
    }
};

Level half(const Level& source) {
    Level result;
    result.width = std::max(1, source.width / 2);
    result.height = std::max(1, source.height / 2);
    result.pixels.resize(static_cast<std::size_t>(result.width) * result.height);
    constexpr float W[4] = {0.125f, 0.375f, 0.375f, 0.125f};
    for (int y = 0; y < result.height; ++y) {
        for (int x = 0; x < result.width; ++x) {
            float sum = 0.0f;
            for (int j = 0; j < 4; ++j) {
                for (int i = 0; i < 4; ++i) sum += W[i] * W[j] * source.at(x * 2 + i - 1, y * 2 + j - 1);
            }
            result.pixels[static_cast<std::size_t>(y) * result.width + x] = sum;
        }
    }
    return result;
}

// Simetrik denklem takımı (Gauss, kısmi pivot). Çözülemezse false.
bool solve(double m[PARAMETERS][PARAMETERS + 1]) {
    for (int c = 0; c < PARAMETERS; ++c) {
        int pivot = c;
        for (int r = c + 1; r < PARAMETERS; ++r) {
            if (std::fabs(m[r][c]) > std::fabs(m[pivot][c])) pivot = r;
        }
        if (std::fabs(m[pivot][c]) < 1e-12) return false;
        if (pivot != c) std::swap_ranges(m[c], m[c] + PARAMETERS + 1, m[pivot]);
        for (int r = 0; r < PARAMETERS; ++r) {
            if (r == c) continue;
            const double factor = m[r][c] / m[c][c];
            for (int k = c; k <= PARAMETERS; ++k) m[r][k] -= factor * m[c][k];
        }
    }
    for (int r = 0; r < PARAMETERS; ++r) m[r][PARAMETERS] /= m[r][r];
    return true;
}

float correlation(const Level& a, const Level& b, const Similarity& t, float overlap) {
    const float side = static_cast<float>(std::max(a.width, a.height));
    const float cx = a.width * 0.5f - 0.5f, cy = a.height * 0.5f - 0.5f;
    double n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (int y = 1; y < a.height - 1; ++y) {
        for (int x = 1; x < a.width - 1; ++x) {
            const float px = (x - cx) / side, py = (y - cy) / side;
            const int sx = static_cast<int>(std::lround((t.a * px - t.b * py + t.x) * side + cx));
            const int sy = static_cast<int>(std::lround((t.b * px + t.a * py + t.y) * side + cy));
            if (sx < 0 || sy < 0 || sx >= b.width || sy >= b.height) continue;
            const double u = a.at(x, y), v = b.at(sx, sy);
            n += 1; sa += u; sb += v; saa += u * u; sbb += v * v; sab += u * v;
        }
    }
    if (n < overlap * a.width * a.height) return 0.0f;
    const double va = saa - sa * sa / n, vb = sbb - sb * sb / n;
    return va > 1e-9 && vb > 1e-9 ? static_cast<float>((sab - sa * sb / n) / std::sqrt(va * vb)) : 0.0f;
}

} // namespace

Similarity Similarity::then(const Similarity& next) const {
    return {next.a * a - next.b * b, next.b * a + next.a * b, next.a * x - next.b * y + next.x, next.b * x + next.a * y + next.y};
}

// Küçük gri kopya (alan ortalaması).
std::vector<float> ImageAligner::grayCopy(const std::vector<float>& rgb, int width, int height, int targetWidth, int targetHeight) {
    std::vector<float> gray(static_cast<std::size_t>(targetWidth) * targetHeight);
    for (int y = 0; y < targetHeight; ++y) {
        const int top = static_cast<int>(static_cast<long long>(y) * height / targetHeight);
        const int bottom = std::max(top + 1, static_cast<int>(static_cast<long long>(y + 1) * height / targetHeight));
        for (int x = 0; x < targetWidth; ++x) {
            const int left = static_cast<int>(static_cast<long long>(x) * width / targetWidth);
            const int right = std::max(left + 1, static_cast<int>(static_cast<long long>(x + 1) * width / targetWidth));
            float sum = 0.0f;
            for (int j = top; j < bottom; ++j) {
                const float* row = rgb.data() + (static_cast<std::size_t>(j) * width + left) * 3;
                for (int i = left; i < right; ++i, row += 3) sum += 0.299f * row[0] + 0.587f * row[1] + 0.114f * row[2];
            }
            gray[static_cast<std::size_t>(y) * targetWidth + x] = sum / static_cast<float>((bottom - top) * (right - left));
        }
    }
    return gray;
}

std::vector<float> ImageAligner::localContrast(const std::vector<float>& gray, int width, int height) {
    // Kayan toplamla kutu ortalaması (iki geçiş); kenarda yalnızca görüntünün içi sayılır.
    const int radius = std::max(2, std::max(width, height) / 40);
    const auto box = [&](const std::vector<float>& source) {
        std::vector<float> rows(source.size()), result(source.size());
        for (int y = 0; y < height; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * width;
            double sum = 0.0;
            for (int x = 0; x < std::min(radius, width); ++x) sum += source[row + x];
            for (int x = 0; x < width; ++x) {
                if (x + radius < width) sum += source[row + x + radius];
                if (x - radius - 1 >= 0) sum -= source[row + x - radius - 1];
                rows[row + x] = static_cast<float>(sum / (std::min(x + radius, width - 1) - std::max(x - radius, 0) + 1));
            }
        }
        for (int x = 0; x < width; ++x) {
            double sum = 0.0;
            for (int y = 0; y < std::min(radius, height); ++y) sum += rows[static_cast<std::size_t>(y) * width + x];
            for (int y = 0; y < height; ++y) {
                if (y + radius < height) sum += rows[static_cast<std::size_t>(y + radius) * width + x];
                if (y - radius - 1 >= 0) sum -= rows[static_cast<std::size_t>(y - radius - 1) * width + x];
                result[static_cast<std::size_t>(y) * width + x] = static_cast<float>(sum / (std::min(y + radius, height - 1) - std::max(y - radius, 0) + 1));
            }
        }
        return result;
    };
    const std::vector<float> mean = box(gray);
    std::vector<float> squares(gray.size());
    for (std::size_t i = 0; i < gray.size(); ++i) squares[i] = gray[i] * gray[i];
    squares = box(squares);
    constexpr float NOISE = 0.012f;         // düz ve patlamış yerler gürültüyle dolmasın
    for (std::size_t i = 0; i < gray.size(); ++i) {
        const float deviation = std::sqrt(std::max(squares[i] - mean[i] * mean[i], 0.0f) + NOISE * NOISE);
        squares[i] = std::clamp(0.5f + 0.15f * (gray[i] - mean[i]) / deviation, 0.0f, 1.0f);
    }
    return squares;
}

ImageAligner::Result ImageAligner::align(const std::vector<float>& reference, const std::vector<float>& moved, int width, int height, const Options& options) {
    Result result;
    const std::size_t count = static_cast<std::size_t>(std::max(width, 0)) * std::max(height, 0);
    if (width < 8 || height < 8 || reference.size() != count || moved.size() != count) return result;

    std::vector<Level> fixed(1), other(1);
    fixed[0] = {width, height, reference};
    other[0] = {width, height, moved};
    while (std::max(fixed.back().width, fixed.back().height) > COARSEST_SIDE && std::min(fixed.back().width, fixed.back().height) > 16) {
        fixed.push_back(half(fixed.back()));
        other.push_back(half(other.back()));
    }

    // Kaba arama: yalnızca kayma.
    Similarity t;
    if (options.start != nullptr) {
        t = *options.start;
    } else {
        const Level& a = fixed.back();
        const float side = static_cast<float>(std::max(a.width, a.height));
        float best = -2.0f;
        for (int dy = -SEARCH; dy <= SEARCH; ++dy) {
            for (int dx = -SEARCH; dx <= SEARCH; ++dx) {
                const Similarity candidate{1.0f, 0.0f, dx / side, dy / side};
                // Yakın kayma yeğlenir: düz görüntüde uzağa atlamasın.
                const float score = correlation(a, other.back(), candidate, options.overlap) - 0.002f * static_cast<float>(std::abs(dx) + std::abs(dy));
                if (score > best) {
                    best = score;
                    t = candidate;
                }
            }
        }
    }

    double gain = 1.0, offset = 0.0;
    for (int level = static_cast<int>(fixed.size()) - 1; level >= 0; --level) {
        const Level& a = fixed[level];
        const Level& b = other[level];
        const float side = static_cast<float>(std::max(a.width, a.height));
        const float cx = a.width * 0.5f - 0.5f, cy = a.height * 0.5f - 0.5f;
        float scale = 0.05f;                                       // aykırı eşiği: önceki turun ortalama farkı
        for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
            double m[PARAMETERS][PARAMETERS + 1] = {};
            double absolute = 0.0, used = 0.0;
            for (int y = 1; y < a.height - 1; ++y) {
                for (int x = 1; x < a.width - 1; ++x) {
                    const float px = (x - cx) / side, py = (y - cy) / side;
                    const float sx = (t.a * px - t.b * py + t.x) * side + cx, sy = (t.b * px + t.a * py + t.y) * side + cy;
                    const int ix = static_cast<int>(std::floor(sx)), iy = static_cast<int>(std::floor(sy));
                    if (ix < 1 || iy < 1 || ix >= b.width - 2 || iy >= b.height - 2) continue;
                    const float fx = sx - ix, fy = sy - iy;
                    const float* row = b.pixels.data() + static_cast<std::size_t>(iy) * b.width + ix;
                    const float v00 = row[0], v10 = row[1], v01 = row[b.width], v11 = row[b.width + 1];
                    const float value = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
                    const float gx = ((v10 - v00) * (1 - fy) + (v11 - v01) * fy) * side * static_cast<float>(gain);
                    const float gy = ((v01 - v00) * (1 - fx) + (v11 - v10) * fx) * side * static_cast<float>(gain);
                    const double error = a.pixels[static_cast<std::size_t>(y) * a.width + x] - (gain * value + offset);
                    const double weight = std::fabs(error) <= 2.0 * scale ? 1.0 : 2.0 * scale / std::fabs(error);
                    const double j[PARAMETERS] = {gx * px + gy * py, gy * px - gx * py, gx, gy, value, 1.0};
                    for (int r = 0; r < PARAMETERS; ++r) {
                        for (int c = r; c < PARAMETERS; ++c) m[r][c] += weight * j[r] * j[c];
                        m[r][PARAMETERS] += weight * j[r] * error;
                    }
                    absolute += std::fabs(error);
                    used += 1.0;
                }
            }
            if (used < options.overlap * 0.67 * a.width * a.height) return result;     // kareler neredeyse örtüşmüyor
            for (int r = 1; r < PARAMETERS; ++r) {
                for (int c = 0; c < r; ++c) m[r][c] = m[c][r];
            }
            for (int r = 0; r < PARAMETERS; ++r) m[r][r] *= 1.0 + 1e-6;
            if (!solve(m)) break;
            t.a += static_cast<float>(m[0][PARAMETERS]);
            t.b += static_cast<float>(m[1][PARAMETERS]);
            t.x += static_cast<float>(m[2][PARAMETERS]);
            t.y += static_cast<float>(m[3][PARAMETERS]);
            gain += m[4][PARAMETERS];
            offset += m[5][PARAMETERS];
            scale = std::max(static_cast<float>(absolute / used), 0.002f);
            const double step = (std::fabs(m[0][PARAMETERS]) + std::fabs(m[1][PARAMETERS])) * 0.5 + std::fabs(m[2][PARAMETERS]) + std::fabs(m[3][PARAMETERS]);
            if (step * side < 0.005) break;                          // pikselin iki yüzde birinden az oynadı
        }
        if (!std::isfinite(t.a + t.b + t.x + t.y) || std::hypot(t.a, t.b) < 0.5f || std::hypot(t.a, t.b) > 2.0f) return result;
    }

    const std::size_t check = std::min<std::size_t>(2, fixed.size() - 1);    // küçük kat: bulanıklık farkı benzerliği düşürmesin
    result.transform = t;
    result.gain = static_cast<float>(gain);
    result.similarity = correlation(fixed[check], other[check], t, options.overlap);
    result.reliable = result.similarity >= options.reliable;
    return result;
}

} // namespace Kutil
