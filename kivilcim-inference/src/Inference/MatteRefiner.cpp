#include "Inference/MatteRefiner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <thread>

namespace Kinfer {

namespace {

constexpr int WORK_SIDE = 2048;             // süzgeçlerin çalıştığı uzun kenar; katsayılar tam boyuta taşınır
constexpr float GUIDE_RADIUS = 7.0f;        // 1024 piksellik kenara göre
constexpr float GUIDE_EPSILON = 2.5e-5f;    // küçük: saç gibi düşük kontrastlı ayrıntıyı izler
constexpr float COLOR_RADIUS = 40.0f;       // ayıklamanın geniş ve dar turu (1024'e göre)
constexpr float DETAIL_RADIUS = 5.0f;

using Plane = std::vector<float>;

template <typename Work>
void parallelRows(int height, const Work& work) {
    const int count = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 16);
    std::vector<std::thread> threads;
    for (int i = 0; i < count; ++i) {
        const int begin = static_cast<int>(static_cast<long long>(height) * i / count);
        const int end = static_cast<int>(static_cast<long long>(height) * (i + 1) / count);
        if (begin < end) threads.emplace_back([&work, begin, end] { work(begin, end); });
    }
    for (std::thread& thread : threads) thread.join();
}

// Kenarda daralan pencereyle ortalama (yatay, sonra dikey).
void boxBlur(const Plane& in, Plane& out, int width, int height, int radius) {
    Plane middle(in.size());
    parallelRows(height, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const float* s = in.data() + static_cast<std::size_t>(y) * width;
            float* d = middle.data() + static_cast<std::size_t>(y) * width;
            double sum = 0.0;
            for (int x = 0; x < std::min(radius, width); ++x) sum += s[x];
            for (int x = 0; x < width; ++x) {
                if (x + radius < width) sum += s[x + radius];
                if (x - radius - 1 >= 0) sum -= s[x - radius - 1];
                d[x] = static_cast<float>(sum / (std::min(x + radius, width - 1) - std::max(x - radius, 0) + 1));
            }
        }
    });
    out.resize(in.size());
    parallelRows(width, [&](int begin, int end) {      // sütun dilimleri
        std::vector<double> sums(end - begin, 0.0);
        const auto add = [&](int y, double sign) {
            const float* row = middle.data() + static_cast<std::size_t>(y) * width;
            for (int x = begin; x < end; ++x) sums[x - begin] += sign * row[x];
        };
        for (int y = 0; y < std::min(radius, height); ++y) add(y, 1.0);
        for (int y = 0; y < height; ++y) {
            if (y + radius < height) add(y + radius, 1.0);
            if (y - radius - 1 >= 0) add(y - radius - 1, -1.0);
            const double scale = 1.0 / (std::min(y + radius, height - 1) - std::max(y - radius, 0) + 1);
            float* row = out.data() + static_cast<std::size_t>(y) * width;
            for (int x = begin; x < end; ++x) row[x] = static_cast<float>(sums[x - begin] * scale);
        }
    });
}

// Piksel merkezleri hizalı çift doğrusal örnek.
struct Sampler {
    int width, height;
    float scaleX, scaleY;

    Sampler(int width, int height, int targetWidth, int targetHeight)
        : width(width), height(height), scaleX(static_cast<float>(width) / targetWidth), scaleY(static_cast<float>(height) / targetHeight) {}

    struct Point {
        std::size_t i00, i10, i01, i11;
        float fx, fy;
        [[nodiscard]] float of(const Plane& p) const {
            const float top = p[i00] + (p[i10] - p[i00]) * fx, bottom = p[i01] + (p[i11] - p[i01]) * fx;
            return top + (bottom - top) * fy;
        }
    };
    [[nodiscard]] Point at(int x, int y) const {
        const float sx = std::clamp((x + 0.5f) * scaleX - 0.5f, 0.0f, width - 1.0f), sy = std::clamp((y + 0.5f) * scaleY - 0.5f, 0.0f, height - 1.0f);
        const int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
        const int x1 = std::min(x0 + 1, width - 1), y1 = std::min(y0 + 1, height - 1);
        const std::size_t row0 = static_cast<std::size_t>(y0) * width, row1 = static_cast<std::size_t>(y1) * width;
        return {row0 + x0, row0 + x1, row1 + x0, row1 + x1, sx - x0, sy - y0};
    }
};

// Alan ortalamasıyla küçültülmüş RGB (0-1).
std::array<Plane, 3> shrink(const unsigned char* rgba, int width, int height, int w, int h) {
    std::array<Plane, 3> out;
    for (Plane& plane : out) plane.resize(static_cast<std::size_t>(w) * h);
    parallelRows(h, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const int y0 = static_cast<int>(static_cast<long long>(y) * height / h), y1 = std::max(y0 + 1, static_cast<int>(static_cast<long long>(y + 1) * height / h));
            for (int x = 0; x < w; ++x) {
                const int x0 = static_cast<int>(static_cast<long long>(x) * width / w), x1 = std::max(x0 + 1, static_cast<int>(static_cast<long long>(x + 1) * width / w));
                long long sum[3] = {};
                for (int sy = y0; sy < y1; ++sy) {
                    const unsigned char* p = rgba + (static_cast<std::size_t>(sy) * width + x0) * 4;
                    for (int sx = x0; sx < x1; ++sx, p += 4) for (int c = 0; c < 3; ++c) sum[c] += p[c];
                }
                const float scale = 1.0f / (255.0f * (x1 - x0) * (y1 - y0));
                for (int c = 0; c < 3; ++c) out[c][static_cast<std::size_t>(y) * w + x] = sum[c] * scale;
            }
        }
    });
    return out;
}

// Ağırlıklı yerel ortalama renk: blur(I * agirlik) / blur(agirlik).
std::array<Plane, 3> localColor(const std::array<Plane, 3>& image, const Plane& weight, int w, int h, int radius) {
    Plane sum;
    boxBlur(weight, sum, w, h, radius);
    std::array<Plane, 3> out;
    Plane product(weight.size());
    for (int c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < product.size(); ++i) product[i] = image[c][i] * weight[i];
        boxBlur(product, out[c], w, h, radius);
        for (std::size_t i = 0; i < product.size(); ++i) out[c][i] /= sum[i] + 1e-5f;
    }
    return out;
}

float smooth(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace

MatteRefiner::Result MatteRefiner::refine(const std::vector<float>& coarse, int coarseWidth, int coarseHeight,
                                          const unsigned char* rgba, int width, int height, bool cleanColors) {
    Result result;
    const float ratio = std::min(1.0f, static_cast<float>(WORK_SIDE) / std::max(width, height));
    const int w = std::max(1, static_cast<int>(std::lround(width * ratio))), h = std::max(1, static_cast<int>(std::lround(height * ratio)));
    const float unit = std::max(w, h) / 1024.0f;
    const auto radius = [&](float size) { return std::max(1, static_cast<int>(std::lround(size * unit))); };
    const std::size_t count = static_cast<std::size_t>(w) * h;
    const std::array<Plane, 3> image = shrink(rgba, width, height, w, h);

    Plane matte(count);
    {
        const Sampler sampler(coarseWidth, coarseHeight, w, h);
        parallelRows(h, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) for (int x = 0; x < w; ++x) matte[static_cast<std::size_t>(y) * w + x] = sampler.at(x, y).of(coarse);
        });
    }

    // Renkli güdümlü süzgeç (He ve ark.): her pencerede alfa = a . renk + b.
    const int r = radius(GUIDE_RADIUS);
    std::array<Plane, 3> mean, slope;
    Plane meanMatte, offset(count), scratch(count), band;
    for (int c = 0; c < 3; ++c) boxBlur(image[c], mean[c], w, h, r);
    boxBlur(matte, meanMatte, w, h, r);
    std::array<Plane, 6> variance;              // rr rg rb gg gb bb
    std::array<Plane, 3> covariance;
    int k = 0;
    for (int a = 0; a < 3; ++a) {
        for (int b = a; b < 3; ++b, ++k) {
            for (std::size_t i = 0; i < count; ++i) scratch[i] = image[a][i] * image[b][i];
            boxBlur(scratch, variance[k], w, h, r);
            for (std::size_t i = 0; i < count; ++i) variance[k][i] -= mean[a][i] * mean[b][i];
        }
        for (std::size_t i = 0; i < count; ++i) scratch[i] = image[a][i] * matte[i];
        boxBlur(scratch, covariance[a], w, h, r);
        for (std::size_t i = 0; i < count; ++i) covariance[a][i] -= mean[a][i] * meanMatte[i];
        slope[a].resize(count);
    }
    parallelRows(h, [&](int begin, int end) {
        for (std::size_t i = static_cast<std::size_t>(begin) * w; i < static_cast<std::size_t>(end) * w; ++i) {
            const double rr = variance[0][i] + GUIDE_EPSILON, rg = variance[1][i], rb = variance[2][i];
            const double gg = variance[3][i] + GUIDE_EPSILON, gb = variance[4][i], bb = variance[5][i] + GUIDE_EPSILON;
            const double m00 = gg * bb - gb * gb, m01 = gb * rb - rg * bb, m02 = rg * gb - gg * rb;
            const double m11 = rr * bb - rb * rb, m12 = rb * rg - rr * gb, m22 = rr * gg - rg * rg;
            const double determinant = rr * m00 + rg * m01 + rb * m02;
            const double inverse = determinant > 1e-18 ? 1.0 / determinant : 0.0;
            const double c0 = covariance[0][i], c1 = covariance[1][i], c2 = covariance[2][i];
            slope[0][i] = static_cast<float>((m00 * c0 + m01 * c1 + m02 * c2) * inverse);
            slope[1][i] = static_cast<float>((m01 * c0 + m11 * c1 + m12 * c2) * inverse);
            slope[2][i] = static_cast<float>((m02 * c0 + m12 * c1 + m22 * c2) * inverse);
            offset[i] = meanMatte[i] - slope[0][i] * mean[0][i] - slope[1][i] * mean[1][i] - slope[2][i] * mean[2][i];
        }
    });
    for (Plane* plane : {&slope[0], &slope[1], &slope[2], &offset}) {
        boxBlur(*plane, scratch, w, h, r);
        plane->swap(scratch);
    }
    // Bant: modelin geniş bir alanda kararsız olduğu yerler (saç, kürk). Sert kenarda model aynen kalır; süzgeç orada pus yapar.
    for (std::size_t i = 0; i < count; ++i) scratch[i] = 4.0f * matte[i] * (1.0f - matte[i]);
    boxBlur(scratch, band, w, h, r);

    const Sampler sampler(w, h, width, height), coarseSampler(coarseWidth, coarseHeight, width, height);
    result.alpha.resize(static_cast<std::size_t>(width) * height);
    parallelRows(height, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * width + x;
                const unsigned char* p = rgba + i * 4;
                const Sampler::Point at = sampler.at(x, y);
                const float model = coarseSampler.at(x, y).of(coarse);
                const float weight = smooth(0.12f, 0.34f, at.of(band));
                float value = model;
                if (weight > 0.0f) {
                    const float guided = at.of(slope[0]) * p[0] / 255.0f + at.of(slope[1]) * p[1] / 255.0f + at.of(slope[2]) * p[2] / 255.0f + at.of(offset);
                    value += (std::clamp(guided, 0.0f, 1.0f) - model) * weight;
                }
                value = std::clamp((value - 0.05f) / 0.91f, 0.0f, 1.0f);
                result.alpha[i] = static_cast<unsigned char>(std::lround(value * 255.0f));
            }
        }
    });
    if (!cleanColors) return result;

    // Renk ayıklama (Forte, blur fusion): I = aF + (1 - a)B; F ve B yakın çevrenin konu ve zemin renklerinden.
    Plane small(count), inverse(count);
    parallelRows(h, [&](int begin, int end) {
        const Sampler alphaSampler(width, height, w, h);
        for (int y = begin; y < end; ++y) {
            for (int x = 0; x < w; ++x) {
                const Sampler::Point at = alphaSampler.at(x, y);
                small[static_cast<std::size_t>(y) * w + x] = (result.alpha[at.i00] + result.alpha[at.i10] + result.alpha[at.i01] + result.alpha[at.i11]) / 1020.0f;
            }
        }
    });
    for (std::size_t i = 0; i < count; ++i) inverse[i] = 1.0f - small[i];
    std::array<Plane, 3> foreground = localColor(image, small, w, h, radius(COLOR_RADIUS));
    std::array<Plane, 3> background = localColor(image, inverse, w, h, radius(COLOR_RADIUS));
    for (int c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < count; ++i) {
            const float a = small[i];
            foreground[c][i] = std::clamp(foreground[c][i] + a * (image[c][i] - a * foreground[c][i] - (1.0f - a) * background[c][i]), 0.0f, 1.0f);
        }
    }
    foreground = localColor(foreground, small, w, h, radius(DETAIL_RADIUS));
    background = localColor(image, inverse, w, h, radius(DETAIL_RADIUS));

    result.rgba.assign(rgba, rgba + static_cast<std::size_t>(width) * height * 4);
    parallelRows(height, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * width + x;
                const float a = result.alpha[i] / 255.0f;
                if (a >= 1.0f) continue;
                const Sampler::Point at = sampler.at(x, y);
                unsigned char* p = result.rgba.data() + i * 4;
                for (int c = 0; c < 3; ++c) {
                    const float f = at.of(foreground[c]), b = at.of(background[c]);
                    const float color = f + a * (p[c] / 255.0f - a * f - (1.0f - a) * b);
                    p[c] = static_cast<unsigned char>(std::lround(std::clamp(color, 0.0f, 1.0f) * 255.0f));
                }
            }
        }
    });
    return result;
}

} // namespace Kinfer
