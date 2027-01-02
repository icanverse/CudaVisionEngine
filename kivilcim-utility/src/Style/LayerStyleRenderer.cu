#include "Style/LayerStyleRenderer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace Kutil {

namespace {

constexpr int BLOCK = 16;
constexpr float FAR_AWAY = 1.0e6f;
constexpr float MAX_LEVEL_SIGMA = 3.5f;         // bundan geniş bulanıklık küçültülmüş görüntüde yapılır
constexpr float GLOW_SIGMA = 0.5f;              // görünen yarıçap → standart sapma

struct Image {
    int width, height;
};

__device__ inline bool pixelOf(const Image& image, int& x, int& y) {
    x = blockIdx.x * blockDim.x + threadIdx.x;
    y = blockIdx.y * blockDim.y + threadIdx.y;
    return x < image.width && y < image.height;
}

__device__ inline size_t at(const Image& image, int x, int y) {
    x = min(max(x, 0), image.width - 1);
    y = min(max(y, 0), image.height - 1);
    return static_cast<size_t>(y) * image.width + x;
}

__device__ inline float unit(float value) { return fminf(fmaxf(value, 0.0f), 1.0f); }
__device__ inline float smooth(float from, float to, float value) {
    const float t = unit((value - from) / (to - from));
    return t * t * (3.0f - 2.0f * t);
}
__device__ inline float toLinear(float v) {
    return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
}
__device__ inline float toGamma(float v) {
    return v <= 0.0031308f ? v * 12.92f : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

__device__ inline float bilinear(const float* source, const Image& image, float x, float y) {
    const int ix = static_cast<int>(floorf(x)), iy = static_cast<int>(floorf(y));
    const float fx = x - ix, fy = y - iy;
    const float low = source[at(image, ix, iy)] * (1.0f - fx) + source[at(image, ix + 1, iy)] * fx;
    const float high = source[at(image, ix, iy + 1)] * (1.0f - fx) + source[at(image, ix + 1, iy + 1)] * fx;
    return low * (1.0f - fy) + high * fy;
}

__global__ void alphaKernel(const float* rgba, float* alpha, Image image) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    alpha[i] = unit(rgba[i * 4 + 3]);
}

// --- Bulanıklık ---

__global__ void halveKernel(const float* source, Image from, float* target, Image to) {
    int x, y;
    if (!pixelOf(to, x, y)) return;
    target[at(to, x, y)] = 0.25f * (source[at(from, 2 * x, 2 * y)] + source[at(from, 2 * x + 1, 2 * y)] +
                                    source[at(from, 2 * x, 2 * y + 1)] + source[at(from, 2 * x + 1, 2 * y + 1)]);
}

__global__ void gaussKernel(const float* source, float* target, Image image, float sigma, int radius, bool vertical) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const float scale = -0.5f / (sigma * sigma);
    float sum = 0.0f, total = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        const float weight = expf(scale * i * i);
        sum += weight * source[vertical ? at(image, x, y + i) : at(image, x + i, y)];
        total += weight;
    }
    target[at(image, x, y)] = sum / total;
}

__device__ inline void splineWeights(float t, float (&w)[4]) {
    const float t2 = t * t, t3 = t2 * t;
    w[0] = (1.0f - 3.0f * t + 3.0f * t2 - t3) / 6.0f;
    w[1] = (4.0f - 6.0f * t2 + 3.0f * t3) / 6.0f;
    w[2] = (1.0f + 3.0f * t + 3.0f * t2 - 3.0f * t3) / 6.0f;
    w[3] = t3 / 6.0f;
}

// Küçültülmüş görüntüden B-spline ile geri büyütür (kare izi kalmaz).
__global__ void enlargeKernel(const float* source, Image from, float* target, Image to, int factor) {
    int x, y;
    if (!pixelOf(to, x, y)) return;
    const float sx = (x + 0.5f) / factor - 0.5f, sy = (y + 0.5f) / factor - 0.5f;
    const int ix = static_cast<int>(floorf(sx)), iy = static_cast<int>(floorf(sy));
    float wx[4], wy[4];
    splineWeights(sx - ix, wx);
    splineWeights(sy - iy, wy);
    float sum = 0.0f;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) sum += wx[i] * wy[j] * source[at(from, ix + i - 1, iy + j - 1)];
    }
    target[at(to, x, y)] = sum;
}

// --- Kenara uzaklık (sıçramalı yayılma) ---

// Alfanın 0,5'i geçtiği yerlerde, kenarın piksel altı konumu tohumdur.
__global__ void seedKernel(const float* alpha, float* seeds, Image image) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t index = at(image, x, y);
    const float self = alpha[index] - 0.5f;
    const auto crossing = [&](int dx, int dy) {     // komşuya giderken kenarın yeri (0..1); geçmiyorsa çok uzak
        const float other = alpha[at(image, x + dx, y + dy)] - 0.5f;
        return (self >= 0.0f) != (other >= 0.0f) ? fmaxf(self / (self - other), 1e-3f) : FAR_AWAY;
    };
    const float left = crossing(-1, 0), right = crossing(1, 0), down = crossing(0, -1), up = crossing(0, 1);
    const float h = fminf(left, right), v = fminf(down, up);
    if (h >= FAR_AWAY && v >= FAR_AWAY) {
        seeds[index * 2] = seeds[index * 2 + 1] = -FAR_AWAY;
        return;
    }
    // Yatay h, dikey v uzaklıkta kesen doğrunun piksele en yakın noktası.
    const float nx = 1.0f / h, ny = 1.0f / v, norm = nx * nx + ny * ny;
    seeds[index * 2] = x + (left < right ? -nx : nx) / norm;
    seeds[index * 2 + 1] = y + (down < up ? -ny : ny) / norm;
}

__global__ void floodKernel(const float* source, float* target, Image image, int step) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    float best = FAR_AWAY * FAR_AWAY, bestX = -FAR_AWAY, bestY = -FAR_AWAY;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const int nx = x + i * step, ny = y + j * step;
            if (nx < 0 || ny < 0 || nx >= image.width || ny >= image.height) continue;
            const float* seed = source + at(image, nx, ny) * 2;
            if (seed[0] <= -FAR_AWAY) continue;
            const float dx = seed[0] - x, dy = seed[1] - y, d = dx * dx + dy * dy;
            if (d < best) {
                best = d;
                bestX = seed[0];
                bestY = seed[1];
            }
        }
    }
    const size_t index = at(image, x, y) * 2;
    target[index] = bestX;
    target[index + 1] = bestY;
}

__global__ void distanceKernel(const float* seeds, const float* alpha, float* distance, Image image) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    const float d = seeds[i * 2] <= -FAR_AWAY ? FAR_AWAY : hypotf(seeds[i * 2] - x, seeds[i * 2 + 1] - y);
    distance[i] = alpha[i] >= 0.5f ? -d : d;
}

// --- Stiller ---

struct Paint {
    float3 color;
    float opacity;
};

__device__ inline float spread(float value, float amount) { return unit(value / fmaxf(1.0f - amount, 0.02f)); }

__device__ inline void mixColor(float* rgb, const float3& color, float amount) {
    rgb[0] += (color.x - rgb[0]) * amount;
    rgb[1] += (color.y - rgb[1]) * amount;
    rgb[2] += (color.z - rgb[2]) * amount;
}

// Rengi altına koyar (düz alfa).
__device__ inline void under(float* pixel, const float3& color, float coverage) {
    const float alpha = pixel[3] + coverage * (1.0f - pixel[3]);
    if (alpha <= 1e-6f) return;
    const float part = pixel[3] / alpha;
    pixel[0] = pixel[0] * part + color.x * (1.0f - part);
    pixel[1] = pixel[1] * part + color.y * (1.0f - part);
    pixel[2] = pixel[2] * part + color.z * (1.0f - part);
    pixel[3] = alpha;
}

// Rengi üstüne koyar (düz alfa).
__device__ inline void over(float* pixel, const float3& color, float coverage) {
    const float alpha = coverage + pixel[3] * (1.0f - coverage);
    if (alpha <= 1e-6f) return;
    mixColor(pixel, color, coverage / alpha);
    pixel[3] = alpha;
}

__global__ void shadowKernel(const float* blurred, const float* alpha, float* target, Image image, Paint paint, float amount,
                             float offsetX, float offsetY, float fill) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    const float cover = spread(bilinear(blurred, image, x - offsetX, y - offsetY), amount) * paint.opacity;
    target[i * 4] = paint.color.x;
    target[i * 4 + 1] = paint.color.y;
    target[i * 4 + 2] = paint.color.z;
    target[i * 4 + 3] = cover * (1.0f - alpha[i] * (1.0f - fill));   // içi saydam katmanın altından görünmez
}

__global__ void fillKernel(float* layer, Image image, float fill, Paint overlay) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    float* pixel = layer + at(image, x, y) * 4;
    mixColor(pixel, overlay.color, overlay.opacity);
    pixel[3] *= fill;
}

// İç gölge ve iç ışıma: kenardan içeri azalan örtü. additive: ekran karışımı.
__global__ void innerKernel(const float* blurred, const float* alpha, float* layer, Image image, Paint paint, float amount,
                            float offsetX, float offsetY, bool additive) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    if (alpha[i] <= 0.0f) return;
    const float edge = 1.0f - bilinear(blurred, image, x - offsetX, y - offsetY);
    const float cover = spread(unit(additive ? edge * 2.0f : edge), amount) * paint.opacity * alpha[i];
    float* pixel = layer + i * 4;
    if (!additive) {
        over(pixel, paint.color, cover);
        return;
    }
    const float3 color = make_float3(1.0f - (1.0f - pixel[0]) * (1.0f - paint.color.x), 1.0f - (1.0f - pixel[1]) * (1.0f - paint.color.y),
                                     1.0f - (1.0f - pixel[2]) * (1.0f - paint.color.z));
    over(pixel, pixel[3] > 0.0f ? color : paint.color, cover);
}

__global__ void rampKernel(const float* distance, float* ramp, Image image, float size) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    ramp[i] = unit(-distance[i] / size);
}

__global__ void bevelKernel(const float* ramp, const float* alpha, float* layer, Image image, float3 light, float3 dark, float opacity,
                            float lightX, float lightY, float gain) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    if (alpha[i] <= 0.0f) return;
    const float gx = (ramp[at(image, x + 1, y)] - ramp[at(image, x - 1, y)]) * 0.5f;
    const float gy = (ramp[at(image, x, y + 1)] - ramp[at(image, x, y - 1)]) * 0.5f;
    const float shade = -(gx * lightX + gy * lightY) * gain;    // yüzey ışığa bakıyorsa artı
    over(layer + i * 4, shade > 0.0f ? light : dark, unit(fabsf(shade)) * opacity * alpha[i]);
}

__global__ void strokeKernel(const float* distance, const float* alpha, float* layer, Image image, Paint paint, float size, int position,
                             float fill) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    const float d = distance[i];
    float* pixel = layer + i * 4;
    if (position == 0) {
        under(pixel, paint.color, unit(size - d + 0.5f) * paint.opacity * (1.0f - alpha[i] * (1.0f - fill)));
    } else if (position == 1) {
        over(pixel, paint.color, unit(d + size + 0.5f) * alpha[i] * paint.opacity);
    } else {
        over(pixel, paint.color, unit(size * 0.5f - fabsf(d) + 0.5f) * paint.opacity);
    }
}

// Neon borusu: kapsaması tube'e, rengi katmana yazılır. contour: kenar çizgisi; yoksa katmanın kendisi.
__global__ void tubeCoverageKernel(const float* distance, const float* alpha, float* tube, Image image, float thickness, bool contour) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    tube[i] = contour ? unit(thickness * 0.5f - fabsf(distance[i]) + 0.5f) * unit(thickness) : alpha[i];
}

__global__ void tubeKernel(const float* distance, const float* tube, float* layer, Image image, float3 color, float core, float power,
                           float thickness, bool contour) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    if (tube[i] <= 0.0f) return;
    const float half = fmaxf(thickness * 0.5f, 0.5f);
    const float depth = contour ? 1.0f - fabsf(distance[i]) / half : -distance[i] / half;
    const float heat = core * smooth(0.1f, 0.8f, depth);
    const float3 hot = make_float3(color.x + (1.0f - color.x) * heat, color.y + (1.0f - color.y) * heat, color.z + (1.0f - color.z) * heat);
    float* pixel = layer + i * 4;
    if (contour) over(pixel, hot, tube[i] * unit(power));
    else mixColor(pixel, hot, unit(power));
}

__global__ void accumulateKernel(const float* source, float* target, Image image, float weight, bool first) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    target[i] = (first ? 0.0f : target[i]) + source[i] * weight;
}

// Işığı hedefe doğrusal ışıkta ekler: taban aydınlıksa doyar, taşmaz. Saydam yerde ışık kendi rengiyle görünür.
// source katmanın kendi alanını da aydınlatır; outside: yalnızca dışını.
__global__ void lightKernel(const float* source, const float* alpha, float* target, Image image, float3 linear, float power, bool outside,
                            bool keepAlpha) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    float strength = source[i] * power;
    if (outside) strength *= 1.0f - alpha[i];
    if (strength <= 1e-5f) return;
    float* pixel = target + i * 4;
    const float backdrop = pixel[3];
    if (keepAlpha && backdrop <= 0.0f) return;
    const float light[3] = {1.0f - expf(-linear.x * strength), 1.0f - expf(-linear.y * strength), 1.0f - expf(-linear.z * strength)};
    const float peak = fmaxf(light[0], fmaxf(light[1], light[2]));
    if (peak <= 1e-5f) return;
    // Koyu geçişte basamak görünmesin diye bir basamaktan küçük, konuma bağlı pay.
    const unsigned int hash = (static_cast<unsigned int>(x) * 73856093u) ^ (static_cast<unsigned int>(y) * 19349663u);
    const float grain = ((((hash ^ (hash >> 13)) * 1274126177u) >> 24) / 255.0f - 0.5f) * (1.0f / 255.0f) * unit(peak * 40.0f);
    const float cover = keepAlpha ? 0.0f : peak * (1.0f - backdrop);
    const float alphaOut = backdrop + cover;
    for (int c = 0; c < 3; ++c) {
        const float base = toLinear(unit(pixel[c]));
        const float lit = toGamma(1.0f - (1.0f - base) * (1.0f - light[c]));
        const float alone = toGamma(light[c] / peak);
        pixel[c] = unit((lit * backdrop + alone * cover) / alphaOut + grain);
    }
    pixel[3] = alphaOut;
}

// Kenar ışığı: kenardan içeri azalan, ışığa bakan kenarda güçlü aydınlık. Altındaki görüntüyü aydınlatır (koyu yer az,
// açık yer çok parlar); dokusu kalır. smoothAlpha: kenarın yönü bunun eğiminden.
__global__ void rimKernel(const float* distance, const float* smoothAlpha, const float* alpha, float* target, Image image, float3 first, float3 second,
                          float2 toFirst, float2 toSecond, float size, float wrap, float power, bool keepAlpha) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    if (alpha[i] <= 0.0f || distance[i] >= 1.0f) return;
    const float depth = unit(-distance[i] / size);
    if (depth >= 1.0f) return;
    const float gx = smoothAlpha[at(image, x - 1, y)] - smoothAlpha[at(image, x + 1, y)];
    const float gy = smoothAlpha[at(image, x, y - 1)] - smoothAlpha[at(image, x, y + 1)];
    const float length = hypotf(gx, gy);
    if (length < 1e-6f) return;
    const float fade = (1.0f - depth) * (1.0f - depth) * smooth(0.0f, 0.25f / size, length);
    const auto facing = [&](float2 light) {
        const float value = unit(((gx * light.x + gy * light.y) / length + wrap) / (1.0f + wrap));
        return value * value * (3.0f - 2.0f * value) * fade * power * alpha[i];
    };
    const float a = facing(toFirst), b = facing(toSecond);
    const float3 light = make_float3(first.x * a + second.x * b, first.y * a + second.y * b, first.z * a + second.z * b);
    float* pixel = target + i * 4;
    if (pixel[3] <= 0.0f) {
        if (keepAlpha) return;
        pixel[0] = pixel[1] = pixel[2] = 0.0f;
    }
    const float parts[3] = {light.x, light.y, light.z};
    float peak = 0.0f;
    for (int c = 0; c < 3; ++c) {
        const float base = toLinear(unit(pixel[c]));
        const float added = parts[c] * (0.18f + 2.2f * base);
        peak = fmaxf(peak, 1.0f - expf(-added));
        pixel[c] = unit(toGamma(1.0f - (1.0f - base) * expf(-added)));
    }
    if (!keepAlpha) pixel[3] = fmaxf(pixel[3], peak);
}

__global__ void areaKernel(const unsigned char* mask, float* rgba, Image image) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = 1.0f;
    rgba[i * 4 + 3] = mask != nullptr ? mask[i] / 255.0f : 1.0f;
}

__global__ void maskToFloatKernel(const unsigned char* mask, float* target, Image image) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    target[i] = mask[i] / 255.0f;
}

__global__ void floatToMaskKernel(const float* source, unsigned char* mask, Image image, bool invert) {
    int x, y;
    if (!pixelOf(image, x, y)) return;
    const size_t i = at(image, x, y);
    const float value = unit(source[i]);
    mask[i] = static_cast<unsigned char>((invert ? 1.0f - value : value) * 255.0f + 0.5f);
}

dim3 gridOf(const Image& image) { return dim3((image.width + BLOCK - 1) / BLOCK, (image.height + BLOCK - 1) / BLOCK); }
const dim3 CELL(BLOCK, BLOCK);

void check(const char* stage) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(std::string("katman stili (") + stage + "): " + cudaGetErrorString(status));
}

float3 colorOf(const float (&color)[3]) { return make_float3(color[0], color[1], color[2]); }

float linearOf(float v) { return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); }

// Işık rengi: en parlak kanalı 1; güçlü yerde hafifçe beyaza kaçar (gerçek ışıkta olduğu gibi).
float3 lightColor(const float (&color)[3]) {
    float rgb[3] = {linearOf(color[0]), linearOf(color[1]), linearOf(color[2])};
    const float luminance = 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2];
    for (float& value : rgb) value += 0.03f * luminance;
    return make_float3(rgb[0], rgb[1], rgb[2]);
}

float2 directionOf(float degrees) {
    const float radians = degrees * 3.14159265f / 180.0f;
    return make_float2(std::cos(radians), std::sin(radians));
}

} // namespace

void LayerStyleRenderer::fit(Buffer& buffer, std::size_t size) {
    if (buffer.size() != size) buffer.resizeDiscard(size);
}

void LayerStyleRenderer::areaFromMask(const unsigned char* mask, float* rgba, int width, int height) {
    const Image image{width, height};
    areaKernel<<<gridOf(image), CELL>>>(mask, rgba, image);
    check("alan");
}

void LayerStyleRenderer::softenMask(const unsigned char* source, unsigned char* target, int newWidth, int newHeight, float sigma, bool invert) {
    width = newWidth;
    height = newHeight;
    fit(alpha, count());
    const Image image{width, height};
    maskToFloatKernel<<<gridOf(image), CELL>>>(source, alpha.data(), image);
    blur(alpha, field, sigma);
    floatToMaskKernel<<<gridOf(image), CELL>>>(field.data(), target, image, invert);
    check("maske");
}

void LayerStyleRenderer::blur(const Buffer& source, Buffer& result, float sigma) {
    fit(result, count());
    const Image full{width, height};
    if (sigma < 0.2f) {
        result.copyFromDevice(source.data(), count());
        return;
    }
    int factor = 1;
    Image image = full;
    const float* from = source.data();
    int slot = 0;
    while (sigma / static_cast<float>(factor) > MAX_LEVEL_SIGMA && std::min(image.width, image.height) > 8) {
        const Image half{(image.width + 1) / 2, (image.height + 1) / 2};
        fit(levels[slot], std::max(levels[slot].size(), static_cast<std::size_t>(half.width) * half.height));
        halveKernel<<<gridOf(half), CELL>>>(from, image, levels[slot].data(), half);
        from = levels[slot].data();
        slot ^= 1;
        image = half;
        factor *= 2;
    }
    float level = sigma / static_cast<float>(factor);
    if (factor > 1) level = std::sqrt(std::max(level * level - 1.0f / 3.0f - 1.0f / 12.0f, 0.04f));     // küçültme ve büyütmenin payı
    const int radius = std::max(1, static_cast<int>(std::ceil(level * 3.0f)));
    fit(work, count());
    gaussKernel<<<gridOf(image), CELL>>>(from, work.data(), image, level, radius, false);
    if (factor == 1) {
        gaussKernel<<<gridOf(image), CELL>>>(work.data(), result.data(), image, level, radius, true);
    } else {
        fit(levels[slot], std::max(levels[slot].size(), static_cast<std::size_t>(image.width) * image.height));
        gaussKernel<<<gridOf(image), CELL>>>(work.data(), levels[slot].data(), image, level, radius, true);
        enlargeKernel<<<gridOf(full), CELL>>>(levels[slot].data(), image, result.data(), full, factor);
    }
    check("bulanıklık");
}

void LayerStyleRenderer::measureDistance(float range) {
    fit(distance, count());
    const Image image{width, height};
    for (Buffer& buffer : seeds) fit(buffer, count() * 2);
    seedKernel<<<gridOf(image), CELL>>>(alpha.data(), seeds[0].data(), image);
    int step = 1;
    while (static_cast<float>(step) < range && step < std::max(width, height)) step *= 2;
    int current = 0;
    const auto flood = [&](int length) {
        floodKernel<<<gridOf(image), CELL>>>(seeds[current].data(), seeds[current ^ 1].data(), image, length);
        current ^= 1;
    };
    for (; step >= 1; step /= 2) flood(step);
    flood(1);
    distanceKernel<<<gridOf(image), CELL>>>(seeds[current].data(), alpha.data(), distance.data(), image);
    check("uzaklık");
}

void LayerStyleRenderer::begin(const float* layer, int newWidth, int newHeight, const LayerStyles& newStyles, float newScale, float lineWidth) {
    width = newWidth;
    height = newHeight;
    styles = newStyles;
    scale = newScale;
    fit(alpha, count());
    const Image image{width, height};
    alphaKernel<<<gridOf(image), CELL>>>(layer, alpha.data(), image);

    const StyleEffect& neon = styles.at(StyleKind::NEON);
    const bool contour = neon.mode == static_cast<int>(NeonMode::CONTOUR);
    tubeWidth = std::max((contour || lineWidth <= 0.0f ? neon.distance : lineWidth) * scale, 0.0f);
    float range = 0.0f;
    if (styles.has(StyleKind::STROKE)) range = std::max(range, styles.at(StyleKind::STROKE).size * scale + 2.0f);
    if (styles.has(StyleKind::BEVEL)) range = std::max(range, styles.at(StyleKind::BEVEL).size * scale + 2.0f);
    if (neon.enabled) range = std::max(range, tubeWidth + 2.0f);
    if (styles.has(StyleKind::RIM)) range = std::max(range, styles.at(StyleKind::RIM).size * scale + 2.0f);
    if (range > 0.0f) measureDistance(range);
    if (neon.enabled) {
        fit(tube, count());
        tubeCoverageKernel<<<gridOf(image), CELL>>>(distance.data(), alpha.data(), tube.data(), image, tubeWidth, contour);
    }
    check("hazırlık");
}

bool LayerStyleRenderer::shadow(float* target) {
    const StyleEffect& effect = styles.at(StyleKind::SHADOW);
    if (!effect.enabled || effect.opacity <= 0.0f) return false;
    blur(alpha, field, effect.size * scale * GLOW_SIGMA);
    const float2 toLight = directionOf(effect.angle);
    const float length = effect.distance * scale;
    const Image image{width, height};
    shadowKernel<<<gridOf(image), CELL>>>(field.data(), alpha.data(), target, image, {colorOf(effect.color), effect.opacity}, effect.amount,
                                          -toLight.x * length, -toLight.y * length, styles.fillOpacity);
    check("gölge");
    return true;
}

void LayerStyleRenderer::decorate(float* layer) {
    const Image image{width, height};
    const dim3 grid = gridOf(image);
    const float fill = std::clamp(styles.fillOpacity, 0.0f, 1.0f);

    const StyleEffect& overlay = styles.at(StyleKind::COLOR);
    if (fill < 1.0f || overlay.enabled) {
        fillKernel<<<grid, CELL>>>(layer, image, fill, {colorOf(overlay.color), overlay.enabled ? std::clamp(overlay.opacity, 0.0f, 1.0f) : 0.0f});
    }
    const StyleEffect& innerGlow = styles.at(StyleKind::INNER_GLOW);
    if (innerGlow.enabled) {
        blur(alpha, field, innerGlow.size * scale * GLOW_SIGMA);
        innerKernel<<<grid, CELL>>>(field.data(), alpha.data(), layer, image, {colorOf(innerGlow.color), innerGlow.opacity}, innerGlow.amount, 0.0f, 0.0f, true);
    }
    const StyleEffect& innerShadow = styles.at(StyleKind::INNER_SHADOW);
    if (innerShadow.enabled) {
        blur(alpha, field, innerShadow.size * scale * GLOW_SIGMA);
        const float2 toLight = directionOf(innerShadow.angle);
        const float length = innerShadow.distance * scale;
        innerKernel<<<grid, CELL>>>(field.data(), alpha.data(), layer, image, {colorOf(innerShadow.color), innerShadow.opacity}, innerShadow.amount,
                                    -toLight.x * length, -toLight.y * length, false);
    }
    const StyleEffect& bevel = styles.at(StyleKind::BEVEL);
    if (bevel.enabled && bevel.size > 0.0f) {
        const float size = std::max(bevel.size * scale, 1.0f);
        fit(glow, count());
        rampKernel<<<grid, CELL>>>(distance.data(), glow.data(), image, size);
        blur(glow, field, size * 0.18f);
        const float2 toLight = directionOf(bevel.angle);
        bevelKernel<<<grid, CELL>>>(field.data(), alpha.data(), layer, image, colorOf(bevel.color), colorOf(bevel.color2), bevel.opacity,
                                    toLight.x, toLight.y, size * bevel.amount);
    }
    const StyleEffect& stroke = styles.at(StyleKind::STROKE);
    if (stroke.enabled && stroke.size > 0.0f) {
        strokeKernel<<<grid, CELL>>>(distance.data(), alpha.data(), layer, image, {colorOf(stroke.color), stroke.opacity}, stroke.size * scale,
                                     stroke.mode, fill);
    }
    const StyleEffect& neon = styles.at(StyleKind::NEON);
    if (neon.enabled && neon.opacity > 0.0f) {
        tubeKernel<<<grid, CELL>>>(distance.data(), tube.data(), layer, image, colorOf(neon.color), neon.amount, neon.opacity * 2.0f, tubeWidth,
                                   neon.mode == static_cast<int>(NeonMode::CONTOUR));
    }
    check("katman");
}

void LayerStyleRenderer::light(float* target, float opacity, bool keepAlpha) {
    const Image image{width, height};
    const StyleEffect& rim = styles.at(StyleKind::RIM);
    if (rim.enabled && rim.opacity > 0.0f && rim.size > 0.0f) {
        const float size = std::max(rim.size * scale, 1.5f);
        blur(alpha, field, size * 0.3f);
        const bool both = rim.mode == static_cast<int>(RimMode::BOTH_SIDES);
        const float2 toFirst = directionOf(rim.angle), toSecond = directionOf(180.0f - rim.angle);
        rimKernel<<<gridOf(image), CELL>>>(distance.data(), field.data(), alpha.data(), target, image, lightColor(rim.color),
                                           both ? lightColor(rim.color2) : make_float3(0.0f, 0.0f, 0.0f), toFirst, toSecond, size, rim.amount,
                                           rim.opacity * opacity * 2.0f, keepAlpha);
    }
    const StyleEffect& outer = styles.at(StyleKind::GLOW);
    if (outer.enabled && outer.opacity > 0.0f) {
        blur(alpha, field, outer.size * scale * GLOW_SIGMA);
        const float power = outer.opacity * opacity * 2.4f / std::max(1.0f - outer.amount, 0.1f);
        lightKernel<<<gridOf(image), CELL>>>(field.data(), alpha.data(), target, image, lightColor(outer.color), power, true, keepAlpha);
    }
    const StyleEffect& neon = styles.at(StyleKind::NEON);
    if (neon.enabled && neon.opacity > 0.0f && neon.size > 0.0f) {
        // Boruya yakın parlak hale + geniş, sönük hale. İnce boruda da hale kaybolmasın diye genişlikle güçlenir.
        constexpr float PARTS[][2] = {{0.05f, 0.9f}, {0.17f, 0.55f}, {0.5f, 0.35f}};
        fit(glow, count());
        bool first = true;
        for (const auto& [part, weight] : PARTS) {
            const float sigma = std::max(neon.size * scale * part, 0.3f);
            blur(tube, field, sigma);
            const float gain = std::clamp(std::sqrt(sigma * 2.5f / std::max(tubeWidth, 0.5f)), 1.0f, 6.0f);
            accumulateKernel<<<gridOf(image), CELL>>>(field.data(), glow.data(), image, weight * gain, first);
            first = false;
        }
        lightKernel<<<gridOf(image), CELL>>>(glow.data(), alpha.data(), target, image, lightColor(neon.color), neon.opacity * opacity * 1.6f, false, keepAlpha);
    }
    check("ışık");
}

} // namespace Kutil
