#ifndef KIVILCIM_LIGHTING_LIGHTING_LIGHTINGMATH_CUH
#define KIVILCIM_LIGHTING_LIGHTING_LIGHTINGMATH_CUH

// Işıklandırmanın piksel matematiği (host + device; CPU'da test edilir).
//
// Uzay: x sağa, y YUKARI (tampon satır düzeni), z yüzeyden yukarı; birim görüntü
// genişliği (1 piksel = 1 / width). Bakış yönü (0, 0, 1).

#if defined(__CUDACC__)
#define KLIGHT_HD __host__ __device__
#else
#define KLIGHT_HD
#endif

#include <math.h>

namespace Klight {
namespace LightingMath {

    constexpr int TYPE_POINT = 0;
    constexpr int TYPE_DIRECTIONAL = 1;
    constexpr int TYPE_SPOT = 2;
    constexpr int MAX_SHADOW_STEPS = 192;
    constexpr float SHADOW_BIAS = 0.0015f;
    constexpr float MAX_SLOPE = 2.0f;   // yüzey eğimi bu değere yumuşakça sınırlanır (~63°)
    constexpr float PORTRAIT_SLOPE = 0.45f;   // portre: ~24°, siluette hale oluşmaz
    constexpr float PORTRAIT_WRAP = 0.45f;    // portre: ışık yüzeyin arkasına bu kadar sarar

    // CPU'da hazırlanmış ışık (tampon uzayında).
    struct GpuLight {
        int type;
        float color[3];         // renk × yoğunluk
        float position[3];      // nokta / spot
        float direction[3];     // yönlü: ışığa doğru birim vektör; spot: ışıktan hedefe birim eksen
        float radius;
        float cosOuter;         // spot koni
        float cosInner;
    };

    struct GpuParams {
        float ambient[3];       // renk × yoğunluk
        float relief;
        float specularStrength;
        float shininess;
        int shadows;
        float shadowStrength;
        float shadowHardness;   // yumuşak gölge katsayısı (büyük = keskin)
        int portrait;           // yumuşak yüzey: düşük eğim sınırı ve saran ışık
    };

    KLIGHT_HD inline float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

    KLIGHT_HD inline float smoothStep(float edge0, float edge1, float x) {
        const float t = clamp01((x - edge0) / (edge1 - edge0));
        return t * t * (3.0f - 2.0f * t);
    }

    KLIGHT_HD inline float heightAt(const float* depth, int width, int height, int x, int y, float relief) {
        x = x < 0 ? 0 : (x >= width ? width - 1 : x);
        y = y < 0 ? 0 : (y >= height ? height - 1 : y);
        return depth[y * width + x] * relief;
    }

    // Yükseklik alanı üzerinde ışığa doğru yürüyerek görünürlük (0 gölge, 1 açık).
    // dirX/dirY: piksel adımında birim yatay yön; slope: birim yatay mesafe başına yükselme;
    // maxDistance: ışığa olan yatay mesafe (yönlüde sonsuz).
    KLIGHT_HD inline float shadowVisibility(const float* depth, int width, int height, int x, int y,
                                            float startZ, float dirX, float dirY, float slope, float maxDistance,
                                            const GpuParams& params) {
        const float texel = 1.0f / width;
        float visibility = 1.0f;
        float t = 1.0f;
        for (int step = 0; step < MAX_SHADOW_STEPS; ++step) {
            const int sx = static_cast<int>(x + 0.5f + dirX * t);
            const int sy = static_cast<int>(y + 0.5f + dirY * t);
            if (sx < 0 || sy < 0 || sx >= width || sy >= height) break;
            const float distance = t * texel;
            if (distance > maxDistance) break;

            const float rayZ = startZ + slope * distance + SHADOW_BIAS;
            const float terrain = depth[sy * width + sx] * params.relief;
            const float ratio = params.shadowHardness * (rayZ - terrain) / distance;
            visibility = ratio < visibility ? ratio : visibility;
            if (visibility <= 0.0f) return 0.0f;

            t += 1.0f + t * 0.02f;   // uzaklaştıkça adım büyür (erişim artar)
        }
        return clamp01(visibility);
    }

    // Komşu iki pikselin derinlik farkı; yüzey sayılamayacak kadar dikse (nesne sınırı) yumuşakça sıfıra iner.
    // limit: farkın sönmeye başladığı değer, üç katında biter.
    KLIGHT_HD inline float surfaceStep(float difference, float limit) {
        return difference * (1.0f - smoothStep(limit, 3.0f * limit, fabsf(difference)));
    }

    // Bir pikselin gölgelendirme çarpanı ve parlaması. slope: hazır eğim alanı (piksel başına x, y); yoksa depth'ten hesaplanır.
    KLIGHT_HD inline void shadePixel(const float* depth, const float* slope, int width, int height, int x, int y,
                                     const GpuLight* lights, int lightCount, const GpuParams& params,
                                     float* outShade, float* outSpecular) {
        const float texel = 1.0f / width;
        const float h = heightAt(depth, width, height, x, y, params.relief);
        float dhdx, dhdy;
        if (slope != nullptr) {
            dhdx = slope[y * width + x] * params.relief / texel;
            dhdy = slope[(height + y) * width + x] * params.relief / texel;
        } else {
            dhdx = (heightAt(depth, width, height, x + 1, y, params.relief) -
                    heightAt(depth, width, height, x - 1, y, params.relief)) / (2.0f * texel);
            dhdy = (heightAt(depth, width, height, x, y + 1, params.relief) -
                    heightAt(depth, width, height, x, y - 1, params.relief)) / (2.0f * texel);
        }
        // Eğim sınırı: g → MAX_SLOPE·tanh(g / MAX_SLOPE). Küçük eğimler değişmez, derinlik
        // sıçramaları (siluet) dik duvar yerine yumuşak bir kenar olur.
        const float maxSlope = params.portrait ? PORTRAIT_SLOPE : MAX_SLOPE;
        float slopeScale = 1.0f;
        const float gradient = sqrtf(dhdx * dhdx + dhdy * dhdy);
        if (gradient > 1e-6f) slopeScale = maxSlope * tanhf(gradient / maxSlope) / gradient;
        float nx = -dhdx * slopeScale, ny = -dhdy * slopeScale, nz = 1.0f;
        const float nLength = sqrtf(nx * nx + ny * ny + nz * nz);
        nx /= nLength; ny /= nLength; nz /= nLength;

        const float px = (x + 0.5f) * texel;
        const float py = (y + 0.5f) * texel;

        for (int c = 0; c < 3; ++c) {
            outShade[c] = params.ambient[c];
            outSpecular[c] = 0.0f;
        }

        for (int i = 0; i < lightCount; ++i) {
            const GpuLight& light = lights[i];
            float lx, ly, lz;
            float attenuation = 1.0f;
            float horizontalDistance = 1e30f;

            if (light.type == TYPE_DIRECTIONAL) {
                lx = light.direction[0]; ly = light.direction[1]; lz = light.direction[2];
            } else {
                lx = light.position[0] - px;
                ly = light.position[1] - py;
                lz = light.position[2] - h;
                const float distance = sqrtf(lx * lx + ly * ly + lz * lz);
                if (distance < 1e-6f) continue;
                horizontalDistance = sqrtf(lx * lx + ly * ly);
                lx /= distance; ly /= distance; lz /= distance;

                // Yumuşak erişim penceresi: radius'ta sıfır
                const float range = clamp01(1.0f - (distance / light.radius) * (distance / light.radius));
                attenuation = range * range;

                if (light.type == TYPE_SPOT) {
                    // Işıktan piksele yön, koni ekseniyle
                    const float alongAxis = -(lx * light.direction[0] + ly * light.direction[1] + lz * light.direction[2]);
                    attenuation *= smoothStep(light.cosOuter, light.cosInner, alongAxis);
                }
            }
            if (attenuation <= 0.0f) continue;

            float diffuse = nx * lx + ny * ly + nz * lz;
            if (params.portrait) diffuse = (diffuse + PORTRAIT_WRAP) / (1.0f + PORTRAIT_WRAP);
            if (diffuse <= 0.0f) continue;

            float visibility = 1.0f;
            if (params.shadows) {
                const float horizontal = sqrtf(lx * lx + ly * ly);
                if (horizontal > 1e-4f) {
                    const float slope = lz / horizontal;
                    visibility = shadowVisibility(depth, width, height, x, y, h, lx / horizontal, ly / horizontal,
                                                  slope, horizontalDistance, params);
                    visibility = 1.0f - params.shadowStrength * (1.0f - visibility);
                }
            }

            // Blinn-Phong: yarı vektör (L + V), V = (0, 0, 1)
            float hx = lx, hy = ly, hz = lz + 1.0f;
            const float hLength = sqrtf(hx * hx + hy * hy + hz * hz);
            hx /= hLength; hy /= hLength; hz /= hLength;
            const float nh = nx * hx + ny * hy + nz * hz;
            const float specular = nh > 0.0f ? params.specularStrength * powf(nh, params.shininess) : 0.0f;

            const float amount = attenuation * visibility;
            for (int c = 0; c < 3; ++c) {
                outShade[c] += light.color[c] * diffuse * amount;
                outSpecular[c] += light.color[c] * specular * amount;
            }
        }
    }

} // namespace LightingMath
} // namespace Klight

#endif // KIVILCIM_LIGHTING_LIGHTING_LIGHTINGMATH_CUH
