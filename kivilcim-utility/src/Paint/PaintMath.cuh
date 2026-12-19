#ifndef KIVILCIM_UTILITY_PAINT_PAINTMATH_CUH
#define KIVILCIM_UTILITY_PAINT_PAINTMATH_CUH

// Fırça çekirdeklerinin piksel matematiği (host + device; CPU'da test edilir).

#if defined(__CUDACC__)
#define KUTIL_PAINT_HD __host__ __device__
#else
#define KUTIL_PAINT_HD
#endif

#include <math.h>

namespace Kutil {
namespace PaintMath {

    // Noktanın (px, py) [a, b] doğru parçasına uzaklığı.
    KUTIL_PAINT_HD inline float segmentDistance(float px, float py, float ax, float ay, float bx, float by) {
        const float dx = bx - ax;
        const float dy = by - ay;
        const float lengthSquared = dx * dx + dy * dy;
        float t = lengthSquared > 0.0f ? ((px - ax) * dx + (py - ay) * dy) / lengthSquared : 0.0f;
        t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
        const float ex = px - (ax + t * dx);
        const float ey = py - (ay + t * dy);
        return sqrtf(ex * ex + ey * ey);
    }

    // Fırça ucunun merkezden uzaklığa göre örtücülüğü (0-1). Sert uçta kenar
    // yarım piksel kenar yumuşatmasıyla çizilir; yumuşak uçta sertlik
    // yarıçapından sonra smoothstep ile söner.
    KUTIL_PAINT_HD inline float brushFalloff(float distance, float radius, float hardness) {
        if (radius <= 0.0f) return 0.0f;
        if (hardness >= 0.999f) {
            const float edge = radius - distance + 0.5f;
            return edge <= 0.0f ? 0.0f : (edge >= 1.0f ? 1.0f : edge);
        }
        const float t = distance / radius;
        if (t >= 1.0f) return 0.0f;
        if (t <= hardness) return 1.0f;
        float s = (t - hardness) / (1.0f - hardness);
        s = s * s * (3.0f - 2.0f * s);
        return 1.0f - s;
    }

    // Düz (premultiplied olmayan) RGBA'da "üstüne boya": base üstüne renk, alfa a.
    // rgba: 0-255 giriş / çıkış, color: 0-1.
    KUTIL_PAINT_HD inline void paintOver(const unsigned char* base, unsigned char* out,
                                         const float* color, float amount) {
        const float baseAlpha = base[3] / 255.0f;
        const float outAlpha = amount + baseAlpha * (1.0f - amount);
        if (outAlpha <= 0.0f) {
            out[0] = base[0]; out[1] = base[1]; out[2] = base[2]; out[3] = 0;
            return;
        }
        for (int c = 0; c < 3; ++c) {
            const float value = (color[c] * 255.0f * amount + base[c] * baseAlpha * (1.0f - amount)) / outAlpha;
            out[c] = static_cast<unsigned char>(value < 0.0f ? 0.0f : (value > 255.0f ? 255.0f : value + 0.5f));
        }
        out[3] = static_cast<unsigned char>(outAlpha * 255.0f + 0.5f);
    }

    // Silgi: renk korunur, alfa (1 - a) ile çarpılır.
    KUTIL_PAINT_HD inline void eraseOver(const unsigned char* base, unsigned char* out, float amount) {
        out[0] = base[0];
        out[1] = base[1];
        out[2] = base[2];
        out[3] = static_cast<unsigned char>(base[3] * (1.0f - amount) + 0.5f);
    }

} // namespace PaintMath
} // namespace Kutil

#endif // KIVILCIM_UTILITY_PAINT_PAINTMATH_CUH
