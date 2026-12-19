#ifndef KIVILCIM_UTILITY_MASK_MASKMATH_CUH
#define KIVILCIM_UTILITY_MASK_MASKMATH_CUH

// Maske çekirdeklerinin piksel matematiği. Hem GPU'da hem CPU testlerinde
// derlenebilsin diye __host__ __device__ satır içi fonksiyonlardır.

#if defined(__CUDACC__)
#define KUTIL_HOST_DEVICE __host__ __device__
#else
#define KUTIL_HOST_DEVICE
#endif

namespace Kutil {
namespace MaskMath {

    constexpr int OPERATION_REPLACE = 0;
    constexpr int OPERATION_ADD = 1;
    constexpr int OPERATION_SUBTRACT = 2;
    constexpr int OPERATION_INTERSECT = 3;

    // Nokta çokgenin içinde mi (çift-tek kuralı). xy: x0, y0, x1, y1, ...
    KUTIL_HOST_DEVICE inline bool insidePolygon(const float* xy, int count, float px, float py) {
        bool inside = false;
        for (int i = 0, j = count - 1; i < count; j = i++) {
            const float ax = xy[2 * i];
            const float ay = xy[2 * i + 1];
            const float bx = xy[2 * j];
            const float by = xy[2 * j + 1];
            if ((ay > py) != (by > py)) {
                const float crossX = (bx - ax) * (py - ay) / (by - ay) + ax;
                if (px < crossX) inside = !inside;
            }
        }
        return inside;
    }

    // Pikselin (x, y: görüntü pikseli, y aşağı) çokgen içinde kalan oranı, 0-255.
    // 2×2 örnek: kenarlar merdivenlenmeden yumuşar.
    KUTIL_HOST_DEVICE inline int pixelCoverage(const float* xy, int count, int x, int y) {
        int samples = 0;
        samples += insidePolygon(xy, count, x + 0.25f, y + 0.25f) ? 1 : 0;
        samples += insidePolygon(xy, count, x + 0.75f, y + 0.25f) ? 1 : 0;
        samples += insidePolygon(xy, count, x + 0.25f, y + 0.75f) ? 1 : 0;
        samples += insidePolygon(xy, count, x + 0.75f, y + 0.75f) ? 1 : 0;
        return (samples * 255 + 2) / 4;
    }

    // Mevcut maske değerini yeni şeklin kapsamasıyla birleştirir.
    KUTIL_HOST_DEVICE inline unsigned char combine(int current, int coverage, int operation) {
        switch (operation) {
            case OPERATION_ADD:       return static_cast<unsigned char>(current > coverage ? current : coverage);
            case OPERATION_SUBTRACT:  return static_cast<unsigned char>((current * (255 - coverage) + 127) / 255);
            case OPERATION_INTERSECT: return static_cast<unsigned char>(current < coverage ? current : coverage);
            default:                  return static_cast<unsigned char>(coverage);
        }
    }

    // Üç geçişli kutu bulanıklığının, istenen yumuşatma yarıçapına (≈ 2σ) karşılık
    // gelen kutu yarıçapı. 0 → yumuşatma yok.
    KUTIL_HOST_DEVICE inline int boxRadiusForFeather(float feather) {
        if (feather < 0.5f) return 0;
        const int radius = static_cast<int>(feather * 0.5f + 0.5f);
        return radius < 1 ? 1 : radius;
    }

    KUTIL_HOST_DEVICE inline int clampIndex(int index, int count) {
        return index < 0 ? 0 : (index >= count ? count - 1 : index);
    }

    // Bir satırın / sütunun kayan pencereli kutu ortalaması (kenarlar uzatılır).
    // stride: ardışık elemanlar arası adım (satır için 1, sütun için genişlik).
    KUTIL_HOST_DEVICE inline void boxBlurLine(const unsigned char* source, unsigned char* target,
                                              int count, int stride, int radius) {
        const int window = 2 * radius + 1;
        int sum = 0;
        for (int i = -radius; i <= radius; ++i) {
            sum += source[clampIndex(i, count) * stride];
        }
        for (int i = 0; i < count; ++i) {
            target[i * stride] = static_cast<unsigned char>((sum + window / 2) / window);
            sum += source[clampIndex(i + radius + 1, count) * stride];
            sum -= source[clampIndex(i - radius, count) * stride];
        }
    }

} // namespace MaskMath
} // namespace Kutil

#endif // KIVILCIM_UTILITY_MASK_MASKMATH_CUH
