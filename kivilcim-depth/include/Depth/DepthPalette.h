#ifndef KIVILCIM_DEPTH_DEPTH_DEPTHPALETTE_H
#define KIVILCIM_DEPTH_DEPTH_DEPTHPALETTE_H

#ifdef __CUDACC__
#define KDEPTH_HOST_DEVICE __host__ __device__
#else
#define KDEPTH_HOST_DEVICE
#endif

namespace Kdepth {

    // Derinlik renk skalası: uzak (0) mavi → mor → yakın (1) kırmızı.
    // Editördeki gradyan şeridi, hat renkleri ve önizleme aynı fonksiyonu kullanır.
    struct DepthColor {
        float red;
        float green;
        float blue;
    };

    KDEPTH_HOST_DEVICE inline DepthColor depthToColor(float depth) {
        const float t = depth < 0.0f ? 0.0f : (depth > 1.0f ? 1.0f : depth);

        // Üç durak: mavi (0.16, 0.38, 0.96), mor (0.62, 0.28, 0.78), kırmızı (0.96, 0.22, 0.16)
        if (t < 0.5f) {
            const float k = t * 2.0f;
            return { 0.16f + (0.62f - 0.16f) * k, 0.38f + (0.28f - 0.38f) * k, 0.96f + (0.78f - 0.96f) * k };
        }
        const float k = (t - 0.5f) * 2.0f;
        return { 0.62f + (0.96f - 0.62f) * k, 0.28f + (0.22f - 0.28f) * k, 0.78f + (0.16f - 0.78f) * k };
    }

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_DEPTHPALETTE_H
