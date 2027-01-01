#ifndef KIVILCIM_DEPTH_DEPTH_DEPTHEFFECTS_H
#define KIVILCIM_DEPTH_DEPTH_DEPTHEFFECTS_H

#include "Depth/DepthMap.h"

namespace Kdepth {

    // Derinlikle bulanıklık: odaktaki derinlik net kalır, uzaklaştıkça disk biçiminde bulanıklaşır.
    struct FocusBlurSettings {
        float focus = 0.8f;      // net derinlik (1 yakın, 0 uzak)
        float range = 0.1f;      // odağın iki yanında net kalan derinlik aralığı
        float radius = 0.0f;     // en büyük bulanıklık yarıçapı (piksel); 0 etkisiz
        float glow = 0.0f;       // bulanık yerlerde parlak noktaların güçlenmesi, 0-1
    };

    // Sis: uzaktaki pikseller sis rengine karışır.
    struct FogSettings {
        float density = 0.0f;    // 0 etkisiz, 1 en uzakta neredeyse tam örter
        float start = 0.2f;      // sisin başladığı uzaklık (0 en yakın, 1 en uzak)
        float color[3] = {0.84f, 0.87f, 0.90f};
    };

    // Derinlik haritasıyla çalışan görüntü etkileri. Görüntü: VRAM'de float RGB (channels >= 3), satır 0 alt kenar.
    // Derinlik haritası başka boyutta olabilir; aradeğerlenir. Hata: exception.
    class DepthEffects {
    public:
        static void focusBlur(float* d_rgb, int width, int height, int channels, const DepthMap& depth, const FocusBlurSettings& settings);
        static void fog(float* d_rgb, int width, int height, int channels, const DepthMap& depth, const FogSettings& settings);

        // Görüntüden otomatik derinlik (HeuristicDepthEstimator). Uzun kenar sabit bir çalışma boyutuna indirilir:
        // önizleme ile tam çözünürlük aynı sonucu verir.
        static bool estimate(const float* d_rgb, int width, int height, int channels, DepthMap& outDepth);
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_DEPTHEFFECTS_H
