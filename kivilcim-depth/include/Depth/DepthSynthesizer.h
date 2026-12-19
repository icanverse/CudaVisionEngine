#ifndef KIVILCIM_DEPTH_DEPTH_DEPTHSYNTHESIZER_H
#define KIVILCIM_DEPTH_DEPTH_DEPTHSYNTHESIZER_H

#include "Cuda/CudaBuffer.cuh"
#include "Depth/DepthMap.h"
#include "Depth/DepthShapes.h"

#include <vector>

namespace Kdepth {

    struct SynthesisSettings {
        bool anchorBorders = false;     // görüntü kenarlarını borderDepth'e sabitle
        float borderDepth = 0.0f;
        // Etkileşimli (sürükleme sırasında): en ince seviyede az yineleme; bırakınca tam çözüm.
        bool interactive = false;
    };

    // İzohips hatları ve alanlardan derinlik haritası üretir.
    //
    // Sonuç = taban + Δ. Hat ve alan pikselleri kısıttır: orada Δ = hedef − taban.
    // Kısıtsız piksellerde Δ, Laplace denklemiyle (komşuların ortalaması)
    // yumuşakça doldurulur. Çözüm kaba-ince piramitle GPU'da yapılır.
    // - Otomatik modda taban tahmin edilen haritadır: düzenlenmeyen hatlarda
    //   Δ ≈ 0 olduğu için yalnızca oynanan bölge değişir, ayrıntı korunur.
    // - Elle modda taban sabittir; sonuç saf enterpolasyondur.
    class DepthSynthesizer {
    public:
        void synthesize(const DepthMap& base, const std::vector<float>& baseHost,
                        const std::vector<IsoContour>& contours,
                        const std::vector<DepthRegion>& regions,
                        const SynthesisSettings& settings,
                        DepthMap& outDepth);

        // Derinliği RGB float görüntüye boyar (önizleme için, width*height*3).
        static void colorize(const DepthMap& depth, float* d_rgbOut);

    private:
        // Piramit seviyeleri ve CPU kısıt tamponları çağrılar arasında korunur
        // (her çağrıda GPU belleği ayırıp bırakmak senkron ve yavaştı).
        struct Level {
            int width = 0;
            int height = 0;
            Kivilcim::Core::Cuda::CudaBuffer<float> delta;
            Kivilcim::Core::Cuda::CudaBuffer<float> scratch;
            Kivilcim::Core::Cuda::CudaBuffer<unsigned char> mask;
        };

        std::vector<Level> levels;
        std::vector<float> hostDelta;           // en ince seviyenin kısıtları
        std::vector<unsigned char> hostMask;
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_DEPTHSYNTHESIZER_H
