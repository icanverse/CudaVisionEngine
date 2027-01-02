#ifndef KIVILCIM_DEPTH_DEPTH_DEPTHESTIMATOR_H
#define KIVILCIM_DEPTH_DEPTH_DEPTHESTIMATOR_H

#include "Depth/DepthMap.h"

namespace Kdepth {

    // Tek görüntüden derinlik tahmini arayüzü. Klasik yöntem (HeuristicDepthEstimator)
    // kullanılır. Yapay zekâ modeli arka planda çalıştığı için bu arayüzden geçmez:
    // sonucu DepthLayerDocument::analyzeWith ile verilir.
    class DepthEstimator {
    public:
        virtual ~DepthEstimator() = default;

        // Editörde gösterilecek yöntem adı.
        [[nodiscard]] virtual const char* getName() const = 0;

        // d_rgb: VRAM'de width x height x channels float RGB (0..1).
        // bottomRowFirst: satır 0 görüntünün alt kenarı mı?
        // outDepth bu boyuta getirilir ve 0..1 yakınlıkla doldurulur.
        virtual bool estimate(const float* d_rgb, int width, int height, int channels,
                              bool bottomRowFirst, DepthMap& outDepth) = 0;
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_DEPTHESTIMATOR_H
