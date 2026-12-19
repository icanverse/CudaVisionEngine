#ifndef KIVILCIM_DEPTH_DEPTH_HEURISTICDEPTHESTIMATOR_H
#define KIVILCIM_DEPTH_DEPTH_HEURISTICDEPTHESTIMATOR_H

#include "Depth/DepthEstimator.h"

namespace Kdepth {

    // Klasik (yapay zekâsız) derinlik tahmini. Vision'daki ipucu kernellerini
    // (Kernels/DepthAnalysis.cu) birleştirir:
    //   - odak: keskin bölgeler yakın
    //   - pus: soluk ve açık bölgeler uzak
    //   - dikey konum: görüntünün altı yakın
    // Birleşik harita görüntü rehberli bilateral filtreyle yumuşatılır; derinlik
    // nesne kenarlarında komşu nesneye taşmaz.
    // Sonuç kaba bir tahmindir; editörde izohipslerle düzeltilmesi beklenir.
    class HeuristicDepthEstimator final : public DepthEstimator {
    public:
        float focusWeight = 0.5f;
        float hazeWeight = 0.3f;
        float verticalWeight = 0.2f;
        float edgeSensitivity = 0.10f;   // bilateral renk sigması: küçüldükçe kenarlar daha keskin korunur
        int edgePasses = 2;

        [[nodiscard]] const char* getName() const override { return "Klasik (odak + pus + konum)"; }

        bool estimate(const float* d_rgb, int width, int height, int channels,
                      bool bottomRowFirst, DepthMap& outDepth) override;
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_HEURISTICDEPTHESTIMATOR_H
