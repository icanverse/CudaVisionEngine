#ifndef KIVILCIM_INFERENCE_INFERENCE_MATTEREFINER_H
#define KIVILCIM_INFERENCE_INFERENCE_MATTEREFINER_H

#include <vector>

namespace Kinfer {

    // Modelin küçük maskesini (0-1, coarseWidth x coarseHeight) görüntünün tam boyutuna taşır. İşlemcide çalışır.
    //   1. Kenar bandında maske görüntünün rengine göre inceltilir (renkli güdümlü süzgeç): saç ve ince kenar.
    //   2. Yarı saydam piksellerde arka planın rengi ayıklanır: yeni zeminde eski zeminin izi kalmaz.
    // Satır sırası görüntü ve maskede aynı olmalıdır.
    class MatteRefiner {
    public:
        struct Result {
            std::vector<unsigned char> alpha;     // width * height
            std::vector<unsigned char> rgba;      // ayıklanmış renkler; alfa kaynağınki. cleanColors kapalıysa boş
        };

        static Result refine(const std::vector<float>& coarse, int coarseWidth, int coarseHeight,
                             const unsigned char* rgba, int width, int height, bool cleanColors);
    };

} // namespace Kinfer

#endif // KIVILCIM_INFERENCE_INFERENCE_MATTEREFINER_H
