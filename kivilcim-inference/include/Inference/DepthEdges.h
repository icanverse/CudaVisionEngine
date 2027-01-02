#ifndef KIVILCIM_INFERENCE_INFERENCE_DEPTHEDGES_H
#define KIVILCIM_INFERENCE_INFERENCE_DEPTHEDGES_H

#include <vector>

namespace Kinfer {

    // Derinliğin konu sınırını konu maskesine oturtur. Derinlik modelinin sınırı birkaç piksel yumuşak ve kaymıştır; maske
    // nesnenin gerçek kenarını izler. Sınırın iki yanındaki şerit, kendi tarafının içinden gelen derinlikle doldurulur.
    // İki tarafın derinliği yakınsa (nesnenin yere değdiği yer) dokunulmaz.
    class DepthEdges {
    public:
        // depth ve alpha: width x height, aynı satır sırası. alpha: 0-255.
        static void align(std::vector<float>& depth, int width, int height, const std::vector<unsigned char>& alpha);
    };

} // namespace Kinfer

#endif // KIVILCIM_INFERENCE_INFERENCE_DEPTHEDGES_H
