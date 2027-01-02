#ifndef KIVILCIM_INFERENCE_INFERENCE_SCENEDEPTH_H
#define KIVILCIM_INFERENCE_INFERENCE_SCENEDEPTH_H

#include "Inference/ModelSession.h"

#include <string>
#include <vector>

namespace Kinfer {

    // Tek görüntüden derinlik (Depth Anything V2) için giriş / çıkış. Model göreli derinlik verir; 0-1'e yayılır.
    class SceneDepth {
    public:
        static constexpr int FINE_SIDE = 770;       // modele giren görüntünün kısa kenarı; 14'ün katı olmalı
        static constexpr int COARSE_SIDE = 518;     // belleği az kartlar ve işlemci

        // rgb: width x height x 3, 0-1; satır 0 alt kenar. depth: aynı boyut ve satır sırası, 1 yakın, 0 uzak.
        static bool run(ModelSession& session, const std::vector<float>& rgb, int width, int height, int shortSide,
                        std::vector<float>& depth, std::string& error);
        // Görüntünün ortasında duran nesnenin derinliği (uzak arka plan sayılmaz): bulanıklığın ilk odağı.
        [[nodiscard]] static float centerFocus(const std::vector<float>& depth, int width, int height);
    };

} // namespace Kinfer

#endif // KIVILCIM_INFERENCE_INFERENCE_SCENEDEPTH_H
