#ifndef KIVILCIM_NODEGRAPH_CODEGEN_TRANSITIONGENERATOR_H
#define KIVILCIM_NODEGRAPH_CODEGEN_TRANSITIONGENERATOR_H

#include "Graph/NodeGraph.h"

#include <cstdint>

namespace Knode {

    // Hazır başlangıç ve rastgele geçiş grafikleri. Hepsi başta eski, sonda yeni sayfayı tam gösterir.
    class TransitionGenerator {
    public:
        // En sade geçiş: yön boyunca yumuşak silme.
        [[nodiscard]] static NodeGraph starter();
        // Kurallı rastgele: bir açılma deseni, isteğe bağlı ikinci desen, bükülme ve ışıyan kenar. Aynı tohum aynı grafik.
        [[nodiscard]] static NodeGraph random(std::uint32_t seed);
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_CODEGEN_TRANSITIONGENERATOR_H
