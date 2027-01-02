#ifndef KIVILCIM_NODEGRAPH_SRC_CODEGEN_GRAPHBODY_H
#define KIVILCIM_NODEGRAPH_SRC_CODEGEN_GRAPHBODY_H

#include "Codegen/MaterialCodegen.h"

#include <functional>

namespace Knode {

    // Düğümlerin CUDA karşılığı; materyal ve geçiş çekirdeği aynı gövdeyi kullanır.
    struct GraphBody {
        std::string body;
        std::string probes;                     // switch (probe) dalları
        std::vector<ParameterSlot> parameters;
        int parameterCount = 0;

        // constants: bağlantısız girişin sabit ifadesi; boş dönerse parametre tamponundan okunur.
        static GraphBody generate(const NodeGraph& graph, const std::function<std::string(const Node&, int)>& constants = {});
        [[nodiscard]] static std::uint64_t hash(const std::string& text);
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_SRC_CODEGEN_GRAPHBODY_H
