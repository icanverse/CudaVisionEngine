#ifndef KIVILCIM_NODEGRAPH_CODEGEN_MATERIALCODEGEN_H
#define KIVILCIM_NODEGRAPH_CODEGEN_MATERIALCODEGEN_H

#include "Graph/NodeGraph.h"

#include <cstdint>
#include <string>
#include <vector>

namespace Knode {

    // Bağlantısız bir girişin parametre tamponundaki yeri.
    struct ParameterSlot {
        int node = 0;
        int input = 0;
        int offset = 0;
        int count = 1;      // 1: sayı, 3: vektör / renk
    };

    struct GeneratedMaterial {
        std::string source;                     // NVRTC kaynağı (kütüphane ve çekirdekler dahil edilir)
        std::vector<ParameterSlot> parameters;
        int parameterCount = 0;                 // float sayısı
        std::uint64_t sourceHash = 0;           // önbellek anahtarı
    };

    // Grafiği CUDA'ya çevirir: düğümler topolojik sırayla, her çıkış bir yerel
    // değişken; bağlantısız girişler parametre tamponundan okunur (değer değişimi
    // yeniden derleme gerektirmez). Kaynak yalnızca yapıya bağlıdır.
    //
    // Prob: probe = probeId(düğüm, çıkış) verilince o çıkışın değeri döner
    // (düğüm önizlemeleri tek derlemeyle çizilir); -1 materyal çıkışıdır.
    class MaterialCodegen {
    public:
        [[nodiscard]] static GeneratedMaterial generate(const NodeGraph& graph);

        // Düğüm değerlerini tampona yazar (parameterCount uzunluğunda).
        static void fillParameters(const NodeGraph& graph, const GeneratedMaterial& material, std::vector<float>& out);

        [[nodiscard]] static int probeId(int node, int output) { return node * 8 + output; }

        static constexpr const char* LIBRARY_HEADER = "KnodeLibrary.cuh";
        static constexpr const char* KERNELS_HEADER = "KnodeKernels.cuh";
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_CODEGEN_MATERIALCODEGEN_H
