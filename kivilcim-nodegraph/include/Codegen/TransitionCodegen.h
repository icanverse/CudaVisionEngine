#ifndef KIVILCIM_NODEGRAPH_CODEGEN_TRANSITIONCODEGEN_H
#define KIVILCIM_NODEGRAPH_CODEGEN_TRANSITIONCODEGEN_H

#include "Codegen/MaterialCodegen.h"

#include <string>

namespace Knode {

    // Grafiği (bağlam: TRANSITION) sayfa geçişi çekirdeğine çevirir. Kaynak, GECIS eklentilerinin sözleşmesini
    // (KvTransition, KvParams) kullanır ve kendi başına derlenir. İlerleme 0'da eski, 1'de yeni sayfa aynen çizilir.
    class TransitionCodegen {
    public:
        static constexpr const char* ENTRY = "gecis";

        // Canlı önizleme: bütün değerler KvParams::tables'tan okunur (değer değişince derleme gerekmez),
        // values[0] probdur (-1: çıkış). fillParameters için MaterialCodegen'inki kullanılır.
        [[nodiscard]] static GeneratedMaterial preview(const NodeGraph& graph);

        // Paylaşılacak paket: değerler koda gömülür, dışarı açık sayılar geçişin ayarı olur.
        struct Package {
            std::string manifest;       // eklenti.kvlcm-eklenti
            std::string kernel;         // KERNEL_FILE
            std::string graph;          // GRAPH_FILE: editörde yeniden açmak için
        };
        static constexpr const char* KERNEL_FILE = "kernels/gecis.cu";
        static constexpr const char* GRAPH_FILE = "gecis.kvlcm-materyal";
        static constexpr int MAX_PARAMETERS = 32;

        // pluginId: ters alan adı biçiminde; publisher boş olabilir.
        [[nodiscard]] static Package package(const NodeGraph& graph, const std::string& pluginId, const std::string& publisher);

        // Grafikte yön düğümü var mı (kullanıcı yön seçebilir).
        [[nodiscard]] static bool directional(const NodeGraph& graph);
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_CODEGEN_TRANSITIONCODEGEN_H
