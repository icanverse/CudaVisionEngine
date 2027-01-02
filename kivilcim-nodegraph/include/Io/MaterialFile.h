#ifndef KIVILCIM_NODEGRAPH_IO_MATERIALFILE_H
#define KIVILCIM_NODEGRAPH_IO_MATERIALFILE_H

#include "Graph/NodeGraph.h"

#include <string>
#include <vector>

namespace Knode {

    // .kvlcm-materyal: diğer .kvlcm dosyaları gibi satır tabanlı metin.
    //
    //   # yorum
    //   MATERIAL 1
    //   NAME Kristal kalkan
    //   CONTEXT yuzey                         (yuzey | gorsel | arayuz | gecis)
    //   DURATION 1.2                          (yalnızca gecis: önerilen süre, saniye)
    //   NODE 3 tronIzgara 120 80              (kimlik, tür, tuval x y)
    //   VALUE 3 boyut 0.5                     (sayı)
    //   VALUE 5 renk 0.1 0.9 1.0              (vektör / renk)
    //   LINK 1 konum 3 konum                  (kaynak düğüm, çıkış, hedef düğüm, giriş)
    //   EXPOSE 7 b                            (dışarı açık giriş: katman ayarlarında görünür)
    //   EXPOSE 3 olcek 1 40 Damar boyutu      (isteğe bağlı: en az, en çok ve paneldeki ad)
    //
    // Tür ve port adları Türkçe karaktersizdir (NodeCatalog kimlikleri). Varsayılan
    // değerdeki girişler yazılmaz. Bilinmeyen satırlar uyarı olarak atlanır.
    class MaterialFile {
    public:
        static constexpr const char* EXTENSION = ".kvlcm-materyal";
        static constexpr int VERSION = 1;

        [[nodiscard]] static std::string write(const NodeGraph& graph);
        // Hata: false + errors. Uyarılar (atlanan satırlar) da errors'a eklenir.
        static bool read(const std::string& text, NodeGraph& graph, std::vector<std::string>& errors);

        static bool save(const NodeGraph& graph, const std::string& pathUtf8, std::string& error);
        static bool load(const std::string& pathUtf8, NodeGraph& graph, std::vector<std::string>& errors);

        [[nodiscard]] static const char* contextId(GraphContext context);
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_IO_MATERIALFILE_H
