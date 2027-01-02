#ifndef KIVILCIM_NODEGRAPH_GRAPH_NODETYPES_H
#define KIVILCIM_NODEGRAPH_GRAPH_NODETYPES_H

namespace Knode {

    // Arayüz ve katalog adlarının dili.
    enum class Language { TURKISH = 0, ENGLISH = 1 };

    // Bağlantı türleri. VECTOR ve COLOR aynı veridir (float3); renk yalnızca
    // arayüzde renk seçici gösterir, birbirine bağlanabilirler. NUMBER, float3
    // bekleyen girişe bağlanınca üç bileşene kopyalanır; tersi yapılamaz.
    enum class PortType { NUMBER = 0, VECTOR = 1, COLOR = 2 };

    [[nodiscard]] inline int componentCount(PortType type) { return type == PortType::NUMBER ? 1 : 3; }

    [[nodiscard]] inline bool canConnect(PortType from, PortType to) {
        if (from == to) return true;
        if (to != PortType::NUMBER && from == PortType::NUMBER) return true;          // sayı → vektör / renk
        return from != PortType::NUMBER && to != PortType::NUMBER;                     // vektör ↔ renk
    }

    [[nodiscard]] inline const char* typeName(PortType type, Language language) {
        switch (type) {
            case PortType::NUMBER: return language == Language::ENGLISH ? "number" : "sayı";
            case PortType::VECTOR: return language == Language::ENGLISH ? "vector" : "vektör";
            default:               return language == Language::ENGLISH ? "color" : "renk";
        }
    }

    // Grafiğin çalıştığı yer. Bütün düğümler her bağlamda derlenir; bağlamda
    // anlamı olmayan girdi düğümü varsayılan değer verir (editör uyarır).
    // TRANSITION: sayfa geçişi; çıkışın opaklığı düz solmanın üstüne biner.
    enum class GraphContext { SURFACE = 0, IMAGE = 1, BACKGROUND = 2, TRANSITION = 3 };

    // Bit maskesi: hangi bağlamlarda anlamlı
    enum ContextMask : unsigned {
        IN_SURFACE = 1u << 0,
        IN_IMAGE = 1u << 1,
        IN_BACKGROUND = 1u << 2,
        IN_TRANSITION = 1u << 3,
        IN_ALL = IN_SURFACE | IN_IMAGE | IN_BACKGROUND | IN_TRANSITION
    };

    [[nodiscard]] inline unsigned contextBit(GraphContext context) { return 1u << static_cast<unsigned>(context); }

    // Bir girişin bağlantısızken kullandığı değer (sayıda yalnızca x).
    struct NodeValue {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;

        bool operator==(const NodeValue&) const = default;
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_GRAPH_NODETYPES_H
