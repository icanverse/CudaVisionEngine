#ifndef KIVILCIM_NODEGRAPH_CATALOG_NODECATALOG_H
#define KIVILCIM_NODEGRAPH_CATALOG_NODECATALOG_H

#include "Graph/NodeTypes.h"

#include <string_view>
#include <vector>

namespace Knode {

    enum class NodeCategory { INPUT, CONSTANT, MATH, NOISE, PATTERN, LIGHT, EFFECT, OUTPUT };

    struct PortDefinition {
        const char* id;              // dosyadaki ad (Türkçe karaktersiz)
        const char* turkish;
        const char* english;
        PortType type;
        NodeValue defaultValue;      // bağlantısız giriş
        float minimum = 0.0f;        // kaydırıcı aralığı (min == max: sınırsız sürükleme)
        float maximum = 0.0f;
        const char* unlinked = nullptr;   // varsa bağlantısız giriş değeri değil bu ifadeyi alır (ör. pikselin UV'si)
    };

    // Bir düğüm türü. code: CUDA şablonu; {i0}, {i1} … girişlerin ifadesi,
    // {o0}, {o1} … çıkış değişkenleri (önceden bildirilir). Girdi düğümlerinde
    // yüzey "s", zaman "time" adıyla erişilir.
    struct NodeDefinition {
        const char* id;              // dosyadaki tür adı (Türkçe karaktersiz, camelCase)
        const char* turkish;
        const char* english;
        NodeCategory category;
        std::vector<PortDefinition> inputs;
        std::vector<PortDefinition> outputs;
        const char* code;
        unsigned contexts = IN_ALL;  // girdi düğümünün anlamlı olduğu bağlamlar
        const char* docTurkish = "";
        const char* docEnglish = "";

        [[nodiscard]] const char* name(Language language) const { return language == Language::ENGLISH ? english : turkish; }
        [[nodiscard]] const char* doc(Language language) const { return language == Language::ENGLISH ? docEnglish : docTurkish; }
        [[nodiscard]] int inputIndex(std::string_view port) const;
        [[nodiscard]] int outputIndex(std::string_view port) const;
    };

    // Materyal çıkışı düğümünün türü.
    inline constexpr const char* OUTPUT_NODE = "cikis";

    class NodeCatalog {
    public:
        [[nodiscard]] static const std::vector<NodeDefinition>& all();
        [[nodiscard]] static const NodeDefinition* find(std::string_view id);
        [[nodiscard]] static const char* categoryName(NodeCategory category, Language language);
    };

    [[nodiscard]] inline const char* portName(const PortDefinition& port, Language language) {
        return language == Language::ENGLISH ? port.english : port.turkish;
    }

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_CATALOG_NODECATALOG_H
