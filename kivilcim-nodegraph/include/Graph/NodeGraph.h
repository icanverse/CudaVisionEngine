#ifndef KIVILCIM_NODEGRAPH_GRAPH_NODEGRAPH_H
#define KIVILCIM_NODEGRAPH_GRAPH_NODEGRAPH_H

#include "Catalog/NodeCatalog.h"
#include "Graph/NodeTypes.h"

#include <cstdint>
#include <string>
#include <vector>

namespace Knode {

    struct Node {
        int id = 0;
        std::string type;                 // NodeDefinition::id
        float x = 0.0f;                   // tuval konumu
        float y = 0.0f;
        std::vector<NodeValue> values;    // her girişin bağlantısız değeri

        [[nodiscard]] const NodeDefinition* definition() const { return NodeCatalog::find(type); }
    };

    // Grafiğin dışına açılan giriş: materyal katmanının ayarlarında düzenlenir
    // (aynı materyal farklı katmanlarda farklı değerle kullanılır).
    struct ExposedInput {
        int node = 0;
        int input = 0;
        // Özellikler panelindeki adı ve aralığı (boş ad: düğüm · giriş; aralık yoksa girişinki).
        std::string label;
        float minimum = 0.0f;
        float maximum = 0.0f;

        bool operator==(const ExposedInput&) const = default;
    };

    // Bir çıkıştan bir girişe. Bir girişe en çok bir bağlantı girer.
    struct NodeLink {
        int fromNode = 0;
        int fromPort = 0;                 // çıkış indeksi
        int toNode = 0;
        int toPort = 0;                   // giriş indeksi

        bool operator==(const NodeLink&) const = default;
    };

    // Materyal grafiği: düğümler, bağlantılar ve hedef bağlam. Bağlantılar türce
    // uyumlu ve çevrimsizdir (connect denetler). Tek materyal çıkışı vardır;
    // yeni grafik onunla başlar.
    class NodeGraph {
    public:
        NodeGraph();

        std::string name;
        GraphContext context = GraphContext::SURFACE;
        float duration = 1.0f;            // TRANSITION: önerilen süre (saniye)

        [[nodiscard]] const std::vector<Node>& nodes() const { return nodeList; }
        [[nodiscard]] const std::vector<NodeLink>& links() const { return linkList; }

        // Bilinmeyen tür: nullptr. Çıkış düğümü ikinci kez eklenmez (var olanı döner).
        Node* addNode(const std::string& type, float x, float y);
        // Dosyadan okurken: verilen kimlikle (çakışırsa nullptr).
        Node* addNodeWithId(int id, const std::string& type, float x, float y);
        bool removeNode(int id);                       // çıkış düğümü silinmez
        // Çıkış düğümüne kimlik ve konum verir (dosyadan okurken; bağlantısızken).
        bool replaceOutput(int id, float x, float y);
        [[nodiscard]] Node* find(int id);
        [[nodiscard]] const Node* find(int id) const;
        [[nodiscard]] const Node* outputNode() const;

        // Girişteki eski bağlantının yerine geçer. Hata: false + Türkçe mesaj.
        bool connect(int fromNode, int fromPort, int toNode, int toPort, std::string* error = nullptr);
        bool disconnect(int toNode, int toPort);
        [[nodiscard]] const NodeLink* linkInto(int toNode, int toPort) const;

        bool setValue(int node, int input, const NodeValue& value);

        // Dışarı açık girişler (sırası arayüzdeki sıradır). Bağlı giriş de açık kalabilir:
        // bağlıyken değeri kullanılmaz.
        [[nodiscard]] const std::vector<ExposedInput>& exposed() const { return exposedList; }
        [[nodiscard]] bool isExposed(int node, int input) const;
        bool setExposed(int node, int input, bool exposed);
        [[nodiscard]] const ExposedInput* exposedInput(int node, int input) const;   // açık değilse nullptr
        bool describeExposed(int node, int input, const std::string& label, float minimum, float maximum);

        // Kaynakları önce gelecek sırada düğüm kimlikleri (çevrim olamaz).
        [[nodiscard]] std::vector<int> topologicalOrder() const;

        // Yapının özeti: düğüm türleri, kimlikler ve bağlantılar. Değerler, bağlam
        // ve konumlar girmez (değer değişince yeniden derleme gerekmez).
        [[nodiscard]] std::uint64_t structureHash() const;

        [[nodiscard]] int nextNodeId() const { return nextId; }

    private:
        std::vector<Node> nodeList;
        std::vector<NodeLink> linkList;
        std::vector<ExposedInput> exposedList;
        int nextId = 1;

        [[nodiscard]] bool reaches(int from, int target) const;   // from'dan target'a yol var mı (bağlantı yönünde)
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_GRAPH_NODEGRAPH_H
