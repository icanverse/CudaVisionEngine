#ifndef KIVILCIM_UI_TOOLS_NODEGRAPHEDITOR_H
#define KIVILCIM_UI_TOOLS_NODEGRAPHEDITOR_H

#include "imgui.h"

#include "Data/WorkspaceStateData.h"
#include "Graph/NodeGraph.h"

#include <memory>
#include <set>
#include <string>

namespace ax::NodeEditor { struct EditorContext; }

namespace Kui {

    // Materyal grafiği editörü (Araçlar › Materyal grafiği).
    //
    // Shader düğümleri (kivilcim-nodegraph) imgui-node-editor tuvalinde bağlanır:
    // solda düğüm kütüphanesi, ortada tuval, sağda canlı önizleme ve seçili
    // düğümün ayarları, altta derleme durumu. Grafik yapısı değişince materyal
    // arka planda NVRTC ile derlenir (o sırada son başarılı materyal gösterilir);
    // değer değişimi derleme gerektirmez. Her düğümün üstünde kendi çıktısının
    // küçük önizlemesi (prob) çizilir. Grafik .kvlcm-materyal dosyasına kaydedilir.
    //
    // Materyal katmanıyla: "Katman olarak uygula" grafiğin kopyasıyla yeni bir materyal
    // katmanı ister (seçim maske olur). Katmanın grafiği düzenlenirken (çift tık) editör
    // o katmana bağlıdır; "Katmana uygula" kopyayı günceller. Girişlerin sağ tık
    // menüsündeki "Dışarı aç", değeri katmanın Özellikler panelinde ayarlanabilir yapar.
    class NodeGraphEditor {
    public:
        NodeGraphEditor();
        ~NodeGraphEditor();
        NodeGraphEditor(const NodeGraphEditor&) = delete;
        NodeGraphEditor& operator=(const NodeGraphEditor&) = delete;

        void render(Kdata::WorkspaceStateData& state);

        // GL / CUDA kaynakları bağlam kapanmadan bırakılır (MainUI yıkıcısı).
        void release();

    private:
        struct Gpu;
        enum class PendingAction { NONE, NEW, OPEN, CLOSE, LAYER };

        std::unique_ptr<Gpu> gpu;
        ax::NodeEditor::EditorContext* editor = nullptr;

        Knode::NodeGraph graph;
        std::string filePath;              // UTF-8; boş: kaydedilmemiş
        bool dirty = false;
        bool isOpen = false;
        int linkedLayerId = -1;            // düzenlenen materyal katmanı (-1: bağımsız)
        int pendingLayerId = -1;           // açılması istenen katman grafiği (PendingAction::LAYER)
        std::set<int> placedNodes;         // tuvalde konumu verilmiş düğümler
        int fitCountdown = 2;              // >0: o kadar kare sonra tümünü sığdır (boyutlar ilk karede belli değil)

        int selectedNode = -1;
        char librarySearch[64] = {};
        char popupSearch[64] = {};
        ImVec2 popupCanvasPosition;
        std::string pendingAddType;        // kütüphaneden: tuvalin ortasına eklenecek
        int libraryAdds = 0;
        int previewShape = 0;
        bool animate = true;
        float time = 0.0f;
        std::string message;               // son dosya / çalışma hatası
        PendingAction pendingAction = PendingAction::NONE;

        void newGraph();
        void openGraph();
        bool saveGraph(bool saveAs);
        void requestAction(PendingAction action, Kdata::WorkspaceStateData& state);
        void performAction(PendingAction action, Kdata::WorkspaceStateData& state);

        void updateMaterial(float deltaTime);
        void renderHeader(Kdata::WorkspaceStateData& state);
        void renderLibrary();
        void renderCanvas();
        void renderNode(const Knode::Node& node);
        void renderSidePanel();
        void renderInspector(Knode::Node& node);
        void renderMaterialSettings();
        void renderStatus();
        void renderUnsavedPopup(Kdata::WorkspaceStateData& state);
        void renderLayerButton(Kdata::WorkspaceStateData& state);
        void openLayerGraph(Kdata::WorkspaceStateData& state, int layerId);
        bool addNodeMenu(const char* filter, ImVec2 canvasPosition);   // eklendiyse true
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_NODEGRAPHEDITOR_H
