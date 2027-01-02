#ifndef KIVILCIM_UI_TOOLS_NODEGRAPHEDITOR_H
#define KIVILCIM_UI_TOOLS_NODEGRAPHEDITOR_H

#include "imgui.h"

#include "Data/WorkspaceStateData.h"
#include "Graph/NodeGraph.h"
#include "Processing/MaterialPreviewImage.h"

#include <memory>
#include <set>
#include <string>
#include <vector>

namespace ax::NodeEditor { struct EditorContext; }

namespace Kui {

    class AdjustmentPipeline;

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
    // katmanı ister (seçim maske olur) ve editör o katmana bağlanır. Bağlıyken değişiklikler
    // katmana canlı yazılır ("Canlı" kapalıysa düğmeyle). Değerin yanındaki "+" düğmesi, onu
    // katmanın Özellikler panelinde ayarlanabilir yapar. Geri alma: grafik metninin anlık
    // görüntüleri (Ctrl+Z / Ctrl+Y).
    //
    // Geçiş kipi (grafiğin bağlamı TRANSITION): aynı tuvalde sayfa geçişi üretilir. Önizleme iki sayfa
    // arasında oynar, altta hazır geçişler durur. "Geçiş olarak kaydet" grafiği kullanıcı eklentisi olarak
    // kurar: geçiş listesinde görünür, eklenti gibi paylaşılabilir.
    class NodeGraphEditor {
    public:
        // Editörde yapılan geçişlerin eklenti kimliği bununla başlar (paketinde düzenlenebilir grafik vardır).
        static constexpr const char* USER_TRANSITION_PREFIX = "kullanici.gecis_";

        NodeGraphEditor();
        ~NodeGraphEditor();
        NodeGraphEditor(const NodeGraphEditor&) = delete;
        NodeGraphEditor& operator=(const NodeGraphEditor&) = delete;

        void render(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline, ImGuiID viewportId = 0);

        // GL / CUDA kaynakları bağlam kapanmadan bırakılır (MainUI yıkıcısı).
        void release();

    private:
        struct Gpu;
        enum class PendingAction { NONE, NEW, OPEN, CLOSE, LAYER, MATERIAL, TRANSITION };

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
        bool liveApply = true;             // bağlı katmana her değişiklik hemen yazılır
        bool awaitingLayer = false;        // "Katman olarak uygula" isteğinin sonucu bekleniyor
        MaterialPreviewImage previewImage; // önizleme: kullanıcının görseli

        // Geri alma: her adım .kvlcm-materyal metni; historyText şimdiki hal.
        std::vector<std::string> undoStack;
        std::vector<std::string> redoStack;
        std::string historyText;
        void trackHistory();
        void stepHistory(bool forward);
        [[nodiscard]] bool hasUnsavedChanges(const Kdata::WorkspaceStateData& state) const;
        void applyToLayer(Kdata::Layer& layer, const std::string& text);

        // Geçiş kipi
        struct Template {
            std::string name;
            std::string text;              // .kvlcm-materyal
            std::string file;              // uzantısız dosya adı: "02_yanma"
        };
        std::vector<Template> templates;   // resources/gecis_grafikleri
        bool templatesLoaded = false;
        std::string transitionPluginId;    // kurulu hali (boş: henüz kaydedilmedi)
        std::optional<Kdata::NodeGraphContext::TransitionWish> requestedWish;   // açılacak yeni geçişin tarifi
        std::string requestedPluginId;     // açılması istenen geçiş (PendingAction::TRANSITION)
        bool transitionPlaying = true;
        float transitionProgress = 0.0f;
        float transitionClock = 0.0f;      // oynatma: süre + sonda bekleme
        int transitionDirection = 1;
        bool messageIsError = true;
        [[nodiscard]] bool transitionMode() const { return graph.context == Knode::GraphContext::TRANSITION; }
        void loadTemplates();
        void newTransition();
        void openTransition(const std::string& pluginId);
        void openWish(const Kdata::NodeGraphContext::TransitionWish& wish);
        void applyTransitionGraph(Knode::NodeGraph next);   // geri alınabilir: önceki grafik geçmişe girer
        bool saveTransition();
        void updateTransition(const Kdata::WorkspaceStateData& state, float deltaTime);
        void captureTransitionPages(const Kdata::WorkspaceStateData& state);
        void renderTransitionPanel();
        void renderTemplates();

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
