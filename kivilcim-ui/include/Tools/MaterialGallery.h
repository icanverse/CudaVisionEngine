#ifndef KIVILCIM_UI_TOOLS_MATERIALGALLERY_H
#define KIVILCIM_UI_TOOLS_MATERIALGALLERY_H

#include "Data/WorkspaceStateData.h"
#include "Graph/NodeGraph.h"
#include "Processing/MaterialPreviewImage.h"
#include "imgui.h"

#include <memory>
#include <string>
#include <vector>

class CudaDynamicTexture;
namespace Knode { class MaterialCompiler; struct GeneratedMaterial; }

namespace Kui {

    class AdjustmentPipeline;
    class LayerStack;

    // Materyal galerisi (Araçlar › Oluştur › Materyal...).
    //
    // Hazır materyaller (resources/materyaller) ve kullanıcının kaydettikleri
    // (Belgeler/KivilcimProjects/Materyaller) kendi görselinde çizilmiş küçük resimlerle
    // listelenir. Tıklanan materyal hemen katman olarak uygulanır; başka birine tıklamak
    // aynı katmanın materyalini değiştirir. "Vazgeç" açılıştaki hale döner. Küçük resimler
    // tek derleyiciyle sırayla hazırlanır (arka planda NVRTC); derlenen saklanır.
    class MaterialGallery {
    public:
        MaterialGallery();
        ~MaterialGallery();
        MaterialGallery(const MaterialGallery&) = delete;
        MaterialGallery& operator=(const MaterialGallery&) = delete;

        void render(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline, LayerStack& layerStack, ImGuiID viewportId);

        // GL / CUDA kaynakları bağlam kapanmadan bırakılır.
        void release();

    private:
        struct Item;

        std::vector<std::unique_ptr<Item>> items;
        std::unique_ptr<Knode::MaterialCompiler> compiler;
        MaterialPreviewImage preview;
        std::size_t nextThumbnail = 0;

        bool isOpen = false;
        int targetLayerId = -1;                        // materyali değiştirilen katman (-1: henüz yok)
        bool createdHere = false;                      // katmanı bu pencere ekledi: "Vazgeç" siler
        bool awaitingLayer = false;
        std::string appliedPath;                       // seçili kart
        std::string pendingPath;                       // katman eklenince seçilecek kart
        std::string originalName;                      // var olan katman: "Vazgeç" için
        Kdata::MaterialLayerSettings originalSettings;
        std::string errorText;

        void open(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline);
        void close(Kdata::WorkspaceStateData& state);
        void cancel(Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        void loadItems();
        void addItem(const std::string& path, bool own);
        void updateThumbnails();
        void receiveLayer(Kdata::WorkspaceStateData& state);
        void apply(Kdata::WorkspaceStateData& state, const Item& item);
        void openFile(Kdata::WorkspaceStateData& state);
        void renderGrid(Kdata::WorkspaceStateData& state, bool own);
        [[nodiscard]] Kdata::Layer* targetLayer(Kdata::WorkspaceStateData& state) const;
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_MATERIALGALLERY_H
