#ifndef KIVILCIM_UI_TOOLS_LIGHTINGEDITOR_H
#define KIVILCIM_UI_TOOLS_LIGHTINGEDITOR_H

#include "imgui.h"

#include "Data/WorkspaceStateData.h"
#include "Transform/CanvasTransform.h"

namespace Kui {

    class LayerStack;

    // Sanal Işık editörü (Araçlar › Oluştur › Sanal ışık; ışık katmanına çift tık).
    //
    // Işık katmanını yerinde, canlı düzenler: sonuç çalışma alanının birleşik
    // görüntüsünde anında görünür ve editörün tuvalinde ışık tutamaklarıyla
    // gösterilir. Yeni açılışta seçili (yoksa ilk) fiziksel katmana bağlı bir ışık
    // katmanı oluşturulur. "Vazgeç" katmanı açılıştaki haline döndürür (yeni
    // katmanı siler); "Tamam" değişiklikleri bırakır (geçmişte tek adım).
    class LightingEditor {
    public:
        void render(Kdata::WorkspaceStateData& state, LayerStack& layerStack, ImGuiID viewportId = 0);

    private:
        bool isOpen = false;
        bool isNewLayer = false;
        int editingLayerId = -1;
        int selectedLight = -1;
        int draggingHandle = -1;           // 0 konum, 1 spot hedefi, 2 güneş yönü
        Kdata::Layer initialLayer;         // vazgeçince geri yüklenir

        bool open(Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        void close(Kdata::WorkspaceStateData& state);
        void cancel(Kdata::WorkspaceStateData& state, LayerStack& layerStack);

        Kdata::Layer* editingLayer(Kdata::WorkspaceStateData& state) const;
        void renderCanvas(Kdata::WorkspaceStateData& state, Kdata::Layer& layer);
        void renderSidePanel(Kdata::WorkspaceStateData& state, LayerStack& layerStack, Kdata::Layer& layer);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_LIGHTINGEDITOR_H
