#pragma once

#include "AssetsManager/IconManager.h"
#include "Data/LayerTree.h"
#include "imgui.h"
#include "Data/WorkspaceStateData.h" // YENİ: Tek Gerçek Kaynak

#include <string>
#include <vector>

// Katmanlar paneli: sağda, özellikler panelinin altında durur.
// Yapısal işlemler (ekle, çoğalt, sil, taşı) LAYER_* eylemi olarak ateşlenir ve
// Kui::LayerStack tarafından işlenir; görünürlük, kilit, ad, opaklık ve karışım
// modu doğrudan katman verisinde değişir. Satırlar sürüklenerek taşınır ve gruba
// bırakılır; ağaç kuralları Kdata::LayerTree'dedir.
class QuickLayersToolbox {
public:
    QuickLayersToolbox();
    ~QuickLayersToolbox();

    // YENİ: Doğrudan state'i alır.
    void render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight);

    static float getPanelWidth() { return 400.0f; }
    static float getPanelTop();

private:
    struct Tool {
        Kdata::InstantAction actionId; // Kdata mimarisindeki InstantAction'ı kullanıyoruz
        std::string name;
        Icon icon;
        std::string tooltip;
    };

    void renderToolbar(Kdata::WorkspaceStateData* state, float iconSide);
    void renderLayerList(Kdata::WorkspaceStateData* state, float listHeight);
    void renderLayerRow(Kdata::WorkspaceStateData* state, int layerIndex);
    void renderAdjustmentRow(Kdata::WorkspaceStateData* state, int layerIndex, int adjustmentIndex);
    void renderLayerProperties(Kdata::WorkspaceStateData* state);
    void beginRename(const Kdata::Layer& layer);
    // Satırı taşıma kaynağı ve hedefi yapar (son çizilen öğe satırın tıklama alanı olmalı).
    void handleRowDrag(Kdata::WorkspaceStateData* state, int layerIndex, const ImVec2& rowMin, const ImVec2& rowMax);
    // Maske rozeti: tıklanınca maske düzenlenir, Shift ile açılıp kapanır. Çizildiyse true.
    static bool maskBadge(Kdata::WorkspaceStateData* state, int layerIndex, int adjustmentIndex, const ImVec2& min, float side);

    std::vector<Tool> availableTools;

    // Bırakılan taşıma, liste çizildikten sonra uygulanır.
    int droppedLayerId = -1;
    Kdata::LayerTree::Target dropTarget;

    int renamingLayerId = -1;
    bool focusRenameField = false;
    char renameBuffer[128] = {};
};
