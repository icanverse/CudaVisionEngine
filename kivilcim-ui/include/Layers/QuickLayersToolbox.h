#pragma once

#include "AssetsManager/IconManager.h"
#include "Data/WorkspaceStateData.h" // YENİ: Tek Gerçek Kaynak

#include <string>
#include <vector>

// Katmanlar paneli: sağda, özellikler panelinin altında durur.
// Yapısal işlemler (ekle, çoğalt, sil, taşı) LAYER_* eylemi olarak ateşlenir ve
// Kui::LayerStack tarafından işlenir; görünürlük, kilit, ad, opaklık ve karışım
// modu doğrudan katman verisinde değişir.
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

    std::vector<Tool> availableTools;

    int renamingLayerId = -1;
    bool focusRenameField = false;
    char renameBuffer[128] = {};
};
