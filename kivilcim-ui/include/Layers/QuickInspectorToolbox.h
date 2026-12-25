#pragma once
#include "Data/WorkspaceStateData.h"
#include "Graph/NodeGraph.h"

#include <cstdint>
#include <string>

// Özellikler paneli: sağ üstte, katmanlar panelinin üstünde durur.
// Sağ araç panelinden seçilen ayarın kaydırıcılarını, ayar seçili değilse
// aktif tuval aracının açıklamasını gösterir. Seçili katman materyal katmanıysa
// materyalin ayarlarını (izdüşüm, ölçek, dışarı açık değerler) gösterir.
class QuickInspectorToolbox {
public:
    QuickInspectorToolbox();
    ~QuickInspectorToolbox();

    // Diğer panellerde olduğu gibi state üzerinden beslenecek
    void render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight);

    // Layer paneli ile aynı genişliği kullanır
    static float getPanelWidth() { return 400.0f; }
    static float getPanelHeight() { return 480.0f; }
    static float getPanelTop();

private:
    void renderAdjustment(Kdata::WorkspaceStateData* state);
    void renderCanvasTool(Kdata::WorkspaceStateData* state);
    void renderDepthLayer(Kdata::WorkspaceStateData* state, const Kdata::Layer& layer);
    void renderMaterialLayer(Kdata::WorkspaceStateData* state, Kdata::Layer& layer);

    // Materyal katmanının grafiği (dışarı açık girişlerin listesi için; metin değişince yeniden okunur).
    int materialLayerId = -1;
    std::uint64_t materialTextHash = 0;
    bool materialParsed = false;
    Knode::NodeGraph materialGraph;
    // Bağlı dosya kopyadan farklı mı (yaklaşık saniyede bir bakılır).
    double fileCheckTime = -10.0;
    std::string fileText;
};
