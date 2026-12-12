#pragma once
#include "Data/WorkspaceStateData.h"

// Özellikler paneli: sağ üstte, katmanlar panelinin üstünde durur.
// Sağ araç panelinden seçilen ayarın kaydırıcılarını, ayar seçili değilse
// aktif tuval aracının açıklamasını gösterir.
class QuickInspectorToolbox {
public:
    QuickInspectorToolbox();
    ~QuickInspectorToolbox();

    // Diğer panellerde olduğu gibi state üzerinden beslenecek
    void render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight);

    // Layer paneli ile aynı genişliği kullanır
    static float getPanelWidth() { return 400.0f; }
    static float getPanelHeight() { return 375.0f; }
    static float getPanelTop();

private:
    void renderAdjustment(Kdata::WorkspaceStateData* state);
    void renderCanvasTool(Kdata::WorkspaceStateData* state);
};
