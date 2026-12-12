#pragma once

#include "Data/WorkspaceStateData.h"

// Sağ Araç Paneli: ayar araçlarının dikey listesi. Seçilen ayarın
// kaydırıcıları özellikler panelinde (QuickInspectorToolbox) açılır.
class QuickRightToolbox {
public:
    QuickRightToolbox() = default;
    ~QuickRightToolbox() = default;

    // displayWidth: panelin sağ kenarının hizalanacağı genişlik
    void render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight);

    static float getPanelWidth(float iconSide);
};
