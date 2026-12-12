#ifndef CUDAVISIONENGINE_QUICKTOOLBAR_H
#define CUDAVISIONENGINE_QUICKTOOLBAR_H

#include "Data/WorkspaceStateData.h"

// Sol Araç Paneli: tuval araçlarının dikey listesi.
class QuickLeftToolbox {
public:
    QuickLeftToolbox() = default;
    ~QuickLeftToolbox() = default;

    // Render fonksiyonu sadece state referansı alarak çalışır
    void render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight);

    // Tuvalin sol boşluğu bu genişliğe göre hesaplanır.
    static float getPanelWidth(float iconSide);

    // Bağlam barıyla birlikte seçilen alt araçlar (ör. silgi) sol paneldeki
    // ana aracı seçili gösterir.
    static bool isToolActive(Kdata::CanvasTool tool, Kdata::CanvasTool activeTool);
};

#endif //CUDAVISIONENGINE_QUICKTOOLBAR_H
