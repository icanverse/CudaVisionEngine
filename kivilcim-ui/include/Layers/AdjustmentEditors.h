#ifndef KIVILCIM_UI_LAYERS_ADJUSTMENTEDITORS_H
#define KIVILCIM_UI_LAYERS_ADJUSTMENTEDITORS_H

#include "Data/WorkspaceStateData.h"
#include "Render/AdjustmentRegistry.h"
#include "imgui.h"

namespace Kui {

    // Özellikler panelindeki ayar düzenleyicileri. Hangi düzenleyicinin çizileceği ayarın tanımından
    // (parametre türleri, gruplar, GORUNUM) gelir; yerleşik ve eklenti ayarları aynı yoldan geçer.
    class AdjustmentEditors {
    public:
        // Görüntünün (birleşimin) histogramı: üst üste binen kırmızı, yeşil, mavi.
        static void compositeHistogram(const Krender::ImageHistogram* histogram, const ImVec2& size);

        // Ayarın tüm parametreleri; değişiklikler doğrudan ayara yazılır.
        static void parameters(Kdata::WorkspaceStateData& state, Kdata::LayerAdjustment& adjustment,
                               const Krender::AdjustmentDefinition& definition);
    };

} // namespace Kui

#endif // KIVILCIM_UI_LAYERS_ADJUSTMENTEDITORS_H
