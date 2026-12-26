#pragma once
#include "Data/WorkspaceStateData.h"

namespace Kui {

    // Seçili katmanın / ayarın piksel maskesi: menü öğeleri (katman satırı, ayar satırı, Katmanlar menüsü) ve
    // Özellikler panelindeki düğmeler. İstekler Kdata::MaskRequest ile iletilir (Kui::MaskOperations uygular).
    class MaskMenu {
    public:
        static void items(Kdata::WorkspaceStateData& state);
        // Fırça maskeye boyarken Özellikler panelinin içeriği (boyut, sertlik, güç, göster / gizle, işlemler).
        static void brushPanel(Kdata::WorkspaceStateData& state);
    };

} // namespace Kui
