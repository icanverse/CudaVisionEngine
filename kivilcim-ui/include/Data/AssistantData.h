#pragma once
#include "Render/ImageAnalysis.h"

namespace Kdata {

    // Kuş yardımcı (Kui::AssistantPanel) ile MainUI arasındaki istekler. Projeye kaydedilmez.
    struct AssistantData {
        bool openRequested = false;         // Araçlar › Kuşa sor
        bool focused = false;               // panel odakta: Esc paneli kapatır, seçimi kaldırmaz
        // Seçili katmanın ölçümü: panel ister, MainUI sıradaki karede çizimden sonra yanıtlar.
        bool measureRequested = false;
        bool measured = false;
        Krender::ImageAnalysis analysis;    // valid değilse ölçülemedi
    };

}
