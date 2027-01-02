#pragma once
#include "Render/ImageAnalysis.h"

#include <string>

namespace Kdata {

    // Kuş yardımcı (Kui::AssistantPanel) ile MainUI arasındaki istekler. Projeye kaydedilmez.
    struct AssistantData {
        bool openRequested = false;         // Araçlar › Kuşa sor
        std::string askRequest;             // panele yazılmış gibi sorulacak cümle (komut araması)
        std::string featureRequest;         // doğrudan istenen özellik: ozellikler.kvlcm-kus kimliği
        bool focused = false;               // panel odakta: Esc paneli kapatır, seçimi kaldırmaz
        // Seçili katmanın ölçümü: panel ister, MainUI sıradaki karede çizimden sonra yanıtlar.
        bool measureRequested = false;
        bool measured = false;
        Krender::ImageAnalysis analysis;    // valid değilse ölçülemedi
    };

}
