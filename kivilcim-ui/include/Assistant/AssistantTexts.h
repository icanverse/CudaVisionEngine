#ifndef KIVILCIM_UI_ASSISTANT_ASSISTANTTEXTS_H
#define KIVILCIM_UI_ASSISTANT_ASSISTANTTEXTS_H

#include "Assistant/FeatureCatalog.h"
#include "Assistant/WishPlanner.h"

#include <string>

namespace Kui::AssistantTexts {

    // Düğmede görünen öneri ya da seçenek: "Aydınlat", "Mavileri azalt". Yön bilinmiyorsa özelliğin adı.
    [[nodiscard]] std::string option(const Kassist::FeatureCatalog& catalog, const std::string& feature, int direction, const std::string& color);
    // "Mavi"
    [[nodiscard]] const char* colorName(const std::string& color);
    // Yapılanların özeti: "Görüntüyü aydınlattım, renkleri canlandırdım. Kırpma aracını açtım."
    [[nodiscard]] std::string summary(const Kassist::Plan& plan, const Kassist::FeatureCatalog& catalog);

} // namespace Kui::AssistantTexts

#endif // KIVILCIM_UI_ASSISTANT_ASSISTANTTEXTS_H
