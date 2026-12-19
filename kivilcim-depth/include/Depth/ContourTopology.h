#ifndef KIVILCIM_DEPTH_DEPTH_CONTOURTOPOLOGY_H
#define KIVILCIM_DEPTH_DEPTH_CONTOURTOPOLOGY_H

#include "Depth/DepthShapes.h"

#include <vector>

namespace Kdepth {

    // İzohips topolojisi yardımcıları.
    //
    // Kural: eş derinlik hatları birbirini kesemez; iç hat dış hattın dışına
    // çıkamaz, onu iter. Bu kural geometrik itmeyle değil, hatların tek bir
    // sürekli derinlik alanının eş seviye çizgileri olmasıyla sağlanır
    // (DepthLayerDocument::applyContourEdit): düzenlenen hatla çakışan hatlar
    // kısıt olmaktan çıkarılır, derinlik yeniden üretilir ve bu hatlar yeni
    // derinlikten aynı seviyede yeniden çıkarılır. Sürekli bir alanın eş seviye
    // çizgileri kesişemez.
    class ContourTopology {
    public:
        // contours[index] ile kesişen ya da ona margin'den fazla yaklaşan (farklı seviyeli) hatlar.
        [[nodiscard]] static std::vector<int> findConflicts(const std::vector<IsoContour>& contours,
                                                            int index, float margin);

        [[nodiscard]] static bool intersects(const IsoContour& first, const IsoContour& second);

        // from hattının noktalarının to hattına ortalama uzaklığı (eşleştirme için).
        [[nodiscard]] static float averageDistance(const IsoContour& from, const IsoContour& to);
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_CONTOURTOPOLOGY_H
