#ifndef KIVILCIM_UI_PROCESSING_MAGNETICLASSOPIPELINE_H
#define KIVILCIM_UI_PROCESSING_MAGNETICLASSOPIPELINE_H

#include "Data/WorkspaceStateData.h"
#include "Roi/LiveWire.h"

namespace Kui {

    class AdjustmentPipeline;

    // Manyetik kement: oturum başında ayarlanmış görüntüden kenar maliyeti haritası
    // üretilir (vision: edgeCostMap, ≤ MAX_COST_SIDE) ve CPU'ya alınır; imleç her yeni
    // hücreye geçtiğinde son çapadan imlece en ucuz yol (Kutil::LiveWire) önizlenir.
    // Kapatınca yol sadeleştirilip seçime normalize şekil olarak işlenir.
    class MagneticLassoPipeline {
    public:
        static constexpr int MAX_COST_SIDE = 1024;
        static constexpr float SIMPLIFY_TOLERANCE = 0.6f;   // maliyet haritası pikseli

        void update(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& adjustments);
        void reset();

    private:
        Kutil::LiveWire liveWire;
        int previewFromIndex = -1;       // önizlemenin hesaplandığı çapa
        int previewCellX = -1;           // önizlemenin hesaplandığı imleç hücresi
        int previewCellY = -1;

        bool buildCostMap(const AdjustmentPipeline& adjustments);
        std::vector<Kutil::RoiPoint> route(const Kutil::RoiPoint& from, const Kutil::RoiPoint& to) const;
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_MAGNETICLASSOPIPELINE_H
