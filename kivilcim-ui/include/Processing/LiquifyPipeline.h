#ifndef KIVILCIM_UI_PROCESSING_LIQUIFYPIPELINE_H
#define KIVILCIM_UI_PROCESSING_LIQUIFYPIPELINE_H

#include "Data/WorkspaceStateData.h"
#include "Processing/LayerStack.h"
#include "Transform/WarpField.h"

#include <vector>

namespace Kui {

    class SelectionPipeline;

    // Sıvılaştırma aracının vuruşunu (Kdata::CanvasStroke) seçili katmanın kayma alanına (Kdata::Layer::liquify) işler.
    // Pikseller değişmez; görüntüyü AdjustmentPipeline üretir. Her vuruş bir geri alma adımıdır.
    class LiquifyPipeline {
    public:
        // Vuruş bu aracınsa işler, girdiyi tüketir ve true döner.
        bool update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const SelectionPipeline& selection, int projectWidth);
        void cancel() { layerId = -1; }

        // Arka plan, piksel, metin ve şekil katmanı (degrade hariç), kilitsizse.
        [[nodiscard]] static bool canLiquify(const Kdata::LayerData& layers);
        // Seçili katmanın sıvılaştırmasını kaldırır.
        static void reset(Kdata::LayerData& layers);

    private:
        int layerId = -1;
        Kutil::WarpField field;                 // vuruş sürerken düzenlenen kopya
        Kutil::RoiPoint last;                   // tuval uzayında son nokta
        std::vector<unsigned char> limit;       // seçim maskesi (belge boyutu, satır 0 alt kenar); boş: her yer
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_LIQUIFYPIPELINE_H
