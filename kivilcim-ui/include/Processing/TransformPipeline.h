#ifndef KIVILCIM_UI_PROCESSING_TRANSFORMPIPELINE_H
#define KIVILCIM_UI_PROCESSING_TRANSFORMPIPELINE_H

#include "Data/WorkspaceStateData.h"
#include "Processing/LayerStack.h"
#include "Transform/LayerResampler.h"

namespace Kui {

    // Dönüştürme aracının GPU tarafı: seçili katmanın içerik kutusunu ölçer (Kdata::TransformEditData) ve
    // "Piksellere işle" isteğini uygular. Dönüşümün kendisi birleştirmede yapılır (AdjustmentPipeline).
    class TransformPipeline {
    public:
        // Araç açıkken her karede; katman, içerik ya da grup üyeleri değişmedikçe yeniden ölçülmez.
        void update(Kdata::WorkspaceStateData& state, LayerStack& layerStack);

        // Tuval uzayındaki seçimin katmanın kendi piksellerindeki hali. Dönüşüm yoksa maskenin kendisi döner;
        // değilse scratch doldurulur. mask nullptr ise nullptr.
        const unsigned char* maskForLayer(const unsigned char* canvasMask, const Kdata::LayerData& layers, int index,
                                          const LayerStack& layerStack, LayerStack::PixelBuffer& scratch);

        // Katmanın dönüşümünü bütün maskelerine işler (dönüşümü sıfırlamaz).
        void bakeMasks(Kdata::Layer& layer, LayerStack& layerStack);

        // Belgenin genişlik / yükseklik oranı.
        static float aspectOf(const LayerStack& layerStack);

        void release();

    private:
        Kutil::LayerResampler resampler;
        int measuredLayer = -1;
        unsigned long long measuredRevision = ~0ULL;
        std::uint64_t measuredMembers = 0;

        void measure(Kdata::WorkspaceStateData& state, const LayerStack& layerStack, int index);
        // Piksel katmanının (ve maskesinin) dönüşümünü piksellere işler, dönüşümü sıfırlar.
        bool rasterize(Kdata::Layer& layer, LayerStack& layerStack);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_TRANSFORMPIPELINE_H
