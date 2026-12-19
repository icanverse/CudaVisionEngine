#ifndef KIVILCIM_UI_PROCESSING_LIGHTINGPIPELINE_H
#define KIVILCIM_UI_PROCESSING_LIGHTINGPIPELINE_H

#include "Data/WorkspaceStateData.h"
#include "Lighting/LightingRenderer.h"

#include <cstdint>
#include <memory>
#include <unordered_map>

namespace Kui {

    class LayerStack;

    // Işık katmanlarının (LayerType::LIGHT) aydınlatmasını üretir. Her ışık katmanı
    // bağlı olduğu fiziksel katmanın derinliğini kullanır; ayarlar veya derinlik
    // (belge revizyonu) değişince Klight::LightingRenderer yeniden çalışır ve
    // katman içeriği değişmiş sayılır (AdjustmentPipeline yeniden birleştirir).
    // Birleştirmede ışık katmanı altındaki her şeyi aydınlatır / karartır.
    class LightingPipeline {
    public:
        void update(Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        void reset();

        // Işık katmanının sonucu; hazır değilse nullptr.
        [[nodiscard]] const Klight::LightingRenderer* find(int layerId) const;

    private:
        struct Entry {
            std::unique_ptr<Klight::LightingRenderer> renderer;
            std::uint64_t signature = 0;
            bool valid = false;
        };
        std::unordered_map<int, Entry> entries;

        static std::uint64_t settingsHash(const Klight::LightingSettings& settings);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_LIGHTINGPIPELINE_H
