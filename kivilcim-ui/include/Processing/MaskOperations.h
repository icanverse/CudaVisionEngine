#ifndef KIVILCIM_UI_PROCESSING_MASKOPERATIONS_H
#define KIVILCIM_UI_PROCESSING_MASKOPERATIONS_H

#include "Data/WorkspaceStateData.h"

namespace Kui {

    class LayerStack;
    class SelectionPipeline;

    // Piksel maskesi düğmelerinin işleri (Kdata::MaskRequest). Hedef: seçili ayarın maskesi, ayar seçili değilse
    // katmanınki (Kdata::LayerData::activeMask). Kilitli katmanın maskesi değişmez.
    class MaskOperations {
    public:
        // Bekleyen isteği uygular; maskesi kalmayan katmanda düzenleme modunu kapatır. Bir şey değiştiyse true.
        static bool update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const SelectionPipeline& selection, int projectWidth);

        // Düzenleme modunu açar: maske yoksa eklenir (ayarın şekil maskesi varsa ondan), fırça seçilir.
        static void beginEditing(Kdata::WorkspaceStateData& state);

        // Fırça vuruşları şu an maskeye mi gidiyor?
        [[nodiscard]] static bool editing(const Kdata::LayerData& layers) {
            const Kdata::PixelMask* mask = layers.maskEditing ? layers.activeMask() : nullptr;
            return mask != nullptr && mask->exists();
        }

    private:
        // Piksel seçimiyle (sihirli değnek) eklenen maskeleri katmanın kendi düzleminde piksel maskesine çevirir.
        static void bakeRasterShapes(Kdata::LayerData& layers, LayerStack& layerStack, int projectWidth);
        // Degrade aracının geçişini düzenlenen maskeye yazar (Kdata::GradientEditData).
        static bool applyGradient(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const SelectionPipeline& selection);
        static bool apply(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const SelectionPipeline& selection,
                          int projectWidth, Kdata::MaskRequest request);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_MASKOPERATIONS_H
