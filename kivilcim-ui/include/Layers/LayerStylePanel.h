#ifndef KIVILCIM_UI_LAYERS_LAYERSTYLEPANEL_H
#define KIVILCIM_UI_LAYERS_LAYERSTYLEPANEL_H

#include "Data/WorkspaceStateData.h"

namespace Kui {

    // Özellikler'deki katman stilleri: gölge, ışıma, kontur, renk, kabartma, neon.
    class LayerStylePanel {
    public:
        // Paneli açar; kind verilirse seçili katmanda o stili de açar.
        static void open(Kdata::WorkspaceStateData& state);
        static void open(Kdata::WorkspaceStateData& state, Kutil::StyleKind kind);
        static void panel(Kdata::WorkspaceStateData& state, Kdata::Layer& layer);

        // Stili açar; neon çizgi ve yazıda katmanın kendisini, ötekilerde kenarını ışıtır.
        static void enable(Kdata::Layer& layer, Kutil::StyleKind kind);
        static const char* name(Kutil::StyleKind kind);

        // Stil panosu (belgeler arasında da geçerli).
        static void copy(const Kdata::Layer& layer);
        static bool canPaste();
        static void paste(Kdata::WorkspaceStateData& state);
        static void clear(Kdata::WorkspaceStateData& state);
    };

} // namespace Kui

#endif // KIVILCIM_UI_LAYERS_LAYERSTYLEPANEL_H
