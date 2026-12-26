#ifndef KIVILCIM_UI_PROCESSING_COLORPICKER_H
#define KIVILCIM_UI_PROCESSING_COLORPICKER_H

#include "Data/WorkspaceStateData.h"
#include "Processing/AdjustmentPipeline.h"

namespace Kui {

    // Renk seçici: tuvalin bıraktığı yerdeki görünen rengi önizlemeden okur (Kdata::ColorPickInput). Basılıyken renk
    // fırçaya, yeni şekle ve yeni metne verilir; araçların kendi opaklığı değişmez.
    class ColorPicker {
    public:
        static void update(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& adjustments);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_COLORPICKER_H
