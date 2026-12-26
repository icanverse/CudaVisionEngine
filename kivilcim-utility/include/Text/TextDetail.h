#ifndef KIVILCIM_UTILITY_TEXT_TEXTDETAIL_H
#define KIVILCIM_UTILITY_TEXT_TEXTDETAIL_H

#include "Text/TextRasterizer.h"
#include "Transform/LayerDetail.h"

#include <string>

namespace Kutil {

    // Dönüşümle büyütülen metnin keskin kaynağı (bkz. LayerDetail).
    struct TextDetail : LayerDetail {
        // bounds: katman boyutunda (layerWidth × layerHeight) çizilmiş metnin saydam olmayan kutusu (normalize).
        // projectToBuffer: font pikselinden katman pikseline ölçek. Font yüklenemezse false.
        bool render(TextRasterizer& rasterizer, const std::string& text, float x, float y, float boxWidth,
                    const TextStyle& style, int layerWidth, int layerHeight, float projectToBuffer, int factor,
                    float left, float top, float right, float bottom);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TEXT_TEXTDETAIL_H
