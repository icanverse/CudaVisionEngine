#include "Text/TextDetail.h"

namespace Kutil {

bool TextDetail::render(TextRasterizer& rasterizer, const std::string& text, float x, float y, float boxWidth,
                        const TextStyle& style, int layerWidth, int layerHeight, float projectToBuffer, int factor,
                        float left, float top, float right, float bottom) {
    if (!place(layerWidth, layerHeight, factor, left, top, right, bottom)) return false;
    TextLayout layout;
    return rasterizer.render(text, localX(x), localY(y), boxWidth / placement.scaleX, style, width, height,
                             projectToBuffer * factor, rgba, layout) &&
           rgba.size() == static_cast<std::size_t>(width) * height * 4;
}

} // namespace Kutil
