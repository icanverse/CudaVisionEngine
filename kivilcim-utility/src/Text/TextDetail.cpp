#include "Text/TextDetail.h"

#include <algorithm>
#include <cmath>

namespace Kutil {

namespace {

constexpr int MAX_FACTOR = 64;
constexpr double MAX_PIXELS = 24.0e6;   // bölge bundan büyük çizilmez (çok büyük metin zaten keskindir)
constexpr int MAX_SIDE = 16384;
constexpr int PADDING = 3;              // katman pikseli: kenar yumuşatması kesilmesin

} // namespace

int TextDetail::factorFor(float magnification) {
    if (magnification <= 1.1f) return 1;
    // Kaynak hedeften en az bir buçuk kat ayrıntılı: küçültülerek örneklenir, kenar ikinci kez yumuşamaz.
    int factor = 2;
    while (factor < MAX_FACTOR && static_cast<float>(factor) < magnification * 1.5f) factor *= 2;
    return factor;
}

bool TextDetail::render(TextRasterizer& rasterizer, const std::string& text, float x, float y, float boxWidth,
                        const TextStyle& style, int layerWidth, int layerHeight, float projectToBuffer, int factor,
                        float left, float top, float right, float bottom) {
    // Bölge tam katman pikselinden başlar ve biter.
    const int x0 = std::max(0, static_cast<int>(std::floor(left * layerWidth)) - PADDING);
    const int y0 = std::max(0, static_cast<int>(std::floor(top * layerHeight)) - PADDING);
    const int x1 = std::min(layerWidth, static_cast<int>(std::ceil(right * layerWidth)) + PADDING);
    const int y1 = std::min(layerHeight, static_cast<int>(std::ceil(bottom * layerHeight)) + PADDING);
    if (x1 <= x0 || y1 <= y0) return false;
    while (factor > 1 && (static_cast<double>(x1 - x0) * factor * (y1 - y0) * factor > MAX_PIXELS ||
                          std::max(x1 - x0, y1 - y0) * factor > MAX_SIDE)) {
        factor /= 2;
    }
    if (factor <= 1) return false;

    placement = {};
    placement.pivotX = placement.pivotY = 0.0f;
    placement.posX = static_cast<float>(x0) / layerWidth;
    placement.posY = static_cast<float>(y0) / layerHeight;
    placement.scaleX = static_cast<float>(x1 - x0) / layerWidth;
    placement.scaleY = static_cast<float>(y1 - y0) / layerHeight;
    width = (x1 - x0) * factor;
    height = (y1 - y0) * factor;
    TextLayout layout;
    return rasterizer.render(text, (x - placement.posX) / placement.scaleX, (y - placement.posY) / placement.scaleY,
                             boxWidth / placement.scaleX, style, width, height, projectToBuffer * factor, rgba, layout) &&
           rgba.size() == static_cast<std::size_t>(width) * height * 4;
}

} // namespace Kutil
