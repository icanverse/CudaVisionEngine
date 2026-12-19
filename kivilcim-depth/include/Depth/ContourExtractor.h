#ifndef KIVILCIM_DEPTH_DEPTH_CONTOUREXTRACTOR_H
#define KIVILCIM_DEPTH_DEPTH_CONTOUREXTRACTOR_H

#include "Depth/DepthShapes.h"

#include <vector>

namespace Kdepth {

    struct ContourExtractionSettings {
        int levelCount = 8;             // 1..levelCount-1 arası eşit aralıklı seviyeler (levelCount - 1 hat)
        int gridStep = 3;               // örnekleme aralığı (px); büyüdükçe hatlar sadeleşir
        float simplifyTolerance = 1.5f; // Douglas-Peucker toleransı (px)
        float minimumLength = 40.0f;    // bundan kısa hatlar (gürültü adacıkları) atılır (px)
    };

    // Derinlik haritasından eş derinlik hatlarını çıkarır (marching squares,
    // segment birleştirme ve sadeleştirme). CPU'da çalışır; harita çalışma
    // çözünürlüğündedir (≈1024 px) ve yalnızca kullanıcı istediğinde çağrılır.
    class ContourExtractor {
    public:
        static std::vector<IsoContour> extract(const std::vector<float>& depth, int width, int height,
                                               const ContourExtractionSettings& settings);

        // Tek bir seviyenin hatları.
        static std::vector<IsoContour> extractLevel(const std::vector<float>& depth, int width, int height,
                                                    float level, const ContourExtractionSettings& settings);
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_CONTOUREXTRACTOR_H
