#ifndef KIVILCIM_DEPTH_DEPTH_DEPTHSHAPES_H
#define KIVILCIM_DEPTH_DEPTH_DEPTHSHAPES_H

#include "Roi/RoiPolygon.h"

#include <vector>

namespace Kdepth {

    // Eş derinlik (izohips) hattı. Noktalar derinlik haritasının piksel
    // koordinatlarındadır (x sağa, y satır indeksi; satır 0 alt kenar).
    struct IsoContour {
        float level = 0.5f;                     // 0 uzak .. 1 yakın
        std::vector<Kutil::RoiPoint> points;
        bool closed = false;
    };

    enum class RegionFillMode {
        CONSTANT,   // bölgenin tamamı tek derinlik
        GRADIENT    // gradientStart'ta depthA, gradientEnd'de depthB, arası doğrusal
    };

    // Elle çizilen alan: içi tamamen belirtilen derinliğe sabitlenir.
    struct DepthRegion {
        Kutil::RoiPolygon polygon;
        RegionFillMode fillMode = RegionFillMode::CONSTANT;
        float depthA = 0.5f;
        float depthB = 0.5f;
        Kutil::RoiPoint gradientStart;
        Kutil::RoiPoint gradientEnd;
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_DEPTHSHAPES_H
