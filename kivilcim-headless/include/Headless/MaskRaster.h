#ifndef KIVILCIM_HEADLESS_HEADLESS_MASKRASTER_H
#define KIVILCIM_HEADLESS_HEADLESS_MASKRASTER_H

#include "Script/ScriptValues.h"

#include <vector>

namespace Kheadless {

    // Betik maskesini (şekil / işlem ağacı) width × height kapsama haritasına
    // çevirir: 0 dışarıda, 1 içeride; üst satır önce (resimlerle aynı).
    // Şekil kenarları piksel başına 4×4 örnekle yumuşaktır; "yumusak" üç geçişli
    // kutu bulanıklığıdır (Gauss yaklaşımı, yarıçap piksel). CPU'da çalışır.
    class MaskRaster {
    public:
        [[nodiscard]] static std::vector<float> rasterize(const Kscript::MaskNode& mask, int width, int height);
    };

} // namespace Kheadless

#endif // KIVILCIM_HEADLESS_HEADLESS_MASKRASTER_H
