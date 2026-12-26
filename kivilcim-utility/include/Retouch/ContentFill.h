#ifndef KIVILCIM_UTILITY_RETOUCH_CONTENTFILL_H
#define KIVILCIM_UTILITY_RETOUCH_CONTENTFILL_H

#include "Retouch/MembraneSolver.h"
#include "Roi/RoiRect.h"

#include <cstdint>

namespace Kutil {

    struct ContentFillSettings {
        int expand = 0;                  // doldurulan alan seçimin bu kadar piksel dışına taşar (kenar kalıntıları)
        float colorAdaptation = 1.0f;    // 0-1: dolgunun rengi çevresine uydurulur
        float reach = 1.0f;              // örneklenen çevrenin genişliği (alanın uzun kenarının katı)
        std::uint32_t seed = 1;          // aynı tohum aynı sonucu verir
    };

    // İçeriğe duyarlı doldurma: silinen alanı çevresindeki benzer parçalarla örer (yama eşleme, kabadan inceye).
    // Her düzeyde alanın pikselleri için en benzer 7×7 yama aranır, yamaların oyu yeni rengi verir. Sonunda
    // sınırdaki renk farkı içeri yayılarak düzeltilir (MembraneSolver).
    class ContentFill {
    public:
        // image: RGBA8; hole: 8 bit doldurulacak alan. base → target: sonucun yazıldığı katman (RGBA8).
        // selection: doluysa sonuç yalnızca onun içine yazılır. Tamponlar aynı boyutta, satır 0 alt kenar.
        // Alan boşsa ya da çevrede örnek alınacak yer yoksa false.
        bool apply(const unsigned char* image, const unsigned char* hole, const unsigned char* selection, const unsigned char* base,
                   unsigned char* target, int width, int height, float opacity, const ContentFillSettings& settings);

        // Son doldurmanın yazdığı bölge (piksel, y aşağı).
        [[nodiscard]] const RoiRect& filledRegion() const { return written; }

    private:
        MembraneSolver solver;
        RoiRect written;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_RETOUCH_CONTENTFILL_H
