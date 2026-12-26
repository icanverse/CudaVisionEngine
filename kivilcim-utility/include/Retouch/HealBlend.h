#ifndef KIVILCIM_UTILITY_RETOUCH_HEALBLEND_H
#define KIVILCIM_UTILITY_RETOUCH_HEALBLEND_H

#include "Retouch/MembraneSolver.h"
#include "Roi/RoiRect.h"

namespace Kutil {

    // İyileştirme: dokuyu kaynaktan, rengi ve ışığı hedefin çevresinden alır. Kaynak ile hedefin boyanan alanın
    // sınırındaki farkı içeri yayılıp kaynağa eklenir (dikişsiz karıştırma).
    class HealBlend {
    public:
        struct Request {
            int width = 0;
            int height = 0;
            const unsigned char* source = nullptr;       // örneklenen görüntü (RGBA8)
            const unsigned char* destination = nullptr;  // rengi alınan görüntü (RGBA8)
            const unsigned char* base = nullptr;         // rötuş katmanının önceki hali
            unsigned char* target = nullptr;             // rötuş katmanı
            const unsigned char* coverage = nullptr;     // boyanan alan (8 bit)
            const unsigned char* selection = nullptr;    // nullptr: seçim yok
            RoiRect region;                              // boyanan alanın sınırı (piksel, y aşağı)
            int offsetX = 0;                             // kaynak noktası = piksel + kayma (y aşağı)
            int offsetY = 0;
            float opacity = 1.0f;
        };
        // Tamponlar aynı boyutta, satır 0 alt kenar.
        void apply(const Request& request);

        void release() {
            field.reset();
            solver.release();
        }

    private:
        Kivilcim::Core::Cuda::CudaBuffer<float> field;
        MembraneSolver solver;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_RETOUCH_HEALBLEND_H
