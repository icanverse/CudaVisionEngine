#ifndef KIVILCIM_UTILITY_RETOUCH_MEMBRANESOLVER_H
#define KIVILCIM_UTILITY_RETOUCH_MEMBRANESOLVER_H

#include "Cuda/CudaBuffer.cuh"

#include <vector>

namespace Kutil {

    // Bilinmeyen piksellere bilinenlerden en düz geçişi yayar (Laplace denklemi, bilinenler sabit): dikişsiz
    // karıştırmada iki görüntünün sınırdaki farkı bununla içeri taşınır. Kabadan inceye çözülür, süre alanla
    // doğru orantılıdır. Hiç bilinen yoksa alan 0 olur.
    class MembraneSolver {
    public:
        // field: piksel başına 4 float; ilk üçü değer, dördüncüsü 1 bilinen / 0 bilinmeyen.
        void solve(float* field, int width, int height);
        void release() { levels.clear(); }

    private:
        struct Level {
            Kivilcim::Core::Cuda::CudaBuffer<float> values;
            int width = 0;
            int height = 0;
        };
        std::vector<Level> levels;      // 0: yarı çözünürlük
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_RETOUCH_MEMBRANESOLVER_H
