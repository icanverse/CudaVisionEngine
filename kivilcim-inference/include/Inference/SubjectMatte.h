#ifndef KIVILCIM_INFERENCE_INFERENCE_SUBJECTMATTE_H
#define KIVILCIM_INFERENCE_INFERENCE_SUBJECTMATTE_H

#include "Inference/ModelSession.h"

#include <string>
#include <vector>

namespace Kinfer {

    // Fotoğrafın ana konusunu bulan model (BiRefNet_lite) için giriş / çıkış. Maske SIDE x SIDE, 0-1.
    class SubjectMatte {
    public:
        static constexpr int SIDE = 1024;

        // RGBA8; bottomUp: satır 0 alt kenar. Maskenin satır sırası görüntününkiyle aynıdır.
        static bool run(ModelSession& session, const unsigned char* rgba, int width, int height, bool bottomUp,
                        std::vector<float>& matte, std::string& error);
        // Maskede belirgin bir konu var mı.
        [[nodiscard]] static bool found(const std::vector<float>& matte);
    };

} // namespace Kinfer

#endif // KIVILCIM_INFERENCE_INFERENCE_SUBJECTMATTE_H
