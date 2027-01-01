#ifndef KIVILCIM_UTILITY_SHAPE_GRADIENTSTYLE_H
#define KIVILCIM_UTILITY_SHAPE_GRADIENTSTYLE_H

#include <vector>

namespace Kutil {

    // Değerler proje dosyasına yazılır; sırası değişmez.
    // LINEAR: baştan sona. RADIAL: merkezden dışa. REFLECTED: başlangıcın iki yanına. ANGULAR: başlangıcın çevresinde.
    enum class GradientKind { LINEAR = 0, RADIAL = 1, REFLECTED = 2, ANGULAR = 3 };

    struct GradientStop {
        float position = 0.0f;                          // 0 başlangıç, 1 bitiş
        float color[4] = {0.0f, 0.0f, 0.0f, 1.0f};      // sRGB, düz alfa

        bool operator==(const GradientStop&) const = default;
    };

    // Renk geçişi. Duraklar konuma göre sıralı olmak zorunda değildir (düzenlerken birbirini geçebilir).
    struct GradientStyle {
        GradientKind kind = GradientKind::LINEAR;
        std::vector<GradientStop> stops = {{0.0f, {0.0f, 0.0f, 0.0f, 1.0f}}, {1.0f, {0.0f, 0.0f, 0.0f, 0.0f}}};

        bool operator==(const GradientStyle&) const = default;

        // t: 0-1 (dışı uçların rengi).
        void sample(float t, float (&color)[4]) const;
        void reverse();
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_SHAPE_GRADIENTSTYLE_H
