#ifndef KIVILCIM_CORE_PLATFORM_DISPLAYSCALE_H
#define KIVILCIM_CORE_PLATFORM_DISPLAYSCALE_H

struct GLFWwindow;

namespace Kcore {

    // İşletim sisteminin ekran ölçeği (Windows: %100 = 1.0, %125 = 1.25 ...).
    // KIVILCIM_OLCEK ortam değişkeni (ör. 1.5) sistem ölçeğinin yerine geçer.
    class DisplayScale {
    public:
        static constexpr float MINIMUM = 1.0f;
        static constexpr float MAXIMUM = 4.0f;

        // Pencerenin bulunduğu ekran; pencere yoksa birincil ekran.
        static float of(GLFWwindow* window);
    };

} // namespace Kcore

#endif // KIVILCIM_CORE_PLATFORM_DISPLAYSCALE_H
