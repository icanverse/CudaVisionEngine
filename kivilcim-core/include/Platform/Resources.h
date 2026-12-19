#pragma once

// Programla gelen salt okunur varlıklar (fontlar, ikon atlası, imleç, logo, sahneler).
// Hepsi tek bir `resources` kökü altındadır; yollar çalışma klasöründen bağımsız çözülür.
//
// Kök arama sırası:
//   1. KIVILCIM_RESOURCES ortam değişkeni
//   2. exe'nin yanındaki resources/ (CMake derleme sonrası buraya kopyalar)
//   3. exe klasöründen yukarı doğru projedeki resources/ (geliştirme derlemesi)
//   4. çalışma klasöründeki resources/
// Bir klasör, içinde logo.png varsa kök kabul edilir.

#include <filesystem>
#include <string>

namespace Kcore {

    class Resources {
    public:
        // Bulunan kök (bulunamazsa boş).
        static const std::filesystem::path& root();

        // Kök altındaki göreli yol, ör. path("font/Inter/static/Inter_18pt-Regular.ttf").
        // Kök bulunamazsa göreli yolu olduğu gibi döndürür.
        static std::filesystem::path path(const std::string& relativeUtf8);

        // path() ile aynı, UTF-8 metin olarak (stb, GLFW gibi char* isteyen API'ler için).
        static std::string pathUtf8(const std::string& relativeUtf8);

        // Çalışan exe'nin klasörü.
        static std::filesystem::path executableDirectory();
    };

} // namespace Kcore
