#pragma once

// İşletim sisteminin ekrana (monitöre) atadığı ICC renk profili.
//
// Windows: GetICMProfileW (ana ekranın ya da noktayı içeren monitörün DC'si) ile profil dosyası okunur. Diğer platformlarda
// henüz okunmaz (boş döner: ekran sRGB kabul edilir).

#include <cstdint>
#include <string>
#include <vector>

namespace Kcore {

    class DisplayProfile {
    public:
        // Ana ekranın ICC verisi; bulunamazsa boş. path dolu verilirse profil dosyasının yolu (UTF-8) yazılır.
        static std::vector<unsigned char> primaryIcc(std::string* pathUtf8 = nullptr);

        // Masaüstü koordinatındaki noktayı içeren (yoksa en yakın) monitörün kimliği; desteklenmiyorsa 0.
        // Ucuzdur: pencere başka monitöre geçti mi diye her karede sorulabilir.
        static std::uintptr_t monitorAt(int x, int y);
        // O monitörün ICC verisi; bulunamazsa boş.
        static std::vector<unsigned char> iccAt(int x, int y, std::string* pathUtf8 = nullptr);
    };

} // namespace Kcore
