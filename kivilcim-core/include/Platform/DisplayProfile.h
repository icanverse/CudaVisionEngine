#pragma once

// İşletim sisteminin ana ekran için atadığı ICC renk profili.
//
// Windows: GetICMProfileW (ekran DC'si) ile profil dosyası okunur. Diğer platformlarda
// henüz okunmaz (boş döner: ekran sRGB kabul edilir).

#include <string>
#include <vector>

namespace Kcore {

    class DisplayProfile {
    public:
        // Ana ekranın ICC verisi; bulunamazsa boş. path dolu verilirse profil dosyasının yolu (UTF-8) yazılır.
        static std::vector<unsigned char> primaryIcc(std::string* pathUtf8 = nullptr);
    };

} // namespace Kcore
