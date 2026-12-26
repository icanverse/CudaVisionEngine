#pragma once

// Uygulamanın hata günlüğü. start() sonrasında std::cout ve std::cerr'e yazılan her satır, konsola ek
// olarak zaman damgasıyla bir dosyaya da yazılır; çift tıklamayla açılan programda konsol olmadığı için
// sorun bildirirken elde kalan tek kayıt budur. Dosyalar yalnızca bu bilgisayarda durur.
//
// installCrashHandler(): yakalanmayan hatada (erişim ihlali, iş parçacığından kaçan istisna...) hatanın
// türü, yeri ve çağrı yığını günlüğe yazılır, yanına küçük bir döküm (.dmp) bırakılır ve kullanıcıya
// ileti gösterilir.

#include <filesystem>
#include <string>

namespace Kcore {

    class AppLog {
    public:
        // Klasörde sirca_<tarih>_<saat>.log açar; eskilerden en yeni birkaçı kalır. Açılamazsa false
        // (program günlüksüz sürer).
        static bool start(const std::filesystem::path& folder, const std::string& header);

        [[nodiscard]] static std::filesystem::path file();

        // message: çökmede gösterilecek ileti (UTF-8); boşsa pencere açılmaz.
        static void installCrashHandler(const std::string& title, const std::string& message);
    };

} // namespace Kcore
