#ifndef KIVILCIM_UI_PERSISTENCE_PROJECTFINDER_H
#define KIVILCIM_UI_PERSISTENCE_PROJECTFINDER_H

#include "Data/ProjectData.h"

#include <filesystem>
#include <vector>

namespace Kui {

    // Diskte kaydı duran ama kütüphanede olmayan proje (proje listesi silinmiş ya da program yeniden kurulmuş).
    struct FoundProject {
        Kdata::ProjectData project{0, ""};       // klasöründeki kayıttan kurulur; id klasör adındaki numaradır
        std::filesystem::path previewFolder;     // etkin sayfanın klasörü (küçük resim)
        long long savedAt = 0;                   // son kayıt (Unix, saniye)
        bool dismissed = false;                  // kullanıcı kalıcı silmiş ya da eklememeyi seçmiş (künyede yazar)
    };

    class ProjectFinder {
    public:
        // Varsayılan proje klasörü ile listedeki projelerin klasörlerindeki kivilcim_<numara> kayıtları; en yeni önce.
        // Hiçbir dosyaya yazmaz.
        [[nodiscard]] static std::vector<FoundProject> scan(const std::vector<Kdata::ProjectData>& listed);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PERSISTENCE_PROJECTFINDER_H
