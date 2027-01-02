#ifndef KIVILCIM_UI_PERSISTENCE_PSDIMPORT_H
#define KIVILCIM_UI_PERSISTENCE_PSDIMPORT_H

#include "Persistence/ProjectStore.h"

#include <memory>
#include <string>

namespace Kui {

    // PSD / PSB belgesini katmanlarıyla bir sayfaya çevirir: gruplar, maskeler, karışım modları, kırpma maskeleri ve akıllı
    // nesneler korunur. Yazı ve vektör şekiller pikselleriyle gelir; ayar katmanları ve katman stilleri okunmaz. Böyle bir şey
    // varsa belgenin Photoshop'taki görünümü en üste gizli katman olarak eklenir ve notes açıklar.
    class PsdImport {
    public:
        struct Result {
            std::shared_ptr<PageSnapshot> page;
            int width = 0;
            int height = 0;
            int resolution = 72;
            std::string notes;          // kullanıcıya gösterilecek ileti (arayüz dilinde)
        };

        [[nodiscard]] static bool isPsd(const std::string& pathUtf8);       // uzantıya göre
        // Katmanlı açılabiliyorsa true. Katmansız, bozuk ya da belleğe sığmayacak belgede false: dosya birleşik görüntüsüyle
        // sıradan bir görsel gibi açılır (result.notes nedeni söyler). Ana iş parçacığı dışında da çağrılabilir.
        static bool read(const std::string& pathUtf8, Result& result);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PERSISTENCE_PSDIMPORT_H
