#pragma once

// Başlangıçta programı durduran hatalar için ileti. Her zaman stderr'e yazar; Windows'ta
// ayrıca bir ileti kutusu gösterir (çift tıklamayla açılan programın konsolu hemen kapandığı
// için kullanıcı başka türlü hiçbir şey göremez). Metinler UTF-8'dir.

#include <string>

namespace Kcore {

    class FatalDialog {
    public:
        static void show(const std::string& title, const std::string& message);

        // Uygulamanın ileti başlıkları
        static std::string gpuTitle(bool english = false);      // "Ekran kartı sorunu"
        static std::string startupTitle(bool english = false);  // "Başlatılamadı"
        static std::string runtimeTitle(bool english = false);  // "Beklenmedik hata"
        static std::string crashMessage(bool english = false);  // çökme iletisi (AppLog::installCrashHandler)
    };

} // namespace Kcore
