#ifndef KIVILCIM_HEADLESS_HEADLESS_SCRIPTRUNNER_H
#define KIVILCIM_HEADLESS_HEADLESS_SCRIPTRUNNER_H

#include "Script/Interpreter.h"

#include <functional>
#include <string>

namespace Kheadless {

    // Bir betik dosyasını CUDA arka ucuyla çalıştırır; çıktıyı ve hataları
    // "dosya:satır:sütun: mesaj" biçiminde log'a yazar. Göreli yollar betik
    // dosyasının klasörüne göre çözülür (çalışma klasörü betiğin klasörü olur).
    class ScriptRunner {
    public:
        struct Options {
            Kscript::Language language = Kscript::Language::TURKISH;
            std::function<void(const std::string&)> log;   // boşsa std::cout
            std::function<bool()> cancelled;
            // runSource: göreli yolların çözüleceği klasör (UTF-8). Boşsa çalışma klasörü. Çalışma klasörü
            // değiştirilmez; arayüz kendi dosyalarını ona göre okur.
            std::string baseDirectory;
        };

        // Başarılıysa 0, betik hatasıyla 1, dosya okunamazsa 2 döner.
        static int runFile(const std::string& scriptPathUtf8, const Options& options);
        static int runSource(const std::string& source, const std::string& displayName, const Options& options);
    };

} // namespace Kheadless

#endif // KIVILCIM_HEADLESS_HEADLESS_SCRIPTRUNNER_H
