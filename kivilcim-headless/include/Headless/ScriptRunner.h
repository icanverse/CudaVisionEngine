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
        };

        // Başarılıysa 0, betik hatasıyla 1, dosya okunamazsa 2 döner.
        static int runFile(const std::string& scriptPathUtf8, const Options& options);
        static int runSource(const std::string& source, const std::string& displayName, const Options& options);
    };

} // namespace Kheadless

#endif // KIVILCIM_HEADLESS_HEADLESS_SCRIPTRUNNER_H
