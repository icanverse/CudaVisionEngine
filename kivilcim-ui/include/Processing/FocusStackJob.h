#ifndef KIVILCIM_UI_PROCESSING_FOCUSSTACKJOB_H
#define KIVILCIM_UI_PROCESSING_FOCUSSTACKJOB_H

#include "Import/ImageReader.h"
#include "Merge/FocusStack.h"

#include <future>
#include <memory>
#include <string>
#include <vector>

namespace Kui {

    // Odak birleştirme işi: dosyalar arka planda çözülür, GPU adımı karede bir kare olarak ana iş parçacığında
    // yapılır (arayüz donmaz). Sonuç ilk dosyanın yanına 16 bit PNG olarak yazılır; kaynak dosyalara dokunulmaz.
    class FocusStackJob {
    public:
        ~FocusStackJob() { cancel(); }

        void start(std::vector<std::string> paths, bool align);
        void cancel();      // süren okuma / yazma beklenir
        // Her karede çağrılır. İş bu karede bittiyse true (başarı ya da hata).
        bool update();

        [[nodiscard]] bool isRunning() const { return stage != Stage::IDLE; }
        [[nodiscard]] float progress() const;
        [[nodiscard]] const std::string& outputPath() const { return output; }      // başarıda dolu
        [[nodiscard]] const std::string& errorText() const { return error; }
        // Diğerlerine benzemediği için kullanılmayan kareler (dosya adı).
        [[nodiscard]] const std::vector<std::string>& skippedFiles() const { return skipped; }

    private:
        enum class Stage { IDLE, MEASURE, BLEND, WRITE };
        struct Loaded {
            Kio::FloatImage image;
            std::string error;
        };

        Stage stage = Stage::IDLE;
        std::vector<std::string> paths;
        std::size_t next = 0;
        std::unique_ptr<Kutil::FocusStack> stack;
        std::future<Loaded> loading;
        std::future<std::string> writing;       // hata metni; boş: yazıldı
        std::vector<unsigned char> profile;     // ilk karenin ICC profili
        int width = 0, height = 0;
        std::string output, error;
        std::vector<std::string> skipped;

        void load(std::size_t index);
        bool fail(const std::string& message);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_FOCUSSTACKJOB_H
