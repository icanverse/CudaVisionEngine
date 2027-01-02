#ifndef KIVILCIM_UI_PROCESSING_MERGEJOB_H
#define KIVILCIM_UI_PROCESSING_MERGEJOB_H

#include "Import/ImageReader.h"
#include "Data/EditorData.h"
#include "Merge/FrameMerger.h"

#include <future>
#include <memory>
#include <string>
#include <vector>

namespace Kui {

    // Kare birleştirme işi (odak, HDR, panorama): dosyalar arka planda çözülür, GPU adımı karede bir kare olarak ana iş parçacığında
    // yapılır (arayüz donmaz). Sonuç ilk dosyanın yanına 16 bit PNG olarak yazılır; kaynak dosyalara dokunulmaz.
    class MergeJob {
    public:
        ~MergeJob() { cancel(); }

        // option: karelerin hizalanması; panoramada boş kenarların kırpılması.
        void start(Kdata::MergeKind kind, std::vector<std::string> paths, bool option);
        void cancel();      // süren okuma / yazma beklenir
        // Her karede çağrılır. İş bu karede bittiyse true (başarı ya da hata).
        bool update();

        [[nodiscard]] bool isRunning() const { return stage != Stage::IDLE; }
        [[nodiscard]] float progress() const;
        [[nodiscard]] const std::string& outputPath() const { return output; }      // başarıda dolu
        [[nodiscard]] const std::string& errorText() const { return error; }
        // Diğerlerine benzemediği için kullanılmayan kareler (dosya adı).
        [[nodiscard]] const std::vector<std::string>& skippedFiles() const { return skipped; }
        [[nodiscard]] bool wasReduced() const { return reduced; }      // belleğe sığsın diye küçültüldü

    private:
        enum class Stage { IDLE, MEASURE, ANALYZE, BLEND, WRITE };
        struct Loaded {
            Kio::FloatImage image;
            std::string error;
        };

        Stage stage = Stage::IDLE;
        std::vector<std::string> paths;
        std::size_t next = 0;
        Kdata::MergeKind kind = Kdata::MergeKind::FOCUS;
        std::vector<std::size_t> order;         // BLEND: karelerin veriliş sırası
        std::unique_ptr<Kutil::FrameMerger> merger;
        std::future<std::string> analyzing;     // hata metni; boş: tamam
        std::future<Loaded> loading;
        std::future<std::string> writing;       // hata metni; boş: yazıldı
        std::vector<unsigned char> profile;     // ilk karenin ICC profili
        int width = 0, height = 0;
        bool reduced = false;
        std::string output, error;
        std::vector<std::string> skipped;

        void load(std::size_t index);
        bool fail(const std::string& message);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_MERGEJOB_H
