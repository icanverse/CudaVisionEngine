#ifndef KIVILCIM_INFERENCE_INFERENCE_MODELSESSION_H
#define KIVILCIM_INFERENCE_INFERENCE_MODELSESSION_H

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace Kinfer {

    // Yüklenmiş bir ONNX modeli. Bellek yükleme ile nesnenin ömrü arasında tutulur; nesne silinince hepsi bırakılır.
    // Modeller sürekli bellekte durmaz: çağıran işi bitince siler. Aynı anda tek iş parçacığı kullanır (stop hariç).
    class ModelSession {
    public:
        ModelSession();
        ~ModelSession();
        ModelSession(const ModelSession&) = delete;
        ModelSession& operator=(const ModelSession&) = delete;

        // Çalıştırıcı bu derlemede ve bu bilgisayarda var mı (DLL yüklenmez).
        [[nodiscard]] static bool available();

        // onProcessor: ekran kartı yerine işlemci (yavaş).
        bool load(const std::filesystem::path& file, bool onProcessor, std::string& error);
        // Tek girişli model: float girdi, son çıkış float olarak döner. Durdurulduysa false ve error boş.
        bool run(const std::vector<float>& input, const std::vector<std::int64_t>& shape, std::vector<float>& output, std::string& error);
        void stop();        // başka iş parçacığından: süren run en kısa sürede false döner

        [[nodiscard]] bool usesProcessor() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

} // namespace Kinfer

#endif // KIVILCIM_INFERENCE_INFERENCE_MODELSESSION_H
