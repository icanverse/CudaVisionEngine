#ifndef KIVILCIM_NODEGRAPH_RUNTIME_MATERIALCOMPILER_H
#define KIVILCIM_NODEGRAPH_RUNTIME_MATERIALCOMPILER_H

#include "Codegen/MaterialCodegen.h"
#include "Runtime/MaterialProgram.h"
#include "Runtime/NvrtcCompiler.h"

#include <condition_variable>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace Knode {

    // Materyalleri arka planda derler ve önbellekte tutar.
    //
    // Kullanım (ana iş parçacığı, her kare): request(üretilen) → update() →
    // program(). NVRTC işçi iş parçacığında çalışır (yalnızca en son istek
    // derlenir); modül, CUDA bağlamı olan ana iş parçacığında update()'te yüklenir.
    // Derleme sürerken program() son başarılı materyali döndürür: önizleme donmaz.
    // Önbellek kaynak özetine göredir (en çok CACHE_SIZE program).
    class MaterialCompiler {
    public:
        enum class Status { IDLE, COMPILING, READY, FAILED };

        static constexpr std::size_t CACHE_SIZE = 16;

        MaterialCompiler();
        ~MaterialCompiler();
        MaterialCompiler(const MaterialCompiler&) = delete;
        MaterialCompiler& operator=(const MaterialCompiler&) = delete;

        void request(const GeneratedMaterial& material);
        void update();

        [[nodiscard]] const MaterialProgram* program() const { return active; }
        [[nodiscard]] bool isCurrent() const { return active != nullptr && activeHash == requestedHash; }
        // Etkin programın kaynak özeti (parametre düzeni bu kaynağınkidir; 0: program yok).
        [[nodiscard]] std::uint64_t activeSourceHash() const { return active != nullptr ? activeHash : 0; }
        [[nodiscard]] Status status() const { return currentStatus; }
        [[nodiscard]] const std::string& log() const { return lastLog; }               // hata / uyarı
        [[nodiscard]] double lastCompileMilliseconds() const { return lastMilliseconds; }
        [[nodiscard]] int architecture() const { return computeMajor * 10 + computeMinor; }

    private:
        struct Job {
            std::uint64_t hash = 0;
            std::string source;
        };
        struct Finished {
            std::uint64_t hash = 0;
            CompileResult result;
        };
        struct CacheEntry {
            std::uint64_t hash = 0;
            std::unique_ptr<MaterialProgram> program;
        };

        int computeMajor = 0;
        int computeMinor = 0;

        std::thread worker;
        std::mutex mutex;
        std::condition_variable wake;
        std::optional<Job> pending;
        std::optional<Finished> finished;
        bool stopping = false;

        std::list<CacheEntry> cache;          // baş: en son kullanılan
        const MaterialProgram* active = nullptr;
        std::uint64_t activeHash = 0;
        std::uint64_t requestedHash = 0;
        Status currentStatus = Status::IDLE;
        std::string lastLog;
        double lastMilliseconds = 0.0;

        void run();
        bool activate(std::uint64_t hash);    // önbellekte varsa etkinleştirir
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_RUNTIME_MATERIALCOMPILER_H
