#ifndef KIVILCIM_UI_PROCESSING_DEPTHJOB_H
#define KIVILCIM_UI_PROCESSING_DEPTHJOB_H

#include "Inference/ModelSession.h"

#include <atomic>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Kui {

    // Yapay zekâ ile derinlik işi: kurulu modeli yükler, çalıştırır, bırakır (model küçük: bellekte bekletilmez).
    // Hepsi arka plandadır. Ekran kartı yetmezse işlemcide denenir.
    class DepthJob {
    public:
        ~DepthJob();

        // Çalıştırıcı ve model hazır mı.
        [[nodiscard]] static bool available();

        // rgb: width x height x 3, 0-1, satır 0 alt kenar.
        void start(std::vector<float> rgb, int width, int height);
        void cancel();          // beklemez; süren adım arka planda biter
        // Her karede çağrılır: iş bu karede bittiyse true (iptalde false).
        bool update();

        [[nodiscard]] bool isRunning() const { return running; }
        [[nodiscard]] bool isLoading() const { return shared && shared->loading; }
        [[nodiscard]] bool succeeded() const { return !depth.empty(); }
        [[nodiscard]] bool usedProcessor() const { return processor; }
        [[nodiscard]] const std::string& errorText() const { return error; }
        [[nodiscard]] std::vector<float> takeDepth() { return std::move(depth); }      // aynı boyut ve satır sırası, 1 yakın

    private:
        struct Shared {
            std::atomic<bool> cancelled{false}, loading{true};
            std::mutex mutex;                   // session
            std::shared_ptr<Kinfer::ModelSession> session;
        };
        struct Output {
            std::string error;
            std::vector<float> depth;
            bool processor = false;
        };

        std::shared_ptr<Shared> shared;
        std::future<Output> future;
        std::vector<std::future<Output>> abandoned;
        bool running = false, processor = false;
        std::string error;
        std::vector<float> depth;

        static Output work(Shared& shared, const std::vector<float>& rgb, int width, int height, bool fine);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_DEPTHJOB_H
