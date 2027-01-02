#ifndef KIVILCIM_UI_PROCESSING_SUBJECTJOB_H
#define KIVILCIM_UI_PROCESSING_SUBJECTJOB_H

#include "Inference/MatteRefiner.h"
#include "Inference/ModelSession.h"

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Kui {

    // Konu maskesi işi: kurulu modeli yükler, çalıştırır ve kenarları inceltir. Hepsi arka plandadır.
    // Model bellekte sürekli durmaz: son işten KEEP_SECONDS sonra, ekran kartında yer azalırsa daha önce bırakılır.
    class SubjectJob {
    public:
        static constexpr double KEEP_SECONDS = 30.0;

        enum class Step { LOAD, FIND, REFINE };

        ~SubjectJob();

        // rgba: RGBA8, satır 0 alt kenar.
        void start(std::vector<unsigned char> rgba, int width, int height, bool cleanColors);
        void cancel();          // beklemez; süren adım arka planda biter
        // Her karede çağrılır: iş bu karede bittiyse true (iptalde false). Boşta kalan modeli de bırakır.
        bool update();

        [[nodiscard]] bool isRunning() const { return running; }
        [[nodiscard]] Step step() const { return shared ? shared->step.load() : Step::LOAD; }
        [[nodiscard]] bool succeeded() const { return ok; }
        [[nodiscard]] bool usedProcessor() const { return processor; }      // ekran kartı yetmedi
        [[nodiscard]] const std::string& errorText() const { return error; }
        [[nodiscard]] Kinfer::MatteRefiner::Result takeResult() { return std::move(result); }
        [[nodiscard]] bool modelLoaded() const { return session != nullptr; }
        void releaseModel();

    private:
        struct Shared {
            std::atomic<bool> cancelled{false};
            std::atomic<Step> step{Step::LOAD};
            std::shared_ptr<Kinfer::ModelSession> session;
            std::mutex mutex;                   // session
        };
        struct Output {
            bool ok = false;
            std::string error;
            Kinfer::MatteRefiner::Result result;
        };

        std::shared_ptr<Shared> shared;
        std::future<Output> future;
        std::vector<std::future<Output>> abandoned;         // iptal edilenler; yenisi bunların bitmesini bekler
        std::shared_ptr<Kinfer::ModelSession> session;      // iki iş arasında tutulan model
        std::future<void> releasing;
        std::chrono::steady_clock::time_point lastUse, lastCheck;
        bool running = false, ok = false, processor = false;
        std::string error;
        Kinfer::MatteRefiner::Result result;

        static Output work(Shared& shared, const std::vector<unsigned char>& rgba, int width, int height, bool cleanColors);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_SUBJECTJOB_H
