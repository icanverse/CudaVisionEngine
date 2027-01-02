#include "Processing/DepthJob.h"

#include "Cuda/GpuMemory.h"
#include "Inference/ModelStore.h"
#include "Inference/SceneDepth.h"
#include "Platform/Locale.h"

#include <chrono>
#include <exception>

using Kcore::tr;

namespace Kui {

namespace {

constexpr std::size_t FINE_MEMORY = 1400ull << 20;      // ayrıntılı çözünürlüğün en yüksek kullanımı (ölçülen 1,1 GB) ve pay

template <typename T>
bool isReady(const std::future<T>& future) {
    return future.valid() && future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

} // namespace

DepthJob::~DepthJob() {
    cancel();
    for (std::future<Output>& old : abandoned) old.wait();
}

bool DepthJob::available() {
    return Kinfer::ModelSession::available() && Kinfer::ModelStore::installed(Kinfer::ModelStore::depth());
}

DepthJob::Output DepthJob::work(Shared& shared, const std::vector<float>& rgb, int width, int height, bool fine) {
    struct Attempt {
        bool processor;
        int side;
    };
    std::vector<Attempt> attempts;
    if (fine) attempts.push_back({false, Kinfer::SceneDepth::FINE_SIDE});
    attempts.push_back({false, Kinfer::SceneDepth::COARSE_SIDE});
    attempts.push_back({true, Kinfer::SceneDepth::COARSE_SIDE});
    Output output;
    try {
        for (const Attempt& attempt : attempts) {
            if (shared.cancelled) break;
            output.error.clear();
            shared.loading = true;
            const auto session = std::make_shared<Kinfer::ModelSession>();
            if (!session->load(Kinfer::ModelStore::path(Kinfer::ModelStore::depth()), attempt.processor, output.error)) continue;
            {
                std::lock_guard lock(shared.mutex);
                shared.session = session;
            }
            shared.loading = false;
            const bool ok = !shared.cancelled && Kinfer::SceneDepth::run(*session, rgb, width, height, attempt.side, output.depth, output.error);
            {
                std::lock_guard lock(shared.mutex);
                shared.session.reset();
            }
            output.processor = attempt.processor;
            if (ok) return output;
            output.depth.clear();
        }
    } catch (const std::exception& exception) {
        output.depth.clear();
        output.error = exception.what();
    }
    if (output.error.empty()) output.error = tr("Derinlik çıkarılamadı.");
    return output;
}

void DepthJob::start(std::vector<float> rgb, int width, int height) {
    cancel();
    error.clear();
    depth.clear();
    processor = false;
    const bool fine = Kcore::GpuMemory::makeRoom(FINE_MEMORY) && Kcore::GpuMemory::usage().deviceFree >= FINE_MEMORY;
    shared = std::make_shared<Shared>();
    running = true;
    future = std::async(std::launch::async, [state = shared, rgb = std::move(rgb), width, height, fine,
                                             before = std::make_shared<std::vector<std::future<Output>>>(std::move(abandoned))] {
        for (std::future<Output>& old : *before) old.wait();
        return work(*state, rgb, width, height, fine);
    });
    abandoned.clear();
}

void DepthJob::cancel() {
    if (!running) return;
    shared->cancelled = true;
    {
        std::lock_guard lock(shared->mutex);
        if (shared->session) shared->session->stop();
    }
    abandoned.push_back(std::move(future));
    shared.reset();
    running = false;
}

bool DepthJob::update() {
    std::erase_if(abandoned, [](const std::future<Output>& old) { return isReady(old); });
    if (!running || !isReady(future)) return false;
    Output output = future.get();
    running = false;
    shared.reset();
    error = std::move(output.error);
    depth = std::move(output.depth);
    processor = output.processor;
    return true;
}

} // namespace Kui
