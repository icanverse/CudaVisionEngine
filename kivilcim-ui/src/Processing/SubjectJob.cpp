#include "Processing/SubjectJob.h"

#include "Cuda/GpuMemory.h"
#include "Inference/ModelStore.h"
#include "Inference/SubjectMatte.h"
#include "Platform/Locale.h"

#include <algorithm>
#include <exception>

using Kcore::tr;

namespace Kui {

namespace {

constexpr std::size_t LOW_MEMORY = 512ull << 20;

template <typename T>
bool isReady(const std::future<T>& future) {
    return future.valid() && future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

} // namespace

SubjectJob::~SubjectJob() {
    cancel();
    for (std::future<Output>& old : abandoned) old.wait();
    if (releasing.valid()) releasing.wait();
}

SubjectJob::Output SubjectJob::work(Shared& shared, const std::vector<unsigned char>& rgba, int width, int height, bool cleanColors) {
    Output output;
    try {
        const Kinfer::ModelInfo& model = Kinfer::ModelStore::subject();
        if (!Kinfer::ModelStore::installed(model)) {
            output.error = tr("Model kurulu değil.");
            return output;
        }
        std::vector<float> matte;
        // Ekran kartında olmazsa (bellek, sürücü) işlemcide denenir: yavaş ama sonuç aynı.
        for (const bool onProcessor : {false, true}) {
            if (shared.cancelled) return output;
            std::shared_ptr<Kinfer::ModelSession> session;
            {
                std::lock_guard lock(shared.mutex);
                session = shared.session;
            }
            output.error.clear();
            if (!session || (onProcessor && !session->usesProcessor())) {
                shared.step = Step::LOAD;
                session.reset();
                {
                    std::lock_guard lock(shared.mutex);
                    shared.session.reset();
                }
                session = std::make_shared<Kinfer::ModelSession>();
                if (!session->load(Kinfer::ModelStore::path(model), onProcessor, output.error)) continue;
                std::lock_guard lock(shared.mutex);
                shared.session = session;
            }
            if (shared.cancelled) return output;
            shared.step = Step::FIND;
            if (Kinfer::SubjectMatte::run(*session, rgba.data(), width, height, true, matte, output.error)) break;
            matte.clear();
        }
        if (matte.empty() || shared.cancelled) return output;
        if (!Kinfer::SubjectMatte::found(matte)) {
            output.error = tr("Belirgin bir konu bulunamadı. Seçim araçlarıyla kendiniz seçebilirsiniz.");
            return output;
        }
        shared.step = Step::REFINE;
        output.result = Kinfer::MatteRefiner::refine(matte, Kinfer::SubjectMatte::SIDE, Kinfer::SubjectMatte::SIDE, rgba.data(), width, height, cleanColors);
        output.ok = !shared.cancelled;
    } catch (const std::exception& exception) {
        output.error = exception.what();
    }
    return output;
}

void SubjectJob::start(std::vector<unsigned char> rgba, int width, int height, bool cleanColors) {
    cancel();
    if (releasing.valid()) releasing.wait();
    ok = processor = false;
    error.clear();
    result = {};
    shared = std::make_shared<Shared>();
    shared->session = std::move(session);
    running = true;
    future = std::async(std::launch::async, [state = shared, rgba = std::move(rgba), width, height, cleanColors,
                                             before = std::make_shared<std::vector<std::future<Output>>>(std::move(abandoned))] {
        for (std::future<Output>& old : *before) old.wait();       // aynı dosya ve aynı ekran kartı belleği için
        return work(*state, rgba, width, height, cleanColors);
    });
    abandoned.clear();
}

void SubjectJob::cancel() {
    if (!running) return;
    shared->cancelled = true;
    {
        std::lock_guard lock(shared->mutex);
        if (shared->session) shared->session->stop();
    }
    abandoned.push_back(std::move(future));
    shared.reset();         // durdurulan model yeniden kullanılmaz; iş bitince kendisi bırakılır
    running = false;
}

void SubjectJob::releaseModel() {
    if (!session) return;
    releasing = std::async(std::launch::async, [old = std::move(session)]() mutable { old.reset(); });
    session.reset();
}

bool SubjectJob::update() {
    std::erase_if(abandoned, [](const std::future<Output>& old) { return isReady(old); });
    if (!running) {
        if (session) {
            const auto now = std::chrono::steady_clock::now();
            bool release = std::chrono::duration<double>(now - lastUse).count() > KEEP_SECONDS;
            if (!release && now - lastCheck > std::chrono::milliseconds(500)) {     // başka işe yer kalmadıysa beklemez
                lastCheck = now;
                release = !session->usesProcessor() && Kcore::GpuMemory::usage().deviceFree < LOW_MEMORY;
            }
            if (release) releaseModel();
        }
        return false;
    }
    if (!isReady(future)) return false;
    Output output = future.get();
    running = false;
    ok = output.ok;
    error = std::move(output.error);
    result = std::move(output.result);
    session = std::move(shared->session);
    processor = session && session->usesProcessor();
    shared.reset();
    lastUse = std::chrono::steady_clock::now();
    return true;
}

} // namespace Kui
