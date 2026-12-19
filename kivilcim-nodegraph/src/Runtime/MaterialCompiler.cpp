#include "Runtime/MaterialCompiler.h"

#include <cuda_runtime_api.h>

namespace Knode {

MaterialCompiler::MaterialCompiler() {
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&computeMajor, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&computeMinor, cudaDevAttrComputeCapabilityMinor, device);
    worker = std::thread([this] { run(); });
}

MaterialCompiler::~MaterialCompiler() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        stopping = true;
        pending.reset();
    }
    wake.notify_all();
    if (worker.joinable()) worker.join();
    active = nullptr;
    cache.clear();
}

bool MaterialCompiler::activate(std::uint64_t hash) {
    for (auto it = cache.begin(); it != cache.end(); ++it) {
        if (it->hash != hash) continue;
        cache.splice(cache.begin(), cache, it);
        active = cache.front().program.get();
        activeHash = hash;
        return true;
    }
    return false;
}

void MaterialCompiler::request(const GeneratedMaterial& material) {
    if (material.sourceHash == requestedHash && currentStatus != Status::IDLE) return;
    requestedHash = material.sourceHash;
    if (activate(material.sourceHash)) {
        currentStatus = Status::READY;
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        pending = Job{material.sourceHash, material.source};   // önceki bekleyen istek atılır
    }
    currentStatus = Status::COMPILING;
    wake.notify_one();
}

void MaterialCompiler::update() {
    std::optional<Finished> done;
    {
        std::lock_guard<std::mutex> lock(mutex);
        done.swap(finished);
    }
    if (!done) return;

    lastMilliseconds = done->result.milliseconds;
    lastLog = done->result.log;
    if (done->hash != requestedHash) return;   // bu arada başka bir istek geldi

    if (!done->result.success) {
        currentStatus = Status::FAILED;
        return;
    }
    std::string error;
    std::unique_ptr<MaterialProgram> program = MaterialProgram::load(done->result.binary, error);
    if (!program) {
        currentStatus = Status::FAILED;
        lastLog = error;
        return;
    }
    cache.push_front({done->hash, std::move(program)});
    while (cache.size() > CACHE_SIZE) {
        if (cache.back().program.get() == active) break;
        cache.pop_back();
    }
    activate(done->hash);
    currentStatus = Status::READY;
}

void MaterialCompiler::run() {
    while (true) {
        Job job;
        {
            std::unique_lock<std::mutex> lock(mutex);
            wake.wait(lock, [this] { return stopping || pending.has_value(); });
            if (stopping) return;
            job = std::move(*pending);
            pending.reset();
        }
        CompileResult result = NvrtcCompiler::compile(job.source, computeMajor, computeMinor);
        {
            std::lock_guard<std::mutex> lock(mutex);
            finished = Finished{job.hash, std::move(result)};
        }
    }
}

} // namespace Knode
