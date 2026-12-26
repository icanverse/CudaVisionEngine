#include "Cuda/GpuMemory.h"

#include "Cuda/CudaError.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <thread>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace Kcore {

namespace {

constexpr std::size_t MEGABYTE = std::size_t{1} << 20;
// Bundan küçük tamponlar için boş yer sorulmaz (sayıları çok, etkileri az).
constexpr std::size_t SMALL_BYTES = MEGABYTE;
// Dokulara, ekrana ve sürücüye bırakılan VRAM.
constexpr std::size_t DEVICE_RESERVE = 384 * MEGABYTE;
// Yer bitince orta boy çalışma tamponları (maske, döşeme, çözücü) bu payı kullanır: yinelemeli çekirdekler RAM'den
// yüzlerce kat yavaşlıyordu. Pay hem ayrılmış yerden hem kullanıcı sınırının üstünden sayılır ve bununla sınırlıdır.
constexpr std::size_t WORKING_BYTES = 64 * MEGABYTE;
constexpr std::size_t WORKING_SHARE = 256 * MEGABYTE;
// Sabitlenmiş bellek diske taşınamaz: sistemde her zaman bu kadar boş RAM kalır.
constexpr std::size_t HOST_RESERVE = 2048 * MEGABYTE;

std::mutex mutex;
GpuMemory::Limits current;
std::function<std::size_t(std::size_t)> reclaim;
std::thread::id reclaimThread;
bool reclaiming = false;
bool overflowReported = false;
std::atomic<std::size_t> deviceUsed{0};
std::atomic<std::size_t> hostUsed{0};

// Sınama: KIVILCIM_VRAM_SINIRI_MB ayarlardan önce gelir.
std::size_t forcedDeviceLimit() {
    static const std::size_t value = [] {
        const char* text = std::getenv("KIVILCIM_VRAM_SINIRI_MB");
        return text != nullptr ? static_cast<std::size_t>(std::strtoull(text, nullptr, 10)) * MEGABYTE : std::size_t{0};
    }();
    return value;
}

void readDevice(std::size_t& freeBytes, std::size_t& totalBytes) {
    if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) {
        cudaGetLastError();
        freeBytes = totalBytes = 0;
    }
}

std::size_t effectiveHostLimit(const GpuMemory::Limits& limits) {
    if (!limits.extraMemory) return 0;
    return limits.hostBytes > 0 ? limits.hostBytes : GpuMemory::systemMemory() / 2;
}

// Yer kalmamışken bu tampon çalışma payından VRAM'de kalabilir mi?
bool fitsWorkingShare(std::size_t bytes) {
    if (bytes > WORKING_BYTES || forcedDeviceLimit() > 0) return false;
    std::size_t freeBytes = 0, totalBytes = 0;
    readDevice(freeBytes, totalBytes);
    if (freeBytes < bytes + (DEVICE_RESERVE - WORKING_SHARE)) return false;
    const std::size_t limit = GpuMemory::limits().deviceBytes;
    return limit == 0 || deviceUsed.load() + bytes <= limit + WORKING_SHARE;
}

} // namespace

void GpuMemory::setLimits(const Limits& limits) {
    std::lock_guard lock(mutex);
    current = limits;
}

GpuMemory::Limits GpuMemory::limits() {
    std::lock_guard lock(mutex);
    Limits result = current;
    if (forcedDeviceLimit() > 0) result.deviceBytes = forcedDeviceLimit();
    return result;
}

GpuMemory::Usage GpuMemory::usage() {
    const Limits active = limits();
    Usage result;
    result.deviceBytes = deviceUsed.load();
    result.hostBytes = hostUsed.load();
    readDevice(result.deviceFree, result.deviceTotal);
    result.deviceLimit = active.deviceBytes > 0 ? std::min(active.deviceBytes, std::max(result.deviceTotal, MEGABYTE)) : result.deviceTotal;
    result.hostLimit = effectiveHostLimit(active);
    return result;
}

std::size_t GpuMemory::deviceRoom() {
    std::size_t freeBytes = 0, totalBytes = 0;
    readDevice(freeBytes, totalBytes);
    std::size_t room = freeBytes > DEVICE_RESERVE ? freeBytes - DEVICE_RESERVE : 0;
    if (const std::size_t limit = limits().deviceBytes; limit > 0) {
        const std::size_t used = deviceUsed.load();
        room = std::min(room, limit > used ? limit - used : 0);
    }
    return room;
}

std::size_t GpuMemory::hostRoom() {
    const std::size_t limit = effectiveHostLimit(limits());
    const std::size_t used = hostUsed.load();
    if (used >= limit) return 0;
    std::size_t available = 0;
    systemMemory(&available);
    return std::min(limit - used, available > HOST_RESERVE ? available - HOST_RESERVE : 0);
}

GpuMemory::Block GpuMemory::allocateOn(bool host, std::size_t bytes) {
    Block block;
    if (bytes == 0) return block;
    if (host ? hostRoom() < bytes : bytes >= SMALL_BYTES && deviceRoom() < bytes) return block;
    const cudaError_t error = host ? cudaHostAlloc(&block.pointer, bytes, cudaHostAllocDefault) : cudaMalloc(&block.pointer, bytes);
    if (error != cudaSuccess) {
        cudaGetLastError();
        return Block{};
    }
    block.onHost = host;
    (host ? hostUsed : deviceUsed) += bytes;
    return block;
}

bool GpuMemory::makeRoom(std::size_t bytes) {
    std::size_t room = deviceRoom();
    if (room >= bytes) return true;
    std::function<std::size_t(std::size_t)> callback;
    {
        std::lock_guard lock(mutex);
        // Boşaltıcı RAM'den yer ayırır; kendini yeniden çağırmaz.
        if (!reclaim || reclaiming || reclaimThread != std::this_thread::get_id()) return false;
        reclaiming = true;
        callback = reclaim;
    }
    struct Release {
        ~Release() {
            std::lock_guard lock(mutex);
            reclaiming = false;
        }
    } release;
    callback(bytes - room);
    return deviceRoom() >= bytes;
}

GpuMemory::Block GpuMemory::allocate(std::size_t bytes) {
    if (bytes >= SMALL_BYTES && limits().extraMemory && !makeRoom(bytes) && !fitsWorkingShare(bytes)) {
        if (const Block block = allocateOn(true, bytes); block.pointer != nullptr) {
            bool report = false;
            {
                std::lock_guard lock(mutex);
                report = !std::exchange(overflowReported, true);
            }
            if (report) std::cout << "[GpuMemory] VRAM doldu, ek bellek (RAM) kullaniliyor\n";
            return block;
        }
        // RAM de dolu: son çare sürücünün kendi taşması.
    }

    Block block;
    cudaError_t error = cudaMalloc(&block.pointer, bytes);
    if (error == cudaSuccess) {
        deviceUsed += bytes;
        return block;
    }
    cudaGetLastError();
    if (limits().extraMemory) {
        if (const Block host = allocateOn(true, bytes); host.pointer != nullptr) return host;
    }
    Kivilcim::Core::Cuda::throwIfFailed(error, "GpuMemory::allocate");
    return Block{};
}

void GpuMemory::release(void* pointer, std::size_t bytes, bool onHost) noexcept {
    if (pointer == nullptr) return;
    if (onHost) {
        cudaDeviceSynchronize();   // cudaFree gibi: süren çekirdek belleği kullanıyor olabilir
        cudaFreeHost(pointer);
        hostUsed -= bytes;
    } else {
        cudaFree(pointer);
        deviceUsed -= bytes;
    }
}

void GpuMemory::setReclaimer(std::function<std::size_t(std::size_t)> reclaimer) {
    std::lock_guard lock(mutex);
    reclaim = std::move(reclaimer);
    reclaimThread = std::this_thread::get_id();
}

std::size_t GpuMemory::systemMemory(std::size_t* available) {
    if (available != nullptr) *available = 0;
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return 0;
    if (available != nullptr) *available = static_cast<std::size_t>(status.ullAvailPhys);
    return static_cast<std::size_t>(status.ullTotalPhys);
#else
    const long page = sysconf(_SC_PAGESIZE);
    if (available != nullptr) *available = static_cast<std::size_t>(std::max(sysconf(_SC_AVPHYS_PAGES), 0L)) * page;
    return static_cast<std::size_t>(std::max(sysconf(_SC_PHYS_PAGES), 0L)) * page;
#endif
}

} // namespace Kcore
