#include "Cuda/GpuCheck.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace Kcore {

    namespace detail {
        cudaError_t probeKernelImage();   // GpuProbe.cu
    }

    namespace {

        constexpr const char* DRIVER_URL = "https://www.nvidia.com/drivers";

        struct Candidate {
            int id = 0;
            std::string name;
            int major = 0;
            int minor = 0;
            std::size_t memoryMB = 0;
            bool drivesDisplay = false;

            [[nodiscard]] int compute() const { return major * 10 + minor; }
        };

        std::string cudaVersionText(int version) {
            return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
        }

        bool readCandidate(int id, Candidate& out) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, id) != cudaSuccess) return false;
            out.id = id;
            out.name = prop.name;
            out.major = prop.major;
            out.minor = prop.minor;
            out.memoryMB = static_cast<std::size_t>(prop.totalGlobalMem) / (1024 * 1024);
            // Windows'ta (WDDM) ekranı süren kartlarda kernel zaman aşımı etkindir.
            int timeout = 0;
            cudaDeviceGetAttribute(&timeout, cudaDevAttrKernelExecTimeout, id);
            out.drivesDisplay = timeout != 0;
            return true;
        }

        void fill(GpuSelection& selection, const Candidate& candidate) {
            selection.deviceId = candidate.id;
            selection.deviceName = candidate.name;
            selection.computeMajor = candidate.major;
            selection.computeMinor = candidate.minor;
            selection.totalMemoryMB = candidate.memoryMB;
        }

        // Başarısızlıklar arasında kullanıcıya en çok şey söyleyeni seç.
        int failurePriority(GpuStatus status) {
            switch (status) {
                case GpuStatus::NO_KERNEL_IMAGE: return 3;
                case GpuStatus::INIT_FAILED: return 2;
                case GpuStatus::DEVICE_TOO_OLD: return 1;
                default: return 0;
            }
        }

    } // namespace

    GpuSelection GpuCheck::select(GpuPolicy policy, int requestedDevice) {
        GpuSelection selection;
        cudaRuntimeGetVersion(&selection.runtimeVersion);

        if (cudaDriverGetVersion(&selection.driverVersion) != cudaSuccess || selection.driverVersion == 0) {
            selection.status = GpuStatus::NO_DRIVER;
            return selection;
        }
        if (selection.driverVersion / 1000 < selection.runtimeVersion / 1000) {
            selection.status = GpuStatus::OLD_DRIVER;
            return selection;
        }

        int count = 0;
        const cudaError_t countError = cudaGetDeviceCount(&count);
        selection.deviceCount = count;
        if (countError == cudaErrorInsufficientDriver) {
            selection.status = GpuStatus::OLD_DRIVER;
            return selection;
        }
        if (countError == cudaErrorNoDevice || (countError == cudaSuccess && count <= 0)) {
            selection.deviceCount = 0;
            selection.status = GpuStatus::NO_DEVICE;
            return selection;
        }
        if (countError != cudaSuccess) {
            selection.status = GpuStatus::INIT_FAILED;
            selection.detail = cudaGetErrorString(countError);
            return selection;
        }
        if (requestedDevice >= count) {
            selection.status = GpuStatus::INVALID_REQUEST;
            selection.deviceId = requestedDevice;
            return selection;
        }

        std::vector<Candidate> candidates;
        for (int id = 0; id < count; ++id) {
            if (requestedDevice >= 0 && id != requestedDevice) continue;
            Candidate candidate;
            if (readCandidate(id, candidate)) candidates.push_back(candidate);
        }
        std::stable_sort(candidates.begin(), candidates.end(), [policy](const Candidate& a, const Candidate& b) {
            if (policy == GpuPolicy::DISPLAY_FIRST && a.drivesDisplay != b.drivesDisplay) return a.drivesDisplay;
            if (a.compute() != b.compute()) return a.compute() > b.compute();
            return a.memoryMB > b.memoryMB;
        });

        GpuSelection failure = selection;
        failure.status = GpuStatus::NO_DEVICE;
        auto remember = [&](const Candidate& candidate, GpuStatus status, const std::string& detail) {
            if (failurePriority(status) <= failurePriority(failure.status) && failure.deviceId >= 0) return;
            failure.status = status;
            failure.detail = detail;
            fill(failure, candidate);
        };

        for (const Candidate& candidate : candidates) {
            if (candidate.compute() < MIN_COMPUTE) {
                remember(candidate, GpuStatus::DEVICE_TOO_OLD, "");
                continue;
            }
            cudaError_t error = cudaSetDevice(candidate.id);
            if (error == cudaSuccess) error = cudaFree(nullptr);   // bağlamı oluştur
            if (error != cudaSuccess) {
                remember(candidate, GpuStatus::INIT_FAILED, cudaGetErrorString(error));
                cudaGetLastError();
                continue;
            }
            error = detail::probeKernelImage();
            if (error != cudaSuccess) {
                remember(candidate, error == cudaErrorNoKernelImageForDevice ? GpuStatus::NO_KERNEL_IMAGE
                                                                              : GpuStatus::INIT_FAILED,
                         cudaGetErrorString(error));
                cudaGetLastError();
                continue;
            }
            selection.status = GpuStatus::OK;
            fill(selection, candidate);
            return selection;
        }
        return failure;
    }

    std::string GpuCheck::summary(const GpuSelection& s, bool english) {
        std::string text;
        if (s.deviceId >= 0 && !s.deviceName.empty()) {
            text = s.deviceName + " (sm_" + std::to_string(s.computeMajor) + std::to_string(s.computeMinor) + ", " +
                   std::to_string(s.totalMemoryMB) + " MB)";
        }
        if (s.driverVersion > 0) {
            if (!text.empty()) text += ", ";
            text += (english ? "driver CUDA " : "sürücü CUDA ") + cudaVersionText(s.driverVersion);
        }
        return text;
    }

    std::string GpuCheck::message(const GpuSelection& s, bool english) {
        const std::string need = english
            ? "This program needs an NVIDIA graphics card with CUDA support (GeForce RTX 20 series or newer) "
              "and an up-to-date NVIDIA driver."
            : "Bu program, CUDA destekli bir NVIDIA ekran kartı (GeForce RTX 20 serisi ya da daha yeni) ve "
              "güncel bir NVIDIA sürücüsü gerektirir.";
        const std::string download = std::string(english ? "Driver download: " : "Sürücüyü indirmek için: ") + DRIVER_URL;
        const std::string card = s.deviceName + " (" + (english ? "architecture " : "mimari ") +
                                 std::to_string(s.computeMajor) + "." + std::to_string(s.computeMinor) + ")";
        const std::string runtime = cudaVersionText(s.runtimeVersion);

        switch (s.status) {
            case GpuStatus::OK:
                return (english ? "GPU: " : "GPU: ") + summary(s, english);
            case GpuStatus::NO_DRIVER:
                return (english ? "No NVIDIA graphics driver was found.\n\n"
                                : "NVIDIA ekran kartı sürücüsü bulunamadı.\n\n") + need + "\n\n" + download;
            case GpuStatus::OLD_DRIVER:
                return (english ? "Your NVIDIA driver is too old for this version.\n\nInstalled driver supports CUDA "
                                : "NVIDIA sürücünüz bu sürüm için fazla eski.\n\nYüklü sürücünün desteklediği CUDA: ") +
                       cudaVersionText(s.driverVersion) + (english ? ", required: " : ", gereken: ") + runtime +
                       (english ? " or newer.\n\nPlease update the driver.\n" : " ya da üstü.\n\nLütfen sürücüyü güncelleyin.\n") +
                       download;
            case GpuStatus::NO_DEVICE: {
                std::string text = (english ? "No NVIDIA graphics card with CUDA support was found.\n\n"
                                            : "CUDA destekli NVIDIA ekran kartı bulunamadı.\n\n") + need;
                if (std::getenv("CUDA_VISIBLE_DEVICES") != nullptr) {
                    text += english ? "\n\nNote: the CUDA_VISIBLE_DEVICES environment variable is set and may be hiding the cards."
                                    : "\n\nNot: CUDA_VISIBLE_DEVICES ortam değişkeni tanımlı; kartları gizliyor olabilir.";
                }
                return text + "\n\n" + download;
            }
            case GpuStatus::DEVICE_TOO_OLD:
                return (english ? "Your graphics card " + card + " is not supported.\n\n"
                                  "At least a GeForce RTX 20 series card (architecture 7.5) is required."
                                : "Ekran kartınız " + card + " desteklenmiyor.\n\n"
                                  "En az GeForce RTX 20 serisi (mimari 7.5) bir kart gerekir.");
            case GpuStatus::NO_KERNEL_IMAGE:
                return (english ? "This build of the program contains no GPU code for your card " + card + ".\n\n"
                                  "A development build may be running on another machine; use a distribution build "
                                  "(KIVILCIM_CUDA_DAGITIM=ON)."
                                : "Programın bu derlemesi ekran kartınız " + card + " için GPU kodu içermiyor.\n\n"
                                  "Bir geliştirme derlemesi başka bir makinede çalıştırılıyor olabilir; dağıtım "
                                  "derlemesini (KIVILCIM_CUDA_DAGITIM=ON) kullanın.");
            case GpuStatus::INVALID_REQUEST:
                return english ? "GPU " + std::to_string(s.deviceId) + " does not exist; this system has " +
                                     std::to_string(s.deviceCount) + " NVIDIA card(s) (0.." +
                                     std::to_string(s.deviceCount - 1) + ")."
                               : std::to_string(s.deviceId) + " numaralı GPU yok; sistemde " +
                                     std::to_string(s.deviceCount) + " NVIDIA kartı var (0.." +
                                     std::to_string(s.deviceCount - 1) + ").";
            case GpuStatus::INIT_FAILED:
            default:
                return (english ? "The graphics card could not be initialised"
                                : "Ekran kartı başlatılamadı") +
                       (s.deviceName.empty() ? std::string() : " (" + s.deviceName + ")") +
                       (s.detail.empty() ? std::string(".") : ": " + s.detail) + "\n\n" + download;
        }
    }

} // namespace Kcore
