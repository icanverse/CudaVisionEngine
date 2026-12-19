#pragma once

// Başlangıçta GPU denetimi ve cihaz seçimi.
//
// Programın çalışması için CUDA 13 destekli bir NVIDIA kartı gerekir (mimari 7.5, yani
// GeForce RTX 20 serisi ve sonrası). GpuCheck::select() sürücüyü, cihazları, mimariyi ve
// programın bu kart için derlenmiş kod içerip içermediğini denetler; uygun cihazı etkin
// yapar. Sorun varsa durumu ve kullanıcıya gösterilecek iletiyi döndürür.

#include <cstddef>
#include <string>

namespace Kcore {

    enum class GpuStatus {
        OK,
        NO_DRIVER,          // NVIDIA sürücüsü yok (ya da CUDA hiç başlatılamıyor)
        OLD_DRIVER,         // sürücünün CUDA sürümü programınkinden eski
        NO_DEVICE,          // CUDA destekli NVIDIA kartı yok
        DEVICE_TOO_OLD,     // kart mimarisi 7.5'ten eski
        NO_KERNEL_IMAGE,    // program bu kartın mimarisi için derlenmemiş
        INVALID_REQUEST,    // istenen cihaz numarası yok
        INIT_FAILED         // diğer başlatma hataları
    };

    enum class GpuPolicy {
        DISPLAY_FIRST,      // arayüz: ekranı süren kart öncelikli (CUDA-OpenGL birlikte çalışır)
        MOST_CAPABLE        // başsız: en yüksek mimari, eşitse en çok bellek
    };

    struct GpuSelection {
        GpuStatus status = GpuStatus::INIT_FAILED;
        int deviceId = -1;
        int deviceCount = 0;
        std::string deviceName;
        int computeMajor = 0;
        int computeMinor = 0;
        std::size_t totalMemoryMB = 0;
        int driverVersion = 0;      // ör. 13000 = CUDA 13.0 (0: sürücü yok)
        int runtimeVersion = 0;
        std::string detail;         // CUDA hata metni (varsa)

        [[nodiscard]] bool ok() const { return status == GpuStatus::OK; }
    };

    class GpuCheck {
    public:
        static constexpr int MIN_COMPUTE = 75;   // RTX 20 (Turing)

        // Denetler, uygun cihazı seçer ve etkin yapar (cudaSetDevice + bağlam).
        // requestedDevice >= 0 ise yalnızca o cihaz denenir.
        static GpuSelection select(GpuPolicy policy, int requestedDevice = -1);

        // Kullanıcıya gösterilecek ileti (sorun yoksa kısa özet).
        static std::string message(const GpuSelection& selection, bool english = false);

        // Tek satırlık özet: "NVIDIA GeForce RTX 4070 (sm_89, 12282 MB), sürücü CUDA 13.0"
        static std::string summary(const GpuSelection& selection, bool english = false);
    };

} // namespace Kcore
