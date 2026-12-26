#ifndef KIVILCIM_CORE_CUDA_GPUMEMORY_H
#define KIVILCIM_CORE_CUDA_GPUMEMORY_H

#include <cstddef>
#include <functional>

namespace Kcore {

    // GPU tamponlarının ortak ayırıcısı ve "ek bellek".
    //
    // Ek bellek: VRAM'de yer kalmayınca tampon sabitlenmiş sistem RAM'inden ayrılır. Bu bellek GPU'dan aynı adresle
    // okunup yazılır (PCIe üzerinden, yavaş), bu yüzden çekirdekler tamponun nerede olduğunu bilmez.
    // Sürücü VRAM dolunca hata vermez, kendisi RAM'e taşırır; bu yüzden boş yer ayırmadan önce sorulur.
    //
    // Sınırlar yalnızca CudaBuffer ve bu sınıfla ayrılan tamponları sayar (dokular ve küçük tablolar hariç).
    // 64 MB'a kadar çalışma tamponları, yer bitince sınırı en çok 256 MB aşarak VRAM'de kalabilir.
    // İş parçacıklarından çağrılabilir. Ortam değişkeni KIVILCIM_VRAM_SINIRI_MB VRAM sınırını sabitler ve bu payı
    // kapatır (sınama: her şey RAM'den).
    class GpuMemory {
    public:
        struct Limits {
            bool extraMemory = true;       // kapalıysa RAM kullanılmaz; VRAM sınırı yalnızca geri alma geçmişini kısar
            std::size_t deviceBytes = 0;   // 0: kartın tamamı
            std::size_t hostBytes = 0;     // 0: sistem RAM'inin yarısı
            bool operator==(const Limits&) const = default;
        };

        struct Usage {
            std::size_t deviceBytes = 0;    // bizim VRAM tamponlarımız
            std::size_t hostBytes = 0;      // ek bellek
            std::size_t deviceFree = 0;     // kartta boş (bütün programlardan sonra)
            std::size_t deviceTotal = 0;
            std::size_t deviceLimit = 0;    // etkin sınırlar (0 değil)
            std::size_t hostLimit = 0;
        };

        struct Block {
            void* pointer = nullptr;
            bool onHost = false;
        };

        static void setLimits(const Limits& limits);
        [[nodiscard]] static Limits limits();
        [[nodiscard]] static Usage usage();

        // Yer yoksa: önce boşaltıcı çağrılır, sonra RAM denenir. İkisi de olmazsa Core::Cuda::CudaException.
        [[nodiscard]] static Block allocate(std::size_t bytes);
        // Yalnızca istenen yerden; olmazsa (sınır, yer) pointer nullptr.
        [[nodiscard]] static Block allocateOn(bool host, std::size_t bytes);
        static void release(void* pointer, std::size_t bytes, bool onHost) noexcept;

        // Sınıra ve boş belleğe göre VRAM'de ayrılabilecek bayt (dokular ve ekran için pay bırakılır).
        [[nodiscard]] static std::size_t deviceRoom();
        [[nodiscard]] static std::size_t hostRoom();
        // bytes kadar yer var mı; yoksa boşaltıcıyla açmayı dener (yalnızca boşaltıcının iş parçacığında).
        static bool makeRoom(std::size_t bytes);

        // Boşaltıcı: istenen kadar VRAM'i boşaltmaya çalışır, boşaltılan baytı döndürür. Kaydeden iş parçacığında
        // çağrılır (başka parçacıktaki ayırmalar doğrudan RAM'e düşer).
        static void setReclaimer(std::function<std::size_t(std::size_t)> reclaimer);

        // Sistem RAM'i (bayt; okunamazsa 0).
        [[nodiscard]] static std::size_t systemMemory(std::size_t* available = nullptr);
    };

} // namespace Kcore

#endif // KIVILCIM_CORE_CUDA_GPUMEMORY_H
