#ifndef KIVILCIM_RENDER_RENDER_KERNELPROGRAM_H
#define KIVILCIM_RENDER_RENDER_KERNELPROGRAM_H

#include "Render/AdjustmentRegistry.h"
#include "Render/CubeLut.h"

#include <array>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Krender {

    // KvParams'ın sunucu tarafındaki eşi (cihazdaki düzenle birebir).
    struct KvParamsHost {
        float values[MAX_ADJUSTMENT_PARAMETERS];
        int count;
        int offsets[MAX_ADJUSTMENT_PARAMETERS];   // tables içindeki yer; -1: sayı ya da etkisiz
        const float* tables;                      // cihazda
    };

    // Çekirdek eklentisinin (KADEME cekirdek) bir ayarı: CUDA kaynağı ilk kullanımda NVRTC ile derlenir,
    // sürücü API'siyle yüklenir ve motorun float RGB tamponunda çalıştırılır.
    //
    // Eklentiye sunulan sözleşme (kaynak "kivilcim_eklenti.cuh" başlığını içerebilir; derleyici onu verir):
    //   extern "C" __global__ void <GIRIS>(KvImage image, KvParams params)
    //   KvImage : data (yazılır), source (çekirdekten önceki kopya), width, height, channels (3)
    //   KvParams: values[32] (manifestteki parametre sırasıyla), count; eğri, renk ve LUT kvCurve,
    //             kvColor ve kvLut ile okunur (tablolar değer değişince cihaza yüklenir)
    // Izgara 16x16 bloklarla görüntüyü kaplar. Derleme hatası eklentiyi "hatalı" işaretler;
    // ayar etkisiz geçer, uygulama etkilenmez.
    class KernelProgram {
    public:
        KernelProgram(std::string pluginId, std::string adjustmentId, std::filesystem::path source, std::string entry);
        // Önceden derlenmiş ikili (canlı önizleme). Hatalar eklentiyi işaretlemez, errorText'te kalır.
        KernelProgram(std::string name, std::vector<char> binary, std::string entry);
        ~KernelProgram();

        KernelProgram(const KernelProgram&) = delete;
        KernelProgram& operator=(const KernelProgram&) = delete;

        // Derler ve yükler (ilk çağrıda). Hata: false, eklenti "hatalı".
        bool prepare();
        // Çekirdeği width x height ızgarasında verilen bağımsız değişkenlerle başlatır (GECIS).
        bool launch(int width, int height, void** arguments);

        void run(EngineFactory& engine, const AdjustmentValues& values, const std::vector<ParameterDefinition>& parameters);

        [[nodiscard]] const std::string& errorText() const { return error; }
        // Kaynağı seçili aygıt için derler; başka iş parçacığından çağrılabilir.
        static bool compileSource(const std::string& source, const std::string& name, int device, std::vector<char>& binary, std::string& log);

        // Eklentilere verilen başlığın metni (belgeleme ve test için).
        static const char* headerSource();

    private:
        bool ensureLoaded();
        bool loadBinary(const std::vector<char>& binary);
        void fail(const std::string& message);
        bool launchLocked(int width, int height, void** arguments);
        bool updateTables(const AdjustmentValues& values, const std::vector<ParameterDefinition>& parameters);

        std::string pluginId;
        std::string adjustmentId;
        std::filesystem::path source;
        std::string entry;
        std::vector<char> compiled;  // kaynak yerine hazır ikili
        std::string error;

        std::mutex mutex;
        bool attempted = false;
        bool ready = false;
        void* module = nullptr;      // CUmodule
        void* function = nullptr;    // CUfunction
        float* scratch = nullptr;    // KvImage::source
        std::size_t scratchCount = 0;
        bool scratchOnHost = false;    // ek bellekte (Kcore::GpuMemory)

        float* tables = nullptr;     // KvParams::tables
        std::size_t tableCount = 0;
        std::string tableKey;        // yüklü tabloların metinleri
        std::vector<std::shared_ptr<const CubeLut>> tableLuts;   // yüklü LUT'lar (dosya değişince yenilenir)
        std::array<int, MAX_ADJUSTMENT_PARAMETERS> tableOffsets{};
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_KERNELPROGRAM_H
