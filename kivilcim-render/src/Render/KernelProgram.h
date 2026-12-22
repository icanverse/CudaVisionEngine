#ifndef KIVILCIM_RENDER_RENDER_KERNELPROGRAM_H
#define KIVILCIM_RENDER_RENDER_KERNELPROGRAM_H

#include "Render/AdjustmentRegistry.h"

#include <filesystem>
#include <mutex>
#include <string>

namespace Krender {

    // Çekirdek eklentisinin (KADEME cekirdek) bir ayarı: CUDA kaynağı ilk kullanımda NVRTC ile derlenir,
    // sürücü API'siyle yüklenir ve motorun float RGB tamponunda çalıştırılır.
    //
    // Eklentiye sunulan sözleşme (kaynak "kivilcim_eklenti.cuh" başlığını içerebilir; derleyici onu verir):
    //   extern "C" __global__ void <GIRIS>(KvImage image, KvParams params)
    //   KvImage : data (yazılır), source (çekirdekten önceki kopya), width, height, channels (3)
    //   KvParams: values[16] (manifestteki PARAMETRE sırasıyla), count
    // Izgara 16x16 bloklarla görüntüyü kaplar. Derleme hatası eklentiyi "hatalı" işaretler;
    // ayar etkisiz geçer, uygulama etkilenmez.
    class KernelProgram {
    public:
        KernelProgram(std::string pluginId, std::string adjustmentId, std::filesystem::path source, std::string entry);
        ~KernelProgram();

        KernelProgram(const KernelProgram&) = delete;
        KernelProgram& operator=(const KernelProgram&) = delete;

        // Derler ve yükler (ilk çağrıda). Hata: false, eklenti "hatalı".
        bool prepare();
        // Çekirdeği width x height ızgarasında verilen bağımsız değişkenlerle başlatır (GECIS).
        bool launch(int width, int height, void** arguments);

        void run(EngineFactory& engine, const AdjustmentValues& values, int parameterCount);

        // Eklentilere verilen başlığın metni (belgeleme ve test için).
        static const char* headerSource();

    private:
        bool ensureLoaded();
        bool launchLocked(int width, int height, void** arguments);

        std::string pluginId;
        std::string adjustmentId;
        std::filesystem::path source;
        std::string entry;

        std::mutex mutex;
        bool attempted = false;
        bool ready = false;
        void* module = nullptr;      // CUmodule
        void* function = nullptr;    // CUfunction
        float* scratch = nullptr;    // KvImage::source
        std::size_t scratchCount = 0;
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_KERNELPROGRAM_H
