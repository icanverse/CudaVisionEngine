#pragma once
#include <vector>
#include <string>

namespace Kdata {

    enum class UITheme { DARK, LIGHT };
    enum class HARDWARE { CUDA, OPENCL, CPU };

    struct PreferenceData {
        bool isPreferencesChanged = false;

        // Kullanıcı Kaydı
        int userID = 0;
        std::string userName = "Admin";

        UITheme theme = UITheme::DARK;
        std::string language = "tr_TR";

        // Donanım Ayarları
        bool enableHardwareAcceleration = true;
        bool enableHardwareCuda = true;
        bool enableHardwareOpenCL = false;
        bool enableHardwareCPU = false;

        bool enableSharedMemory = true;   // ek bellek: VRAM azalınca RAM (Kcore::GpuMemory)

        // BELLEK LİMİTLERİ (MB): ram_limit ek belleğin, vram_limit tamponlarımızın sınırı
        int ram_limit = 8192;
        int vram_limit = 8192;

        // Yollar
        std::vector<std::string> recentProjectsPaths;
        std::string cache_path = "";            // boş: AppPaths::dataDirectory
        std::string default_export_path = "";   // boş: Resimler
        std::string printProfilePath;           // CMYK baskı profili (ICC); boş: Windows'un SWOP profili

        // Motor içi konfigürasyonlar
        bool enableAutoSave = true;
        int autoSaveIntervalMinutes = 10;

        // Betik dili (öneriler ve üretilen kod): 0 Türkçe, 1 İngilizce
        int scriptLanguage = 0;

        // Arayüz boyutu: 0 sıkı (Photoshop / GIMP yoğunluğu), 1 orta, 2 büyük. Ekran ölçeğiyle çarpılır.
        int interfaceSize = 0;

        // ==========================================
        // DONANIM ÖNBELLEĞİ (Sadece 1 Kez Taranıp Buraya Yazılır)
        // ==========================================
        std::string hw_cpuModel = "Bilinmiyor";
        std::string hw_gpuModel = "Bilinmiyor";
        int hw_totalRamMB = 0;
        int hw_totalVramMB = 0;
        int hw_cudaCores = 0;
    };

}