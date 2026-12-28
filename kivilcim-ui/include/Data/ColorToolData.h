#pragma once
#include "Render/ImageHistogram.h"

#include <string>

namespace Kdata {

    // Özelliklerde açık olan ayarın gördüğü görüntü: kendisinden önceki ayarlar uygulanmış katman
    // (Kui::AdjustmentPipeline yakalar). Eğri / seviye histogramı, LUT galerisi ve görüntüden sürükleme kullanır.
    struct AdjustmentInput {
        int adjustmentId = -1;
        unsigned long long revision = 0;       // içerik değiştikçe artar
        Krender::ImageHistogram histogram;
        Krender::SmallCopy image;              // satır 0 alt kenar
    };

    // Renk araçlarının (seviyeler, eğriler, renk aralıkları, LUT) arayüz durumu. Projeye kaydedilmez.
    struct ColorToolData {
        // MainUI her karede yazar; işaretçiler o kare boyunca geçerlidir (yoksa nullptr).
        const Krender::ImageHistogram* composite = nullptr;
        const AdjustmentInput* input = nullptr;

        // Görüntüden sürükleyerek ayar: açıkken tuvalde sürüklemek, tıklanan rengin aralıklarını
        // rangeGroup grubunda (ton / doygunluk / parlaklık) değiştirir.
        bool rangeDrag = false;
        int rangeGroup = 0;

        // Ayarın renk parametresini görüntüden seçme: tuvaldeki sonraki tıklama rengi bu parametreye yazar.
        int pickAdjustmentId = -1;
        std::string pickKey;                  // boş: kapalı

        // LUT galerisi: bu ayarın bu parametresini seçer.
        bool galleryOpen = false;
        int galleryAdjustmentId = -1;
        std::string galleryKey;

        // Etkin katmanın ayarlarını .cube olarak kaydetme isteği.
        bool exportRequested = false;
    };

}
