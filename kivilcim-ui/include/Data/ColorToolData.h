#pragma once
#include "Render/ImageHistogram.h"

#include <string>
#include <vector>

namespace Kdata {

    // Özelliklerde açık olan ayarın gördüğü görüntü: kendisinden önceki ayarlar uygulanmış katman
    // (Kui::AdjustmentPipeline yakalar). Eğri / seviye histogramı, LUT galerisi ve görüntüden sürükleme kullanır.
    struct AdjustmentInput {
        int adjustmentId = -1;
        unsigned long long revision = 0;       // içerik değiştikçe artar
        Krender::ImageHistogram histogram;
        Krender::SmallCopy image;              // satır 0 alt kenar

        // Derinlik kullanan ayarda (bulanıklık, sis) görüntünün derinliği: 1 yakın, 0 uzak; satır 0 alt kenar. Diğerlerinde boş.
        std::vector<float> depth;
        int depthWidth = 0;
        int depthHeight = 0;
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

        // Ayarın parametresini görüntüden seçme: tuvaldeki sonraki tıklama rengi (renk parametresi) ya da oradaki
        // derinliği (derinlikli ayarın odağı) bu parametreye yazar.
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
