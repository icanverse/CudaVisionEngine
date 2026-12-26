#pragma once

namespace Kdata {

    struct ViewportData {
        float zoomLevel = 1.0f;         // 1.0 = %100, 2.0 = %200 vb.
        float cameraPosX = 0.0f;        // X ekseninde kaydırma (Pan)
        float cameraPosY = 0.0f;        // Y ekseninde kaydırma (Pan)

        // Yalnızca görünüm: görüntü verisi değişmez (Baz Bar döndür / aynala).
        int quarterTurns = 0;           // saat yönünün tersine 90° adım (0-3)
        bool mirrorHorizontal = false;
        bool mirrorVertical = false;
        
        // Her karede yeniden hesaplanır, kaydedilmez.
        float screenScale = 1.0f;       // bir proje pikselinin ekrandaki boyutu (gerçek piksel)
        unsigned int detailTexture = 0; // yakınlaşınca önizlemenin yerine çizilen keskin doku (0: yok)

        bool showGrid = false;          // Izgara görünürlüğü
        bool showRulers = true;         // Cetvel görünürlüğü
        bool showGuideLines = false;    // Kılavuz çizgileri
    };

}