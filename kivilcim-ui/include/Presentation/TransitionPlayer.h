#pragma once

#include "Data/PageData.h"
#include "Data/RegionData.h"
#include "Render/TransitionRegistry.h"

#include <memory>
#include <vector>

class CudaDynamicTexture;

namespace Kui {

    // İki sayfa görüntüsü arasında geçiş karesi çizer ve OpenGL dokusu olarak verir (F5 gösterimi ve geçiş
    // seçicisinin önizlemesi). Görüntüler ekrandaki dokulardan kopyalanır: sayfa değişince eski sayfanın dokusu
    // kaybolsa da geçiş sürer. Ana OpenGL bağlamında, arayüz iş parçacığında kullanılır.
    class TransitionPlayer {
    public:
        using Slot = Krender::TransitionRenderer::Slot;

        TransitionPlayer();
        ~TransitionPlayer();
        TransitionPlayer(const TransitionPlayer&) = delete;
        TransitionPlayer& operator=(const TransitionPlayer&) = delete;

        // Dokuyu (satır 0 alt kenar) kopyalar. pageWidth / Height: sayfanın kırpılmamış boyutu (oran için);
        // crop: gösterilen bölge (y aşağı). Hata: false.
        bool capture(Slot slot, unsigned int texture, float pageWidth, float pageHeight, const Kdata::CropData* crop = nullptr);
        bool captureBlack(Slot slot);
        // RGBA 8 bit, satır 0 alt kenar.
        bool captureImage(Slot slot, const unsigned char* rgba, int width, int height);

        // width x height kareyi çizer; doku kimliği (satır 0 alt kenar), hata: 0.
        unsigned int render(const Krender::TransitionDefinition& definition, const Kdata::PageTransition& settings,
                            float progress, int width, int height);
        // Aynı kare belleğe (küçük düğüm önizlemeleri; sayfa kırpması uygulanmaz). RGBA 8 bit, satır 0 alt kenar.
        bool renderPixels(const Krender::TransitionDefinition& definition, const Kdata::PageTransition& settings,
                          float progress, int width, int height, std::vector<unsigned char>& rgba);
        void release();

    private:
        struct Source {
            float left = 0.0f, bottom = 0.0f, right = 1.0f, top = 1.0f;   // dokudaki bölge (v yukarı)
            float width = 16.0f, height = 9.0f;                           // bölgenin görünen boyutu
        };
        std::unique_ptr<Krender::TransitionRenderer> renderer;
        std::unique_ptr<CudaDynamicTexture> target;
        std::vector<unsigned char> pixels;
        Source sources[2];
    };

    // Sayfanın geçişinin tanımı; seçilmemişse ya da eklentisi kurulu değilse nullptr.
    const Krender::TransitionDefinition* transitionOf(const Kdata::PageData& page);

} // namespace Kui
