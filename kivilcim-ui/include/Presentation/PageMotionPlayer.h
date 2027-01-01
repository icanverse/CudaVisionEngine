#pragma once

#include "Data/PageData.h"
#include "Depth/ParallaxPhoto.h"

#include <memory>

class CudaDynamicTexture;

namespace Kdata {
    struct WorkspaceStateData;
}

namespace Kui {

    class AdjustmentPipeline;
    class LayerStack;

    // Hareketli fotoğrafı gösterimde oynatır. Derinlik fiziksel katmandan, yoksa otomatik haritadan gelir. En üstteki
    // metin ve şekil katmanları fotoğrafla birlikte oynamaz, yerinde durur.
    class PageMotionPlayer {
    public:
        PageMotionPlayer();
        ~PageMotionPlayer();

        // Açık sayfanın görüntüsünü hazırlar (bir kez). Hata: false; sayfa hareketsiz gösterilir.
        bool prepare(const Kdata::WorkspaceStateData& state, AdjustmentPipeline& pipeline, const LayerStack& layerStack);
        // seconds: sayfanın başından beri. Doku (satır 0 alt kenar, sayfanın önizleme boyutu); hata: 0.
        unsigned int render(const Kdata::PageMotion& motion, double seconds);
        void release();

        [[nodiscard]] static Kdepth::ParallaxCamera cameraAt(const Kdata::PageMotion& motion, double seconds);

        // Dosyadaki ad; bilinmiyorsa parse false döner.
        [[nodiscard]] static const char* keyword(Kdata::PageMotionKind kind);
        static bool parse(const std::string& word, Kdata::PageMotionKind& kind);

        // Sayfa menüsündeki seçenekler (tür, güç, süre, oynat).
        static void menuItems(Kdata::WorkspaceStateData& state, int pageIndex);

    private:
        Kdepth::ParallaxPhoto photo;
        std::unique_ptr<CudaDynamicTexture> target;
    };

} // namespace Kui
