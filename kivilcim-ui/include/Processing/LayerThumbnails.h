#ifndef KIVILCIM_UI_PROCESSING_LAYERTHUMBNAILS_H
#define KIVILCIM_UI_PROCESSING_LAYERTHUMBNAILS_H

#include "Processing/LayerStack.h"

#include <memory>
#include <unordered_map>

namespace Kui {

    // Katmanlar panelinde piksel ve metin katmanlarının küçük resmi (belgenin tamamı, saydamlığıyla).
    //
    // Dokuların sahibi bu sınıftır; her karede Layer::thumbnailTextureID'ye yazılır, bu yüzden geçmişten ya da
    // sayfa kopyasından dönen eski kimlikler çizime ulaşmaz. Küçültme GPU'da yapılır, karede en çok bir katman yenilenir.
    class LayerThumbnails {
    public:
        static constexpr int SIDE = 96;   // uzun kenar, piksel

        LayerThumbnails() = default;
        ~LayerThumbnails() { release(); }
        LayerThumbnails(const LayerThumbnails&) = delete;
        LayerThumbnails& operator=(const LayerThumbnails&) = delete;

        // Panel çizilmeden önce, her karede. now: saniye (ImGui::GetTime).
        void update(Kdata::LayerData& layers, const LayerStack& layerStack, double now);
        void release();   // GL bağlamı yaşarken

    private:
        struct Entry {
            unsigned int texture = 0;
            int width = 0;
            int height = 0;
            std::weak_ptr<const LayerStack::PixelBuffer> source;
            unsigned long long revision = 0;
            bool stale = true;
            double refreshedAt = -1.0;
        };
        static bool refresh(Entry& entry, const LayerStack::PixelBuffer& pixels, int width, int height);

        std::unordered_map<int, Entry> entries;   // katman kimliği
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_LAYERTHUMBNAILS_H
