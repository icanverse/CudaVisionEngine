#ifndef KIVILCIM_UI_PROCESSING_SMARTOBJECTS_H
#define KIVILCIM_UI_PROCESSING_SMARTOBJECTS_H

#include "Data/WorkspaceStateData.h"
#include "Processing/LayerStack.h"
#include "Transform/LayerResampler.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace Kui {

    // Akıllı nesne katmanları: özgün görsel kendi çözünürlüğünde RAM'de durur, katmanın belge boyutundaki piksel hali
    // buradan üretilir. Dönüştürülen katman birleştirmede yine özgün görselden çizilir (AdjustmentPipeline).
    class SmartObjects {
    public:
        // Özgün görselin uzun kenarı en çok bu kadardır (büyüğü küçültülür).
        static constexpr int MAX_SOURCE_SIDE = 8192;

        // İçeriği değişen nesnelerin piksel halini yeniler (bkz. ShapePipeline).
        void update(Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        void reset();

        // LAYER_TO_SMART, LAYER_REPLACE_CONTENT, LAYER_RASTERIZE. Gösterilecek ileti (hata yoksa boş); işlediyse eylem NONE olur.
        std::string handleAction(Kdata::WorkspaceStateData& state, LayerStack& layerStack);

        [[nodiscard]] static bool canConvert(const Kdata::LayerData& layers);
        [[nodiscard]] static bool canReplace(const Kdata::LayerData& layers);
        [[nodiscard]] static bool canRasterize(const Kdata::LayerData& layers);

        bool convert(Kdata::Layer& layer, LayerStack& layerStack);
        // Yeni görsel eskisinin kutusuna oranını koruyarak sığdırılır; dönüşüm, maske ve ayarlar kalır.
        static void replaceContent(Kdata::Layer& layer, std::shared_ptr<const Kdata::SmartSource> source, int documentWidth, int documentHeight);
        bool rasterize(Kdata::Layer& layer, LayerStack& layerStack);

        // rgba: satır 0 alt kenar. Okunamazsa nullptr.
        [[nodiscard]] static std::shared_ptr<const Kdata::SmartSource> make(std::string name, int width, int height, std::vector<unsigned char> rgba);
        [[nodiscard]] static std::shared_ptr<const Kdata::SmartSource> load(const std::string& pathUtf8, const std::string& name);

    private:
        static constexpr std::size_t MAX_REMEMBERED_BUFFERS = 256;

        Kutil::LayerResampler resampler;
        std::unordered_map<const void*, std::uint64_t> renderedBuffers;   // tampon → içerik özeti

        // steps: yerleşimden sonra uygulanacak dönüşüm (yoksa nullptr)
        std::shared_ptr<LayerStack::PixelBuffer> draw(const Kdata::SmartContent& content, const LayerStack& layerStack,
                                                      const Kdata::Transform* step);
        static std::uint64_t contentHash(const Kdata::SmartContent& content, int width, int height);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_SMARTOBJECTS_H
