#ifndef KIVILCIM_UI_PROCESSING_LAYERSTACK_H
#define KIVILCIM_UI_PROCESSING_LAYERSTACK_H

#include "Cuda/CudaBuffer.cuh"
#include "Data/WorkspaceStateData.h"
#include "Depth/DepthLayerDocument.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace Kui {

    class AdjustmentPipeline;

    // Katmanların GPU verisi ve yapısal işlemleri.
    //
    // Kdata::LayerData katmanların tanımını (ad, sıra, görünürlük, opaklık...)
    // tutar; bu sınıf her katmanın içeriğine sahiptir:
    //   - PIXEL  : belge çözünürlüğünde RGBA8 tampon (AdjustmentPipeline::getDocumentWidth; önizleme bunu proxy'ye küçültür)
    //   - DEPTH  : Kdepth::DepthLayerDocument (derinlik haritası, hatlar, alanlar)
    //   - Arka plan içeriği AdjustmentPipeline'daki görüntüdür.
    // İçerikler shared_ptr ile tutulur: geçmiş adımları silinen bir katmanın
    // içeriğini kopyalamadan saklar ve geri getirir.
    class LayerStack {
    public:
        using PixelBuffer = Kivilcim::Core::Cuda::CudaBuffer<unsigned char>;

        // Geri alma için katman içeriklerinin anlık görüntüsü.
        struct ContentSnapshot {
            struct DepthEntry {
                std::shared_ptr<Kdepth::DepthLayerDocument> document;
                Kdepth::DepthDocumentState state;
            };
            std::unordered_map<int, std::shared_ptr<PixelBuffer>> pixels;
            std::unordered_map<int, DepthEntry> depth;
        };

        LayerStack();
        ~LayerStack();

        LayerStack(const LayerStack&) = delete;
        LayerStack& operator=(const LayerStack&) = delete;

        // Proje açılınca: katman listesini yalnızca arka planla kurar.
        void initialize(Kdata::LayerData& layers, int width, int height, unsigned int backgroundThumbnail);
        void release();

        // Bekleyen LAYER_* eylemini işler ve eylemi NONE'a çeker. İşlendiyse true.
        bool handleAction(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline);

        int addPixelLayer(Kdata::LayerData& layers);
        // Metin katmanı: boş (saydam) tamponla eklenir; piksel hali TextPipeline'da üretilir.
        int addTextLayer(Kdata::LayerData& layers, const Kdata::TextContent& content);
        // Işık katmanı: içerik tamponu yoktur; sonucu LightingPipeline üretir.
        int addLightLayer(Kdata::LayerData& layers, int depthLayerId, const Klight::LightingSettings& settings);
        // Materyal katmanı (içeriği MaterialPipeline birleştirmede üretir). name boşsa "Materyal".
        int addMaterialLayer(Kdata::LayerData& layers, const Kdata::MaterialLayerSettings& settings, const std::string& name = {});
        int addDepthLayer(Kdata::LayerData& layers, std::unique_ptr<Kdepth::DepthLayerDocument> document);
        bool deleteActiveLayer(Kdata::LayerData& layers);
        int duplicateActiveLayer(Kdata::LayerData& layers, const AdjustmentPipeline& pipeline);
        bool moveActiveLayer(Kdata::LayerData& layers, int direction);   // +1 yukarı, -1 aşağı

        // Kayıttan yükleme: tanımı hazır katmanın içeriğini bağlar.
        bool attachPixelLayer(int layerId, const unsigned char* hostRgba, int sourceWidth, int sourceHeight);
        void attachDepthLayer(int layerId, std::unique_ptr<Kdepth::DepthLayerDocument> document);

        // Katman bulunamazsa nullptr / false.
        [[nodiscard]] const unsigned char* getPixels(int layerId) const;

        // Piksel katmanının mevcut tamponu (paylaşımlı, değişmez kabul edilir).
        [[nodiscard]] std::shared_ptr<const PixelBuffer> pixelBuffer(int layerId) const;
        // Yazmadan önce kopyalar (copy-on-write): geçmiş adımları eski tamponu tutmaya
        // devam eder, katman yeni kopyayı alır. Yazılabilir kopyayı döndürür; katman yoksa nullptr.
        PixelBuffer* beginPixelWrite(int layerId);
        // Katmanın içeriğini CPU'daki RGBA8 tampondan (belge çözünürlüğü, satır 0 alt kenar)
        // yeni bir tampona yükler; tampon yoksa oluşturur. Eski tampon geçmişte kalır.
        bool replacePixels(int layerId, const unsigned char* hostRgba);
        [[nodiscard]] bool downloadPixels(int layerId, std::vector<unsigned char>& outRgba) const;
        [[nodiscard]] Kdepth::DepthLayerDocument* getDepthDocument(int layerId);
        [[nodiscard]] const Kdepth::DepthLayerDocument* getDepthDocument(int layerId) const;

        // İçerik değiştikçe artar; birleştirme bu sayıya bakarak yeniden çalışır.
        [[nodiscard]] unsigned long long getContentRevision() const { return contentRevision; }
        void markContentChanged() { ++contentRevision; }

        // Geri alma: içerik görüntüsü ve değişiklik imzası (yapı + derinlik belgelerinin revizyonları).
        [[nodiscard]] ContentSnapshot captureContent() const;
        void restoreContent(const ContentSnapshot& snapshot);
        [[nodiscard]] std::uint64_t contentSignature() const;

        [[nodiscard]] int getWidth() const { return width; }
        [[nodiscard]] int getHeight() const { return height; }

        // Katmanın kilidi veya türü yüzünden izin verilmeyen işlemler.
        [[nodiscard]] static bool canDelete(const Kdata::LayerData& layers);
        [[nodiscard]] static bool canDuplicate(const Kdata::LayerData& layers);
        [[nodiscard]] static bool canMove(const Kdata::LayerData& layers, int direction);

    private:
        int insertLayer(Kdata::LayerData& layers, Kdata::Layer layer);
        [[nodiscard]] static std::string makeUniqueName(const Kdata::LayerData& layers, const std::string& baseName);

        std::unordered_map<int, std::shared_ptr<PixelBuffer>> pixelBuffers;
        std::unordered_map<int, std::shared_ptr<Kdepth::DepthLayerDocument>> depthDocuments;

        int width = 0;
        int height = 0;
        unsigned long long contentRevision = 0;
        std::uint64_t structureRevision = 0;   // yalnızca katman ekle/sil/taşı ile artar
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_LAYERSTACK_H
