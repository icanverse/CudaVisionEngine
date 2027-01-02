#ifndef KIVILCIM_UI_PROCESSING_LAYERSTACK_H
#define KIVILCIM_UI_PROCESSING_LAYERSTACK_H

#include "Cuda/CudaBuffer.cuh"
#include "Data/LayerTree.h"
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
    //   - Maskeler: belge çözünürlüğünde tek kanal 8 bit (katman ve ayar maskeleri; anahtar Kdata::PixelMask::id)
    //   - GROUP : içerik yoktur; üyeler Kdata::LayerTree kuralıyla listede grubun altındadır.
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
            std::unordered_map<int, std::shared_ptr<PixelBuffer>> masks;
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
        bool handleAction(Kdata::WorkspaceStateData& state, AdjustmentPipeline& pipeline);

        int addPixelLayer(Kdata::LayerData& layers);
        int addRetouchLayer(Kdata::LayerData& layers);   // rötuş araçlarının yazdığı piksel katmanı
        // Metin katmanı: boş (saydam) tamponla eklenir; piksel hali TextPipeline'da üretilir.
        int addTextLayer(Kdata::LayerData& layers, const Kdata::TextContent& content);
        // Şekil katmanı: metin gibi; piksel hali ShapePipeline'da üretilir.
        int addShapeLayer(Kdata::LayerData& layers, const Kdata::ShapeContent& content);
        // Akıllı nesne: piksel hali SmartObjects'te üretilir.
        int addSmartLayer(Kdata::LayerData& layers, const Kdata::SmartContent& content);
        // Işık katmanı: içerik tamponu yoktur; sonucu LightingPipeline üretir.
        int addLightLayer(Kdata::LayerData& layers, int depthLayerId, const Klight::LightingSettings& settings);
        // Materyal katmanı (içeriği MaterialPipeline birleştirmede üretir). name boşsa "Materyal".
        int addMaterialLayer(Kdata::LayerData& layers, const Kdata::MaterialLayerSettings& settings, const std::string& name = {});
        // Ayar katmanı: içeriği yoktur, ayarları altındaki her şeye uygulanır. name boşsa "Ayar katmanı".
        int addAdjustmentLayer(Kdata::LayerData& layers, const std::string& name = {});
        // Grubu üyeleriyle (alttan üste) index sırasına ekler ve seçer; kimlikler burada verilir, şekil üyelerine boş tampon açılır.
        int addGroup(Kdata::LayerData& layers, int index, int parentId, Kdata::Layer group, std::vector<Kdata::Layer> members);
        int addDepthLayer(Kdata::LayerData& layers, std::unique_ptr<Kdepth::DepthLayerDocument> document);
        bool deleteActiveLayer(Kdata::LayerData& layers);
        int duplicateActiveLayer(Kdata::LayerData& layers, AdjustmentPipeline& pipeline);
        // Seçili katmanı yeni bir gruba alır (arka plan seçiliyse boş grup). Grubun kimliği.
        int groupActiveLayer(Kdata::LayerData& layers);
        bool ungroupActiveLayer(Kdata::LayerData& layers);              // üyeler grubun yerine çıkar
        // Panelden sürükleyip bırakma ve taşıma düğmeleri. Taşındıysa true.
        bool moveLayer(Kdata::LayerData& layers, int layerId, const Kdata::LayerTree::Target& target);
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
        void replacePixels(int layerId, std::shared_ptr<PixelBuffer> pixels);   // hazır GPU tamponu (belge boyutunda)
        // Sıvılaştırmayı piksel katmanının piksellerine işler (boyamadan, kesmeden önce). Yapılacak bir şey yoksa false.
        bool bakeLiquify(Kdata::Layer& layer);
        [[nodiscard]] bool downloadPixels(int layerId, std::vector<unsigned char>& outRgba) const;
        [[nodiscard]] Kdepth::DepthLayerDocument* getDepthDocument(int layerId);
        [[nodiscard]] const Kdepth::DepthLayerDocument* getDepthDocument(int layerId) const;

        // --- Piksel maskeleri ---
        // Yeni maske; içeriği source'tan (belge boyutu, GPU) kopyalanır, source nullptr ise fill ile dolar. 0: hata.
        int createMask(Kdata::LayerData& layers, const unsigned char* source, unsigned char fill = 255);
        bool attachMask(int maskId, const unsigned char* host, int sourceWidth, int sourceHeight);
        [[nodiscard]] bool downloadMask(int maskId, std::vector<unsigned char>& out) const;
        [[nodiscard]] std::shared_ptr<const PixelBuffer> maskBuffer(int maskId) const;
        PixelBuffer* beginMaskWrite(int maskId);          // beginPixelWrite gibi: yazmadan önce kopyalar
        void markMaskChanged(int maskId) { maskRevisions[maskId] = ++maskCounter; }
        [[nodiscard]] unsigned long long maskRevision(int maskId) const;
        // Hiçbir katman ya da ayarın kullanmadığı maskeleri bırakır (geçmiş adımları kendi kopyasını tutar).
        void pruneMasks(const Kdata::LayerData& layers);

        // İçerik değiştikçe artar; birleştirme bu sayıya bakarak yeniden çalışır.
        [[nodiscard]] unsigned long long getContentRevision() const { return contentRevision; }
        void markContentChanged() { ++contentRevision; }

        // Geri alma: içerik görüntüsü ve değişiklik imzası (yapı + derinlik belgelerinin revizyonları).
        [[nodiscard]] ContentSnapshot captureContent() const;
        void restoreContent(const ContentSnapshot& snapshot);
        [[nodiscard]] std::uint64_t contentSignature() const;
        // Bütün tamponlar (LayerMemory: VRAM / RAM taşıması).
        [[nodiscard]] const std::unordered_map<int, std::shared_ptr<PixelBuffer>>& pixelMap() const { return pixelBuffers; }
        [[nodiscard]] const std::unordered_map<int, std::shared_ptr<PixelBuffer>>& maskMap() const { return maskBuffers; }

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
        std::unordered_map<int, std::shared_ptr<PixelBuffer>> maskBuffers;
        std::unordered_map<int, unsigned long long> maskRevisions;
        unsigned long long maskCounter = 0;

        int width = 0;
        int height = 0;
        unsigned long long contentRevision = 0;
        std::uint64_t structureRevision = 0;   // yalnızca katman ekle/sil/taşı ile artar
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_LAYERSTACK_H
