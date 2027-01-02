#ifndef KIVILCIM_UI_PROCESSING_ADJUSTMENTPIPELINE_H
#define KIVILCIM_UI_PROCESSING_ADJUSTMENTPIPELINE_H

#include "Cuda/CudaBuffer.cuh"
#include "Data/ColorToolData.h"
#include "Data/LayerData.h"
#include "Data/ToolData.h"
#include "Import/ImageReader.h"
#include "Mask/SelectionMask.h"
#include "Render/ImageAnalysis.h"
#include "Style/LayerStyleRenderer.h"
#include "Transform/LayerResampler.h"
#include "Transform/WarpSampler.h"

#include <cstdint>
#include <memory>

namespace Kutil { class TextRasterizer; }
namespace Krender { class ColorProfile; }
#include <string>
#include <unordered_map>
#include <vector>

class EngineFactory;
namespace Kdepth { class DepthMap; class DepthLayerDocument; }
class CudaDynamicTexture;

namespace Kui {

    class LayerStack;
    class LightingPipeline;
    class MaterialPipeline;

    // Çalışma alanındaki tahribatsız ayar hattı.
    //
    // Proje açılınca görsel bir kez okunur, uzun kenarı en fazla maxProxySide
    // olacak şekilde küçültülür ve bayt hali VRAM'de saklanır (orijinal proxy).
    // AdjustmentContext her değiştiğinde zincir bu orijinalden yeniden çalışır,
    // sonuç doğrudan CUDA-GL dokusuna yazılır; CPU'ya kopya yapılmaz.
    //
    // Zincir sırası:
    // Ayarlar katmana aittir (Kdata::Layer::adjustments, katmanlar panelinde alt
    // öğe). Maskeli ayar (seçimden) yalnızca maskenin seçtiği yerde etkilidir:
    // ayar öncesi görüntü saklanır, ayar uygulanır, maskeyle geri karıştırılır. Her katmanın görünür ayarları liste sırasıyla uygulanır; bir ayarın
    // kendi içindeki sırası:
    //   RGB : pozlama → sıcaklık → ton (yeşil-macenta) → parlaklık → kontrast → gölge/ışık → gama
    //   HSV : ton açısı → doygunluk → açıklık
    //   RGB : bulanıklık → netlik
    // Etkisiz değerdeki adımlar atlanır.
    //
    // Arka plan: değişmeyen proxy + arka planın ayarları → backgroundRgb.
    // Piksel katmanı: katmanın RGBA8 içeriği + kendi ayarları → katman önbelleği
    // (alfa korunur). Ayarları olmayan katman doğrudan birleştirilir.
    // Sonra hepsi opaklık ve karışım moduyla GPU'da birleştirilip dokuya yazılır.
    // Fiziksel (DEPTH) katmanlar birleştirmeye girmez; ışıklandırma verisidir.
    // Materyal katmanı o ana kadarki birleşimden RGBA8 bir katman üretir (MaterialPipeline)
    // ve piksel katmanı gibi opaklık / karışım moduyla birleştirilir.
    //
    // Ağaç: gruplar (Kdata::LayerTree) iç içe birleştirilir. Geçirgen grubun üyeleri doğrudan alttakilerle
    // karışır (opaklık / maske varsa grup öncesi görüntüyle karıştırılır); ayarı ya da başka bir karışım modu
    // olan grup saydam bir ara tamponda birleşip tek katman gibi bindirilir. Kırpılmış katmanlar tabanlarıyla
    // birlikte ara tamponda, tabanın alfası korunarak birleşir. Ara tamponlar bu hattın boyutunda float RGBA'dır.
    //
    // Dönüşüm (Layer::transform ve grupların dönüşümleri): katman belge çözünürlüğündeki piksellerinden doğrudan bu hattın
    // boyutuna tek örneklemeyle dönüştürülür (Kutil::LayerResampler); maskeleri de aynı dönüşümden geçer. Ayarlar
    // dönüştürülmüş görüntüye uygulanır. Metin büyütülüyorsa daha yüksek çözünürlükte yeniden çizilir.
    //
    // Belge çözünürlüğü: kaynağın kendi boyutu (uzun kenar en çok MAX_DOCUMENT_SIDE). Piksel / metin
    // katmanları ve seçim maskesi bu boyutta saklanır (LayerStack); önizleme proxy boyutunda üretilir,
    // katmanlar GPU'da proxy'ye küçültülür (OperationWrapper::resizeRgba8).
    //
    // Ekransız mod (offscreen = true): GL dokusu kurulmaz; dışa aktarma için aynı belge
    // herhangi bir çözünürlükte (ör. kaynağın tam boyutunda) üretilir. Belge bu boyuttan küçükse
    // (MAX_DOCUMENT_SIDE sınırı) katmanlar büyütülür, metin katmanları bu boyutta yeniden çizilir.
    class AdjustmentPipeline {
    public:
        static constexpr int DEFAULT_PROXY_SIDE = 2048;
        // Kaynak hangi boyutta olursa olsun küçültmeden yüklemek için maxProxySide.
        static constexpr int FULL_RESOLUTION = 1 << 30;
        // Katmanların saklandığı belge çözünürlüğünün uzun kenar sınırı (VRAM: 8192x5461 RGBA8 ~ 179 MB / katman).
        static constexpr int MAX_DOCUMENT_SIDE = 8192;

        explicit AdjustmentPipeline(bool offscreen = false);
        ~AdjustmentPipeline();

        AdjustmentPipeline(const AdjustmentPipeline&) = delete;
        AdjustmentPipeline& operator=(const AdjustmentPipeline&) = delete;

        // Okunmuş, çalışma uzayına (sRGB) çevrilmiş ve sığdırılmış görsel.
        struct DecodedImage {
            std::string path;
            Kio::FloatImage image;
            int sourceWidth = 0;
            int sourceHeight = 0;
        };
        // Yalnızca CPU'da çalışır; başka iş parçacığından çağrılabilir.
        static bool decode(const std::string& imagePath, int maxProxySide, DecodedImage& decoded);
        bool loadDecoded(const DecodedImage& decoded);

        // Görseli okuyup proxy'yi VRAM'e yükler. Önceki kaynak serbest bırakılır.
        bool loadSource(const std::string& imagePath, int maxProxySide = DEFAULT_PROXY_SIDE);

        // Görseli olmayan (düz renkli tuval) proje için proxy oluşturur.
        bool loadSolidColor(int canvasWidth, int canvasHeight, const float rgb[3],
                            int maxProxySide = DEFAULT_PROXY_SIDE);

        // Işık katmanlarının sonuçları buradan okunur (birleştirmede altındakileri aydınlatır).
        void setLightingSource(const LightingPipeline* source) { lightingSource = source; }
        // Materyal katmanlarının sonucu buradan üretilir (birleştirmede o ana kadarki birleşimden).
        void setMaterialSource(MaterialPipeline* source) { materialSource = source; }

        // Tüm GPU kaynaklarını bırakır.
        void release();

        // Katmanlar veya ayarları son çizimden farklıysa yeniden işler. Doku güncellendiyse true.
        bool render(const Kdata::LayerData& layers, const LayerStack& layerStack);

        // Ayarlanmış arka plan (float RGB, proxy boyutu). render() çağrılmadıysa nullptr.
        [[nodiscard]] const float* getAdjustedRgb() const;
        // Değişmeyen proxy (VRAM'de RGB8, satır 0 alt kenar). Derinlik tahmini için; işleme float kaynaktan yapılır.
        [[nodiscard]] const unsigned char* getSourcePixels() const { return sourcePixels.data(); }
        // Kaynağın dosyadaki bit derinliği (8 / 16) ve gömülü ICC profili (yoksa boş).
        [[nodiscard]] int getSourceBits() const { return sourceBits; }
        [[nodiscard]] const std::vector<unsigned char>& getSourceIcc() const { return sourceIcc; }

        // Ekran (monitör) profili: sRGB değilse önizleme GPU'da bu profile çevrilir; dışa aktarma etkilenmez.
        // nullptr ya da sRGB eşdeğeri dönüşümü kapatır.
        void setDisplayProfile(const Krender::ColorProfile* profile);
        // Baskı önizlemesi (Krender::PrintProof::table; boş: kapalı). warnAbove > 0: renk farkı bunu aşan yer gri. Yalnızca ekran.
        void setPrintProof(const std::vector<float>& table, float warnAbove);

        // Birleştirilmiş görüntüyü CPU'ya kopyalar (float RGBA 0-1, proxy boyutu, satır 0 alt kenar).
        bool readComposite(std::vector<float>& rgba) const;

        // Birleştirilmiş önizlemenin normalize (y aşağı) noktadaki rengi, side × side pikselin ortalaması (sRGB).
        bool readColor(float x, float y, int side, float rgb[3]) const;

        [[nodiscard]] bool isReady() const;
        [[nodiscard]] unsigned int getTextureId() const;
        [[nodiscard]] int getProxyWidth() const { return proxyWidth; }
        [[nodiscard]] int getProxyHeight() const { return proxyHeight; }
        [[nodiscard]] int getOriginalWidth() const { return originalWidth; }
        [[nodiscard]] int getOriginalHeight() const { return originalHeight; }
        // Katmanların ve seçim maskesinin saklandığı belge çözünürlüğü.
        [[nodiscard]] int getDocumentWidth() const { return documentWidth; }
        [[nodiscard]] int getDocumentHeight() const { return documentHeight; }

        // Özellikler panelinde açık olan ayar: onun gördüğü görüntü (kendisinden önceki ayarlar uygulanmış)
        // yakalanır. Eğri / seviye histogramı, LUT galerisi ve görüntüden sürükleme bunu kullanır. -1: yok.
        // render()'dan önce çağrılır.
        void watchAdjustment(int adjustmentId) { watchedAdjustment = adjustmentId; }
        // İzlenen ayarın girişi; henüz yoksa nullptr.
        [[nodiscard]] const Kdata::AdjustmentInput* getAdjustmentInput() const {
            return watchedAdjustment >= 0 && input.adjustmentId == watchedAdjustment ? &input : nullptr;
        }
        // Birleştirilmiş görüntünün histogramı; görüntü değiştiyse o an hesaplanır. Yoksa nullptr.
        const Krender::ImageHistogram* compositeHistogram();

        // Seçili katmanın şu anki görünümünün (kendi ayarları uygulanmış, önizleme boyutunda) ölçümü. Seçim varsa
        // yalnızca seçili alan sayılır. Ölçülemezse valid = false. render()'dan sonra çağrılır.
        [[nodiscard]] Krender::ImageAnalysis analyzeActiveLayer(const Kdata::LayerData& layers, const LayerStack& layerStack,
                                                                const std::vector<Kutil::SelectionShape>& selection);

        // Ayarlanmış arka plan (float RGB, satır 0 alt kenar) istenen boyutta. Proxy boyutundaysa
        // getAdjustedRgb(); değilse kaynak bu boyutta ekransız bir hatta yeniden işlenir (önbellekli,
        // ayarlar değişince yenilenir). Pano, arka plandan belge çözünürlüğünde kopyalamak için kullanır.
        // İşaretçi bir sonraki çağrıya kadar geçerlidir; başarısızsa nullptr.
        const float* adjustedBackgroundAt(const Kdata::LayerData& layers, int width, int height);

        // Araçların renk okuduğu görüntü, belge çözünürlüğünde RGBA8 (satır 0 alt kenar). LAYER_AND_BELOW ve LAYER seçili
        // katmana göredir; orada rötuş katmanı opaklıksız ve ayarsız (yazıldığı gibi) görünür.
        bool sampleAt(const Kdata::LayerData& layers, const LayerStack& layerStack, Kdata::SampleScope scope,
                      Kivilcim::Core::Cuda::CudaBuffer<unsigned char>& rgba);
        // Son render'daki sahnenin derinliği: fiziksel katman, yoksa fotoğraftan kestirilen; hata: nullptr.
        [[nodiscard]] const Kdepth::DepthMap* sceneDepth() { return adjustmentDepth(); }
        // Belge çözünürlüğündeki yardımcı hattı bırakır (gerekince yeniden kurulur).
        void releaseDocumentPipeline() { documentBackground.reset(); }

    private:
        static constexpr int CHANNELS = 3;

        // Birleştirmeyi etkileyen katman özellikleri; değişince yeniden birleştirilir.
        struct LayerSignature {
            int id;
            bool visible;
            float opacity;
            int blendMode;
            int type;
            std::uint64_t adjustments;
            int parentId;
            bool clipped;
            Kdata::PixelMask mask;
            unsigned long long maskRevision;
            Kdata::Transform transform;
            std::uint64_t liquify;
            std::uint64_t styles;
            bool operator==(const LayerSignature&) const = default;
        };

        struct ScaledLayer {
            Kivilcim::Core::Cuda::CudaBuffer<unsigned char> pixels;   // bu hattın boyutunda RGBA8
            unsigned long long revision = ~0ULL;
            const unsigned char* source = nullptr;   // ölçeklendiği katman tamponu (kopyala-yaz sonrası değişir)
            std::uint64_t transform = 0;             // dönüşüm zincirinin imzası (0: yok)
            std::uint64_t liquify = 0;               // sıvılaştırmanın sürümü (0: yok)
        };

        struct ScaledMask {
            Kivilcim::Core::Cuda::CudaBuffer<unsigned char> pixels;   // bu hattın boyutunda 8 bit
            unsigned long long revision = 0;
            std::uint64_t transform = 0;
        };

        // Büyütülen metnin yüksek çözünürlüklü kaynağı.
        struct DetailedLayer {
            Kivilcim::Core::Cuda::CudaBuffer<unsigned char> pixels;
            const unsigned char* source = nullptr;
            unsigned long long revision = ~0ULL;
            int factor = 0;
            int width = 0;                  // yalnızca içeriğin bölgesi (Kutil::LayerDetail)
            int height = 0;
            Kutil::LayerTransform placement;
            std::uint64_t smart = 0;        // akıllı nesnenin özgün görseli (Kdata::SmartSource::serial)
        };

        struct AdjustedLayer {
            Kivilcim::Core::Cuda::CudaBuffer<unsigned char> pixels;   // ayarlanmış RGBA8
            std::uint64_t signature = 0;
        };

        // Belge çözünürlüğündeki ekransız hattı kurar (kaynak aynı); kurulamazsa false.
        bool ensureDocumentPipeline(int width, int height);
        bool uploadSource(const float* pixels, int width, int height, int sourceWidth, int sourceHeight);
        // Motorun güncel görüntüsüne (float RGB) ayar listesini uygular.
        // chain: ayar maskelerinin dönüşümü (katmanınki).
        // coverage: katmanın RGBA8'i (yakalanan histogramda saydam pikseller sayılmaz); contentKey: imzası.
        void applyAdjustments(const std::vector<Kdata::LayerAdjustment>& adjustments, const Kutil::TransformChain& chain,
                              const unsigned char* coverage = nullptr, std::uint64_t contentKey = 0);
        // İzlenen ayar bu listede ve girişi değiştiyse onun girişinin imzası; yoksa 0.
        [[nodiscard]] std::uint64_t pendingCapture(const std::vector<Kdata::LayerAdjustment>& adjustments, std::uint64_t contentKey) const;
        void applyAdjustment(const Kdata::LayerAdjustment& adjustment);
        // Maskeli ayarın proxy boyutlu maskesi (yalnızca şekil / yumuşatma değişince yeniden üretilir).
        // Piksel maskesi varsa o kullanılır. nullptr: ayar her yerde etkili.
        const unsigned char* adjustmentMask(const Kdata::LayerAdjustment& adjustment, const Kutil::TransformChain& chain);
        // Artık var olmayan maskeli ayarların maskelerini bırakır.
        void pruneAdjustmentMasks(const Kdata::LayerData& layers);
        void processBackground(const Kdata::Layer* background);
        const unsigned char* processPixelLayer(const Kdata::Layer& layer, const unsigned char* pixels,
                                               unsigned long long contentRevision, const Kutil::TransformChain& chain);
        void composite(const Kdata::LayerData& layers, const LayerStack& layerStack);

        using FloatBuffer = Kivilcim::Core::Cuda::CudaBuffer<float>;
        // Ara tampon: kapsamdan çıkınca havuza döner (iç içe her grup düzeyi ayrı tampon alır).
        class ScratchImage {
        public:
            explicit ScratchImage(AdjustmentPipeline& pipeline);
            ~ScratchImage();
            ScratchImage(const ScratchImage&) = delete;
            ScratchImage& operator=(const ScratchImage&) = delete;
            [[nodiscard]] FloatBuffer& buffer() const { return *image; }
        private:
            AdjustmentPipeline& owner;
            std::unique_ptr<FloatBuffer> image;
        };
        // Katmanın hedefe nasıl bineceği (kırpma tabanı ara tampona opaklıksız ve normal çizilir).
        struct DrawStyle {
            float opacity = 1.0f;
            int blendMode = 0;
            bool keepAlpha = false;
        };
        // [begin, end) aralığındaki, ebeveyni parentId olan katmanları alttan üste hedefe birleştirir.
        void compositeRange(const Kdata::LayerData& layers, const LayerStack& layerStack, int parentId, int begin, int end, float* target);
        // Tek katmanı (grupsa alt ağacını) hedefe bindirir. backdrop: materyalin gördüğü görüntü.
        void drawLayer(const Kdata::LayerData& layers, const LayerStack& layerStack, int index, float* target, float* backdrop,
                       const DrawStyle& style);
        void drawGroup(const Kdata::LayerData& layers, const LayerStack& layerStack, int index, float* target, const DrawStyle& style);
        // Katman stilleri varsa katmanı ara tampona çizip stillerle bindirir, yoksa drawLayer.
        void drawStyled(const Kdata::LayerData& layers, const LayerStack& layerStack, int index, float* target, float* backdrop,
                        const DrawStyle& style);
        // Ara tampondaki katmanı (stilsiz) stilleriyle hedefe bindirir; unit değişir.
        void compositeStyled(const Kdata::Layer& layer, float* unit, float* target, const DrawStyle& style);
        void compositeStyled(const Kdata::Layer& layer, const Kutil::LayerStyles& styles, float* unit, float* target, const DrawStyle& style);
        // Maskenin bu hattın boyutundaki, dönüştürülmüş hali; maske yoksa ya da kapalıysa nullptr.
        const unsigned char* pixelMask(const Kdata::PixelMask& mask, const LayerStack& layerStack, const Kutil::TransformChain& chain = {});
        [[nodiscard]] Kutil::TransformChain chainOf(const Kdata::LayerData& layers, int index) const;
        // Ayar listesinin imzası, piksel maskelerinin sürümüyle.
        [[nodiscard]] std::uint64_t adjustmentsKey(const std::vector<Kdata::LayerAdjustment>& adjustments) const;
        // Katmanın ayarlarının gördüğü içeriğin anahtarı (grupta üyelerin durumu).
        [[nodiscard]] std::uint64_t contentKeyOf(const Kdata::LayerData& layers, int index, const LayerStack& layerStack) const;
        bool presentDisplay(const LayerStack& layerStack);
        // Derinlikli ayarların haritasını seçer: en üstteki fiziksel katman; yoksa kaynaktan tahmin (gerekince, bir kez).
        void selectDepth(const Kdata::LayerData& layers, const LayerStack& layerStack);
        [[nodiscard]] const Kdepth::DepthMap* adjustmentDepth();
        // Katmanın bu hattın boyutundaki pikselleri (LayerStack proxy boyutundan farklıysa: metin yeniden
        // çizilir, diğerleri büyütülür).
        const unsigned char* layerPixels(const Kdata::Layer& layer, const LayerStack& layerStack, const Kutil::TransformChain& chain);

        bool offscreen = false;
        std::unordered_map<int, ScaledLayer> scaledLayers;              // katman id → büyütülmüş piksel
        std::unordered_map<int, DetailedLayer> detailedLayers;            // katman id → büyütülmüş metin / şekil kaynağı
        std::unordered_map<int, Kivilcim::Core::Cuda::CudaBuffer<unsigned char>> movedMasks;   // ayar id → dönüştürülmüş şekil maskesi
        Kutil::LayerResampler resampler;
        std::unique_ptr<Kutil::TextRasterizer> textRasterizer;          // ekransız modda metin katmanları
        std::unique_ptr<EngineFactory> engine;
        std::unique_ptr<CudaDynamicTexture> displayTexture;
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> sourcePixels;   // değişmeyen proxy (RGB bayt; derinlik için)
        Kivilcim::Core::Cuda::CudaBuffer<float> sourceFloat;            // değişmeyen proxy (RGB float; işleme)
        int sourceBits = 8;
        std::vector<unsigned char> sourceIcc;
        Kivilcim::Core::Cuda::CudaBuffer<float> compositeBuffer;        // birleştirilmiş RGBA (çalışma uzayı, sRGB)
        Kivilcim::Core::Cuda::CudaBuffer<float> displayBuffer;          // ekran profiline çevrilmiş kopya
        Kivilcim::Core::Cuda::CudaBuffer<float> displayDecode;          // ekran dönüşümü tabloları (boşsa dönüşüm yok)
        Kivilcim::Core::Cuda::CudaBuffer<float> displayMatrix;
        Kivilcim::Core::Cuda::CudaBuffer<float> proofTable;
        float proofWarn = 0.0f;
        Kivilcim::Core::Cuda::CudaBuffer<float> displayEncode;
        Kivilcim::Core::Cuda::CudaBuffer<float> backgroundRgb;          // ayarlanmış arka plan
        std::unordered_map<int, AdjustedLayer> adjustedLayers;          // ayarlı piksel katmanları
        std::unordered_map<int, std::unique_ptr<Kutil::SelectionMask>> adjustmentMasks;   // ayar id → maske
        Kivilcim::Core::Cuda::CudaBuffer<float> maskScratch;            // maskeli ayar öncesi görüntü

        const LayerStack* maskSource = nullptr;                         // ayar maskelerinin içeriği (render ayarlar)
        std::unordered_map<int, ScaledMask> scaledMasks;                // maske id → bu hattın boyutu
        std::vector<std::unique_ptr<FloatBuffer>> scratchImages;        // boştaki ara tamponlar
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> coverageBytes;  // grup ayarı yakalanırken alfa
        int overlayMask = 0;       // düzenlenen maske: gizlediği yer önizlemede kırmızı örtülür (dışa aktarmada yok)
        int shownOverlay = 0;
        Kutil::TransformChain overlayChain;
        std::uint64_t attemptedCapture = 0;                             // çizilmeyen katman her karede denenmez

        static constexpr int INPUT_SIDE = 512;
        int watchedAdjustment = -1;
        Kdata::AdjustmentInput input;
        std::uint64_t inputKey = 0;
        std::uint64_t sourceKey = 0;             // yüklenen kaynağın sırası (giriş imzasında)
        Krender::ImageHistogram histogram;
        bool histogramValid = false;

        const Kdepth::DepthLayerDocument* depthDocument = nullptr;      // render() boyunca geçerli
        std::uint64_t depthKey = 0;                                     // haritanın sürümü (ayar imzalarında)
        std::unique_ptr<Kdepth::DepthMap> estimatedDepth;               // kaynaktan tahmin; kaynak değişince bırakılır

        Kutil::WarpSampler warper;
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> warped;         // sıvılaştırılan katmanın geçici kopyası

        const LightingPipeline* lightingSource = nullptr;
        MaterialPipeline* materialSource = nullptr;
        std::uint64_t backgroundSignature = 0;
        bool hasRendered = false;
        std::vector<LayerSignature> lastLayers;
        std::unique_ptr<Kutil::LayerStyleRenderer> styleRenderer;     // yalnızca stilli katman varken
        unsigned long long lastContentRevision = ~0ULL;

        int proxyWidth = 0;
        int proxyHeight = 0;
        int originalWidth = 0;
        int originalHeight = 0;
        int documentWidth = 0;
        int documentHeight = 0;

        // Kaynağın tanımı: belge çözünürlüğünde arka plan yeniden üretilebilsin.
        std::string sourcePath;                  // boşsa düz renk tuval
        float solidColor[3] = {1.0f, 1.0f, 1.0f};
        std::unique_ptr<AdjustmentPipeline> documentBackground;   // ekransız, istenen boyutta
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_ADJUSTMENTPIPELINE_H
