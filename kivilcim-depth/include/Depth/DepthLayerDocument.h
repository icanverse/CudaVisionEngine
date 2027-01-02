#ifndef KIVILCIM_DEPTH_DEPTH_DEPTHLAYERDOCUMENT_H
#define KIVILCIM_DEPTH_DEPTH_DEPTHLAYERDOCUMENT_H

#include "Cuda/CudaBuffer.cuh"
#include "Depth/ContourExtractor.h"
#include "Depth/DepthEstimator.h"
#include "Depth/DepthMap.h"
#include "Depth/DepthPaint.h"
#include "Depth/DepthShapes.h"
#include "Depth/DepthSynthesizer.h"

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <vector>

namespace Kdepth {

    enum class DepthMode {
        AUTOMATIC,  // taban = tahmin edilen derinlik; hatlar ondan çıkarılır
        MANUAL      // taban = sabit (uzak); kullanıcı sıfırdan çizer
    };

    // Taban derinlik: değiştirilmez, yeni taban yeni nesnedir. Böylece geçmiş
    // adımları tabanı kopyalamadan paylaşır.
    struct DepthBase {
        DepthMap map;
        std::vector<float> host;
    };

    // Belgenin geri alınabilir/kaydedilebilir durumu. Sonuç haritası buradan
    // yeniden üretilir, saklanmaz.
    struct DepthDocumentState {
        std::uint64_t revision = 0;
        DepthMode mode = DepthMode::AUTOMATIC;
        ContourExtractionSettings contourSettings;
        SynthesisSettings synthesisSettings;
        std::vector<IsoContour> contours;
        std::vector<DepthRegion> regions;
        std::shared_ptr<const DepthBase> base;
        std::shared_ptr<const DepthPaint> paint;     // fırça düzeltmesi; yoksa nullptr
    };

    // Bir "Fiziksel Katman"ın tüm verisi: kaynak görüntünün çalışma kopyası,
    // taban derinlik, düzenlenebilir hatlar/alanlar ve sonuç derinlik haritası.
    // Çalışma çözünürlüğü uzun kenarda en fazla WORKING_SIDE'dır.
    class DepthLayerDocument {
    public:
        static constexpr int WORKING_SIDE = 1024;

        DepthLayerDocument();
        ~DepthLayerDocument();

        DepthLayerDocument(const DepthLayerDocument&) = delete;
        DepthLayerDocument& operator=(const DepthLayerDocument&) = delete;

        // Proxy görüntüyü (VRAM'de RGB8, satır 0 alt kenar) çalışma çözünürlüğüne kopyalar.
        bool initialize(const unsigned char* d_sourceRgb8, int sourceWidth, int sourceHeight);

        // Klasik tahmin yöntemini değiştirir.
        void setEstimator(std::unique_ptr<DepthEstimator> newEstimator);
        [[nodiscard]] const char* getEstimatorName() const;

        // Otomatik mod: tahmini çalıştırır, hatları çıkarır, sonucu üretir. Alanlar silinir.
        bool analyze();
        // Aynısı, dışarıda hesaplanan derinlikle (yapay zekâ modeli): getWidth() x getHeight(), satır 0 alt kenar, 1 yakın.
        bool analyzeWith(std::vector<float> depth);
        // Çalışma çözünürlüğündeki görüntü: RGB, 0-1, satır 0 alt kenar.
        bool readWorkingRgb(std::vector<float>& outRgb) const;

        // Elle mod: taban sabit derinliğe çekilir, hat ve alanlar silinir.
        void startManual(float baseDepth = 0.0f);

        // Uzak ile yakını yer değiştirir (taban, hatlar ve alanlar birlikte).
        void invert();

        // Hatları mevcut sonuç haritasından yeniden çıkarır (elle düzenlemeler silinir).
        void extractContours();

        // Hat ve alanlardan sonucu yeniden üretir.
        void rebuild();

        // contours[index] düzenlendikten (sürükleme, yeni hat) sonra çağrılır.
        // Onu kesen veya ona margin'den fazla yaklaşan hatlar kısıt olmaktan çıkarılır,
        // derinlik yeniden üretilir ve bu hatlar yeni derinlikten aynı seviyede yeniden
        // çıkarılır: kesişme olmaz, yoldaki hatlar itilir. Düzenlenen hattın yeni
        // indeksini döndürür (eşleşmeyen hat silinirse kayabilir).
        int applyContourEdit(int index, float margin = 3.0f);

        // Fırça: hat ve alanların üstünde duran ayrı düzeltmedir, onları değiştirmez. strokeTo() sonucu
        // hemen günceller; endStroke() düzeltmeyi saklar ve revizyonu ilerletir.
        bool beginStroke(const DepthBrush& brush, const Kutil::RoiPoint& point);
        void strokeTo(const Kutil::RoiPoint& point);
        void endStroke();
        [[nodiscard]] bool isStroking() const { return painter.isActive(); }
        [[nodiscard]] bool hasPaint() const { return paint != nullptr; }
        void clearPaint();

        // Sonucun tek noktadaki derinliği (imlecin yanında gösterilir).
        [[nodiscard]] float depthAt(const Kutil::RoiPoint& point) const;

        // Kenar maliyeti haritası (derinlik haritasıyla aynı boyut ve satır düzeni): kenara yapışan alan çizimi için.
        bool edgeCost(std::vector<float>& outCost) const;

        // Sürükleme sırasında hızlı (etkileşimli) sentez; bırakınca false yapılıp tam üretilir.
        void setInteractive(bool interactive) { synthesisSettings.interactive = interactive; }

        // Son işlemlerin süresi (ms); editör geri bildirim olarak gösterir.
        [[nodiscard]] float getLastSynthesisMs() const { return lastSynthesisMs; }
        [[nodiscard]] float getLastAnalysisMs() const { return lastAnalysisMs; }

        // contours / regions / ayarlar dışarıdan değiştirildiğinde çağrılır (revizyonu ilerletir).
        void touch();

        // Geri alma ve kayıt
        [[nodiscard]] DepthDocumentState captureState() const;
        void restoreState(const DepthDocumentState& state);
        [[nodiscard]] std::uint64_t getRevision() const { return revision; }

        // İkili biçimde yazar/okur. load() için belge önce initialize edilmiş olmalı
        // ve çalışma boyutu dosyayla aynı olmalıdır.
        bool save(std::ostream& stream) const;
        bool load(std::istream& stream);

        // Yalnızca dosya başlığına bakar. NEWER: daha yeni bir sürümün biçimi.
        enum class FileState { OK, INVALID, NEWER };
        [[nodiscard]] static FileState checkFile(std::istream& stream);

        // Sonucu RGB float önizlemeye boyar (width * height * 3).
        void colorize(float* d_rgbOut) const;

        [[nodiscard]] int getWidth() const { return result.getWidth(); }
        [[nodiscard]] int getHeight() const { return result.getHeight(); }
        [[nodiscard]] const DepthMap& getDepth() const { return result; }
        [[nodiscard]] bool isReady() const { return !result.empty(); }

        DepthMode mode = DepthMode::AUTOMATIC;
        ContourExtractionSettings contourSettings;
        SynthesisSettings synthesisSettings;
        std::vector<IsoContour> contours;
        std::vector<DepthRegion> regions;

    private:
        void replaceBase(std::shared_ptr<DepthBase> newBase);
        void useAutomaticBase(std::shared_ptr<DepthBase> newBase);     // otomatik moda geçer, alan ve fırçayı siler, hatları çıkarır

        std::unique_ptr<DepthEstimator> estimator;
        DepthSynthesizer synthesizer;

        Kivilcim::Core::Cuda::CudaBuffer<float> workingRgb;   // çalışma çözünürlüğünde RGB
        std::shared_ptr<const DepthBase> base;
        DepthMap unpainted;                          // hat ve alanlardan çıkan derinlik
        DepthMap result;                             // unpainted + fırça
        DepthPainter painter;
        std::shared_ptr<const DepthPaint> paint;
        Kutil::RoiPoint strokePoint;
        int workingWidth = 0;
        int workingHeight = 0;
        std::uint64_t revision = 0;
        float lastSynthesisMs = 0.0f;
        float lastAnalysisMs = 0.0f;

        void setPaint(std::shared_ptr<const DepthPaint> newPaint);
        void synthesizeTimed(const std::vector<IsoContour>& constraints);
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_DEPTHLAYERDOCUMENT_H
