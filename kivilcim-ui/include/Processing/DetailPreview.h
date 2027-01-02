#ifndef KIVILCIM_UI_PROCESSING_DETAILPREVIEW_H
#define KIVILCIM_UI_PROCESSING_DETAILPREVIEW_H

#include "Data/WorkspaceStateData.h"
#include "Processing/AdjustmentPipeline.h"
#include "Render/ColorProfile.h"

#include <future>
#include <memory>
#include <optional>

namespace Kui {

    // Yakınlaştırınca keskin görünüm. Önizleme en çok 2048 pikseldir; daha büyük belgede yakınlaşınca büyütülmüş
    // görünür. Tuval önizlemeden ayrıntılı gösteriliyorsa ve kullanıcı kısa süre durduysa aynı belge daha yüksek
    // çözünürlükte (uzun kenar en çok MAX_SIDE) bir kez üretilir ve onun yerine çizilir. Bir şey değişince önizleme
    // geri gelir. Görsel arka planda okunur; VRAM yetmezse önizlemeyle sürer. Araçlar hep önizleme hattını okur.
    class DetailPreview {
    public:
        // Çizilecek doku; 0: önizleme gösterilsin.
        // contentChanged: önizleme bu karede yeniden üretildi. busy: kullanıcı sürüklüyor ya da gösterim var.
        // screenScale: bir proje pikselinin ekrandaki boyutu.
        unsigned int update(const Kdata::WorkspaceStateData& state, const AdjustmentPipeline& preview, const LayerStack& layerStack,
                            const LightingPipeline* lighting, MaterialPipeline* material,
                            bool contentChanged, bool busy, float screenScale, double now);
        // Ekran profili (nullptr: sRGB).
        void setDisplayProfile(const Krender::ColorProfile* profile);
        void setPrintProof(const std::vector<float>& table, float warnAbove);
        void release();

    private:
        static constexpr int MAX_SIDE = 4096;
        static constexpr float MAGNIFICATION = 1.2f;    // önizleme pikseli ekranda bundan büyükse
        static constexpr double QUIET_SECONDS = 0.35;
        static constexpr double KEEP_SECONDS = 20.0;    // uzaklaşınca bellekte kalma süresi

        std::unique_ptr<AdjustmentPipeline> pipeline;
        std::future<std::unique_ptr<AdjustmentPipeline::DecodedImage>> decoding;
        std::optional<Krender::ColorProfile> displayProfile;
        std::vector<float> proofTable;
        float proofWarn = 0.0f;
        bool isCurrent = false;         // doku belgenin son halini gösteriyor
        bool hasFailed = false;         // bu sayfada yeniden denenmez
        double quietSince = 0.0;
        double lastNeeded = 0.0;

        // Hattı kurar; görsel hâlâ okunuyorsa false.
        bool prepare(const Kdata::WorkspaceStateData& state, int side, int width, int height, std::size_t layerCount);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_DETAILPREVIEW_H
