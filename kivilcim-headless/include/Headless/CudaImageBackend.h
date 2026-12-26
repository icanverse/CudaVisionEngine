#ifndef KIVILCIM_HEADLESS_HEADLESS_CUDAIMAGEBACKEND_H
#define KIVILCIM_HEADLESS_HEADLESS_CUDAIMAGEBACKEND_H

#include "Script/Interpreter.h"

#include <map>
#include <memory>
#include <vector>

class EngineFactory;

namespace Kdepth { class DepthLayerDocument; }
namespace Kutil { class TextRasterizer; }

namespace Kheadless {

    // Betik komutlarını GPU'da (EngineFactory) yürüten görüntü arka ucu.
    //
    // Resimler CPU'da float RGB (0-1, üst satır önce) tutulur: 16 bit PNG / TIFF kaynaklar
    // hassasiyet kaybı olmadan işlenir ve png16 / tiff16 ile 16 bit yazılır. Her komut için resim
    // motora yüklenir, işlenir ve geri indirilir. Motor resim boyutuna göre
    // kurulur ve boyut değişmedikçe yeniden kullanılır. Ayarların anlamı
    // çalışma alanıyla aynıdır (AdjustmentPipeline): parlaklık / kontrast /
    // gölge-ışık / gama RGB'de, ton ve doygunluk HSV'de, gama kaydırıcı değerinin
    // tersi, beyaz dengesi ölçekli. Kırpma, ölçek ve harmanlama CPU'dadır.
    //
    // Maske verilen ayar / filtre kopya üzerinde uygulanır ve maskenin kapsamasıyla
    // özgün resme karıştırılır (MaskRaster, CPU). Metin Kutil::TextRasterizer ile
    // çizilip resmin üstüne bindirilir. Fiziksel katman Kdepth::DepthLayerDocument
    // ile kurulur (.kdepth dosyası veya tahmin + betikteki hat / alanlar);
    // ışıklandırma Klight::LightingRenderer ve çalışma alanıyla aynı birleştirme
    // çekirdeğiyle (OperationWrapper::applyLightingRgba) yapılır.
    class CudaImageBackend final : public Kscript::ImageBackend {
    public:
        CudaImageBackend();
        ~CudaImageBackend() override;

        Kscript::ImageHandle load(const std::string& pathUtf8, std::string& error) override;
        bool save(Kscript::ImageHandle image, const std::string& pathUtf8, const std::string& format, int quality,
                  const std::string& profile, std::string& error) override;
        Kscript::ImageHandle copy(Kscript::ImageHandle image) override;
        void release(Kscript::ImageHandle image) override;
        Kscript::ImageHandle apply(Kscript::CommandId command, Kscript::ImageHandle image,
                                   const Kscript::CallArguments& arguments, std::string& error) override;
        bool composeText(Kscript::ImageHandle image, const Kscript::TextSpec& text,
                         const std::vector<Kscript::LayerTransformStep>& transforms, std::string& error) override;
        bool illuminate(Kscript::ImageHandle image, const Kscript::DepthSpec& depth, const std::vector<Kscript::LightSpec>& lights,
                        const Kscript::IlluminateSettings& settings, std::string& error) override;
        Kscript::ImageHandle depthToImage(const Kscript::DepthSpec& depth, Kscript::ImageHandle reference,
                                          std::string& error) override;

        Kscript::MaskRef colorMask(Kscript::ImageHandle image, const Kscript::ColorMaskRequest& request, std::string& error) override;

        Kscript::ImageHandle createLutImage(int size, std::string& error) override;
        bool saveLut(Kscript::ImageHandle image, const std::string& pathUtf8, const std::string& title, std::string& error) override;

    private:
        struct Image {
            int width = 0;
            int height = 0;
            std::vector<float> rgb;            // width × height × 3, 0-1, üst satır önce
            std::vector<unsigned char> icc;    // kaynağın gömülü ICC profili (kayıtta korunur)
            std::string sourcePath;            // okunduğu dosya (lens profili çekim bilgisi için); üretilen resimde boş
        };

        std::map<Kscript::ImageHandle, Image> images;
        Kscript::ImageHandle nextHandle = 0;
        std::unique_ptr<EngineFactory> engine;
        std::unique_ptr<Kutil::TextRasterizer> textRasterizer;
        int engineWidth = 0;
        int engineHeight = 0;

        Image* find(Kscript::ImageHandle handle);
        Kscript::ImageHandle store(Image image);
        EngineFactory& engineFor(int width, int height);
        Kscript::ImageHandle applyUnmasked(Kscript::CommandId command, Kscript::ImageHandle handle,
                                           const Kscript::CallArguments& arguments, std::string& error);
        // Fiziksel katmanın derinliği (çalışma çözünürlüğü, satır 0 alt kenar). Hata: nullptr.
        std::unique_ptr<Kdepth::DepthLayerDocument> buildDepth(const Kscript::DepthSpec& depth, std::string& error);
        // Klonlama, iyileştirme ve içerikle doldurma: arguments.mask'ın gösterdiği yerde.
        bool retouch(Kscript::CommandId command, Image& image, const Kscript::CallArguments& arguments, std::string& error);
        bool runOnGpu(Kscript::CommandId command, Image& image, const Kscript::CallArguments& arguments, std::string& error);
    };

} // namespace Kheadless

#endif // KIVILCIM_HEADLESS_HEADLESS_CUDAIMAGEBACKEND_H
