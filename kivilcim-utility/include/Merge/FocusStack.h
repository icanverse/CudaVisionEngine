#ifndef KIVILCIM_UTILITY_MERGE_FOCUSSTACK_H
#define KIVILCIM_UTILITY_MERGE_FOCUSSTACK_H

#include "Cuda/CudaBuffer.cuh"
#include "Merge/FrameMerger.h"
#include "Merge/PyramidBlender.h"

#include <string>
#include <vector>

namespace Kutil {

    // Odak birleştirme: aynı sahnenin farklı yerlere odaklanmış karelerinden her yeri net tek görüntü.
    //
    // Kareler bellekte tutulmaz, iki kez sırayla verilir:
    //   1. measure(kare)  sırayla hepsi : önceki kareye hizalanır, netliği ölçülür, her noktanın en net karesi bulunur
    //   2. prepare()                    : seçim haritası temizlenir (düz yerler çevresinden dolar)
    //   3. blend(kare)    aynı sırayla  : harita ile Laplace piramidinde karışır (ek yeri görünmez)
    //   4. finish(sonuç)
    // Sonuç ilk karenin çerçevesindedir. Kareler: RGB float, aynı boyut. Hata: std::exception.
    class FocusStack final : public FrameMerger {
    public:
        struct Frame {
            Similarity transform;       // ilk kare → bu kare
            float gain = 1.0f;
            float similarity = 1.0f;
            bool used = true;           // hizalanamayan kare dışarıda kalır
            float share = 0.0f;         // sonucun ne kadarı bu kareden (0-1; prepare'dan sonra)
        };

        explicit FocusStack(bool alignFrames = true) : aligning(alignFrames) {}

        bool measure(const std::vector<float>& rgb, int width, int height) override;
        void prepare() override;
        void blend(const std::vector<float>& rgb) override;
        void finish(MergedImage& result) override;
        [[nodiscard]] bool isUsed(std::size_t index) const override { return frames[index].used; }

        [[nodiscard]] const std::vector<Frame>& getFrames() const { return frames; }
        // Her noktanın karesi (yarı boyut); prepare'dan sonra.
        [[nodiscard]] const std::vector<unsigned char>& getLabels() const { return labels; }

        // width x height için gereken ekran kartı belleği (bayt).
        [[nodiscard]] std::size_t memoryNeeded(int width, int height, std::size_t count) const override;

    private:
        using Buffer = Kivilcim::Core::Cuda::CudaBuffer<float>;

        bool aligning = true;
        int width = 0, height = 0;
        int mapWidth = 0, mapHeight = 0;
        int blended = 0;
        std::vector<Frame> frames;
        std::vector<unsigned char> labels;

        int grayWidth = 0, grayHeight = 0;
        std::vector<float> lastGray;            // son kullanılan karenin küçük gri kopyası
        int lastUsed = -1;

        Buffer source, aligned;                 // tam boyut RGB
        Buffer sharpness, scratch;              // yarı boyut
        Buffer best, worst;                     // en yüksek ve en düşük netlik
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> chosen;

        PyramidBlender blender;

        void load(const std::vector<float>& rgb, const Frame& frame);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MERGE_FOCUSSTACK_H
