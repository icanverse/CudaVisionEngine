#ifndef KIVILCIM_UTILITY_MERGE_EXPOSUREFUSION_H
#define KIVILCIM_UTILITY_MERGE_EXPOSUREFUSION_H

#include "Merge/FrameMerger.h"
#include "Merge/PyramidBlender.h"

#include <array>
#include <vector>

namespace Kutil {

    // HDR: farklı pozlanmış karelerden hem gölgesi hem ışığı görünen tek görüntü (pozlama birleştirme, Mertens ve ark.).
    // Pozlama süresi bilgisi gerekmez; sonuç doğrudan ekranlıktır, ayrıca ton eşleme yapılmaz.
    //   - Kareler parlaklığa göre sıralanıp komşusuna hizalanır; orta pozlama taban olur.
    //   - Her noktada iyi pozlanmış, renkli ve ayrıntılı kare ağır basar; piramitte karışır.
    //   - Hareket edenler: kare, tabanın o pozlamada vereceği parlaklıktan sapıyorsa orada kullanılmaz.
    class ExposureFusion final : public FrameMerger {
    public:
        explicit ExposureFusion(bool alignFrames = true) : aligning(alignFrames) {}

        bool measure(const std::vector<float>& rgb, int width, int height) override;
        void analyze() override;
        void prepare() override;
        void blend(const std::vector<float>& rgb) override;
        void finish(MergedImage& result) override;
        [[nodiscard]] bool isUsed(std::size_t index) const override { return frames[index].used; }
        [[nodiscard]] std::vector<std::size_t> blendOrder(std::size_t count) const override;    // taban önce
        [[nodiscard]] std::size_t memoryNeeded(int width, int height, std::size_t count) const override;

        [[nodiscard]] std::size_t getReference() const { return reference; }

    private:
        static constexpr int TONES = 256;
        struct Frame {
            std::vector<float> gray;
            float brightness = 0.0f;
            Similarity transform;                   // taban → bu kare
            bool used = true;
            std::array<float, TONES> expected{};    // tabandaki parlaklığın bu karedeki karşılığı
        };

        bool aligning = true;
        int width = 0, height = 0, grayWidth = 0, grayHeight = 0;
        std::vector<Frame> frames;
        std::size_t reference = 0, blended = 0;
        PyramidBlender::Buffer source, aligned, base, tones;
        PyramidBlender blender;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MERGE_EXPOSUREFUSION_H
