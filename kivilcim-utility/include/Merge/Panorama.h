#ifndef KIVILCIM_UTILITY_MERGE_PANORAMA_H
#define KIVILCIM_UTILITY_MERGE_PANORAMA_H

#include "Merge/FrameMerger.h"
#include "Merge/PyramidBlender.h"

#include <vector>

namespace Kutil {

    // Panorama: aynı yerden makineyi çevirerek, birbirine en az ~%20 binen karelerden tek geniş görüntü.
    //   - Kareler silindire açılır (odak uzaklığı karelerin kendisinden bulunur); böylece çevirme düz kaymaya dönüşür.
    //   - Her kare önceki kullanılan kareye, olmazsa diğerlerine yerleştirilir; birden çok sıra da olur.
    //   - Ufuk düzleştirilir, parlaklık farkı eşitlenir, ek yeri iki karenin ortasından geçer ve piramitte karışır.
    // Dikey çevirmede silindirin ekseni yatıktır. Karelerin ortasında hareket edenler ek yerinde kesilebilir.
    class Panorama final : public FrameMerger {
    public:
        explicit Panorama(bool cropEmpty = true) : cropping(cropEmpty) {}

        bool measure(const std::vector<float>& rgb, int width, int height) override;
        void analyze() override;
        void prepare() override;
        void blend(const std::vector<float>& rgb) override;
        void finish(MergedImage& result) override;
        [[nodiscard]] bool isUsed(std::size_t index) const override { return frames[index].used; }
        [[nodiscard]] std::size_t memoryNeeded(int width, int height, std::size_t count) const override;

        [[nodiscard]] float getFocal() const { return focal; }      // uzun kenarın katı; 0: düz

        struct Frame {
            std::vector<float> gray;
            Similarity transform;       // panorama → bu karenin silindir düzlemi (uzun kenarın oranı)
            float gain = 1.0f;
            bool used = false;
        };
        [[nodiscard]] const std::vector<Frame>& getFrames() const { return frames; }

    private:
        struct Pair {
            Similarity transform;
            float similarity = 0.0f;
        };

        bool cropping = true;
        bool vertical = false;
        float focal = 0.0f;
        int width = 0, height = 0, grayWidth = 0, grayHeight = 0;
        std::vector<Frame> frames;
        float left = 0.0f, top = 0.0f, right = 0.0f, bottom = 0.0f;     // panorama düzleminde sonucun sınırı
        int canvasWidth = 0, canvasHeight = 0;
        float scale = 1.0f;
        std::size_t blended = 0;
        PyramidBlender::Buffer source, warped, coverage;
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> places;
        PyramidBlender blender;

        [[nodiscard]] Pair match(const Frame& reference, const Frame& moved) const;
        [[nodiscard]] Pair refine(const Frame& reference, const Frame& moved, const Similarity& start, float focal, bool vertical, int side) const;
        [[nodiscard]] float edgeDistance(const Frame& frame, float x, float y) const;
        void findFocal();
        void straighten();
        void findBounds();
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MERGE_PANORAMA_H
