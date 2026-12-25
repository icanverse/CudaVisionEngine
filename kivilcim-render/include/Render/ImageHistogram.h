#ifndef KIVILCIM_RENDER_RENDER_IMAGEHISTOGRAM_H
#define KIVILCIM_RENDER_RENDER_IMAGEHISTOGRAM_H

#include <array>
#include <cstdint>
#include <vector>

namespace Krender {

    // Cihazdaki float görüntünün histogramı: kırmızı, yeşil, mavi, parlaklık (Rec.709); 0-1 → 256 kutu.
    struct ImageHistogram {
        static constexpr int BINS = 256;
        enum Channel { RED = 0, GREEN = 1, BLUE = 2, LUMINANCE = 3, CHANNELS = 4 };

        std::array<std::array<std::uint32_t, BINS>, CHANNELS> bins{};
        std::uint64_t total = 0;             // sayılan piksel

        // d_image: channels (3 ya da 4) kanallı float. 4 kanalda alfası 0.5'in altındaki pikseller sayılmaz;
        // d_coverage verilirse (RGBA8) aynı kural onun alfasıyla uygulanır. Hata: exception.
        static ImageHistogram compute(const float* d_image, int width, int height, int channels,
                                      const unsigned char* d_coverage = nullptr);

        // Kanalın uçlarından clip oranında (0-1) piksel atılınca kalan aralık, 0-1. Boşsa false.
        [[nodiscard]] bool range(Channel channel, float clip, float& low, float& high) const;
        // Kanalın dağılımının ortalaması (0-1).
        [[nodiscard]] float mean(Channel channel) const;
    };

    // Seviyeler ayarı için otomatik giriş siyahı ve beyazı: tüm renk kanallarının ortak aralığı
    // (renk dengesi değişmez) ya da her kanalın kendi aralığı (perChannel).
    struct AutoLevels {
        struct Range {
            float black = 0.0f;
            float white = 1.0f;
        };
        static constexpr float CLIP = 0.001f;     // her uçta atılan oran
        static std::array<Range, 3> find(const ImageHistogram& histogram, bool perChannel, float clip = CLIP);
    };

    // Görüntünün uzun kenarı en çok maxSide olan küçük kopyası (alan ortalaması), sunucuya. RGB float.
    struct SmallCopy {
        int width = 0;
        int height = 0;
        std::vector<float> rgb;
        static SmallCopy make(const float* d_image, int width, int height, int channels, int maxSide);
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_IMAGEHISTOGRAM_H
