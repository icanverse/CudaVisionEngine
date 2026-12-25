#ifndef KIVILCIM_RENDER_RENDER_COLORRANGES_H
#define KIVILCIM_RENDER_RENDER_COLORRANGES_H

#include <array>

namespace Krender {

    // Renk aralıkları ayarının (kivilcim.renk/hsl) 8 aralığı. Ağırlıklar kivilcim.renk/kernels/hsl.cu
    // içindekilerle aynıdır: her renk en yakın iki aralığa bölünür, toplam ağırlık 1'dir.
    struct ColorRanges {
        static constexpr int COUNT = 8;
        struct Range {
            float hue;                    // merkez, derece
            const char* key;              // betikte ve parametre anahtarında
            const char* englishKey;
            const char* nameTr;
        };
        static constexpr std::array<Range, COUNT> ALL = {{
            {0.0f, "kirmizi", "red", "Kırmızı"},
            {30.0f, "turuncu", "orange", "Turuncu"},
            {60.0f, "sari", "yellow", "Sarı"},
            {120.0f, "yesil", "green", "Yeşil"},
            {180.0f, "turkuaz", "aqua", "Turkuaz"},
            {240.0f, "mavi", "blue", "Mavi"},
            {275.0f, "mor", "purple", "Mor"},
            {315.0f, "macenta", "magenta", "Macenta"},
        }};

        static std::array<float, COUNT> weights(float hueDegrees) {
            while (hueDegrees < 0.0f) hueDegrees += 360.0f;
            while (hueDegrees >= 360.0f) hueDegrees -= 360.0f;
            std::array<float, COUNT> result{};
            for (int i = 0; i < COUNT; ++i) {
                const float from = ALL[i].hue;
                const float to = i + 1 < COUNT ? ALL[i + 1].hue : 360.0f;
                if (hueDegrees < from || hueDegrees >= to) continue;
                const float t = (hueDegrees - from) / (to - from);
                const float smooth = t * t * (3.0f - 2.0f * t);
                result[i] = 1.0f - smooth;
                result[(i + 1) % COUNT] = smooth;
            }
            return result;
        }

        // Rengin tonu (derece); gri ise -1.
        static float hueOf(float r, float g, float b) {
            const float high = r > g ? (r > b ? r : b) : (g > b ? g : b);
            const float low = r < g ? (r < b ? r : b) : (g < b ? g : b);
            const float chroma = high - low;
            if (chroma < 1e-4f) return -1.0f;
            float hue = high == r ? (g - b) / chroma : high == g ? 2.0f + (b - r) / chroma : 4.0f + (r - g) / chroma;
            if (hue < 0.0f) hue += 6.0f;
            return hue * 60.0f;
        }
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_COLORRANGES_H
