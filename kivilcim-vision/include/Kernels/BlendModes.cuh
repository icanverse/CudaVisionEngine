#ifndef KIVILCIM_VISION_KERNELS_BLENDMODES_CUH
#define KIVILCIM_VISION_KERNELS_BLENDMODES_CUH

// Katman karışım modlarının listesi ve piksel matematiği (host + device; CPU'da test edilir).
// Numaralar proje dosyasına yazılır ve Kdata::BlendMode ile aynıdır: değiştirilmez, yenisi sona eklenir.

#if defined(__CUDACC__)
#define KIVILCIM_BLEND_HD __host__ __device__
#else
#define KIVILCIM_BLEND_HD
#endif

#include <math.h>

constexpr int LAYER_BLEND_NORMAL = 0;
constexpr int LAYER_BLEND_MULTIPLY = 1;
constexpr int LAYER_BLEND_SCREEN = 2;
constexpr int LAYER_BLEND_OVERLAY = 3;
constexpr int LAYER_BLEND_DISSOLVE = 4;
constexpr int LAYER_BLEND_DARKEN = 5;
constexpr int LAYER_BLEND_COLOR_BURN = 6;
constexpr int LAYER_BLEND_LINEAR_BURN = 7;
constexpr int LAYER_BLEND_DARKER_COLOR = 8;
constexpr int LAYER_BLEND_LIGHTEN = 9;
constexpr int LAYER_BLEND_COLOR_DODGE = 10;
constexpr int LAYER_BLEND_LINEAR_DODGE = 11;
constexpr int LAYER_BLEND_LIGHTER_COLOR = 12;
constexpr int LAYER_BLEND_SOFT_LIGHT = 13;
constexpr int LAYER_BLEND_HARD_LIGHT = 14;
constexpr int LAYER_BLEND_VIVID_LIGHT = 15;
constexpr int LAYER_BLEND_LINEAR_LIGHT = 16;
constexpr int LAYER_BLEND_PIN_LIGHT = 17;
constexpr int LAYER_BLEND_HARD_MIX = 18;
constexpr int LAYER_BLEND_DIFFERENCE = 19;
constexpr int LAYER_BLEND_EXCLUSION = 20;
constexpr int LAYER_BLEND_SUBTRACT = 21;
constexpr int LAYER_BLEND_DIVIDE = 22;
constexpr int LAYER_BLEND_HUE = 23;
constexpr int LAYER_BLEND_SATURATION = 24;
constexpr int LAYER_BLEND_COLOR = 25;
constexpr int LAYER_BLEND_LUMINOSITY = 26;
constexpr int LAYER_BLEND_PASS_THROUGH = 27;   // yalnızca grup: çocuklar doğrudan alttakilerle karışır

// Menü sırası, adlar ve betik adları. group değişince menüde ayırıcı çizilir.
struct LayerBlendInfo {
    int id;
    int group;
    const char* name;        // arayüz
    const char* turkish;     // betik (Türkçe)
    const char* english;     // betik (İngilizce)
};

inline constexpr LayerBlendInfo LAYER_BLEND_LIST[] = {
    {LAYER_BLEND_NORMAL,        0, "Normal",             "normal",          "normal"},
    {LAYER_BLEND_DISSOLVE,      0, "Çözülme",            "cozulme",         "dissolve"},
    {LAYER_BLEND_DARKEN,        1, "Koyulaştır",         "koyulastir",      "darken"},
    {LAYER_BLEND_MULTIPLY,      1, "Çarp",               "carp",            "multiply"},
    {LAYER_BLEND_COLOR_BURN,    1, "Renk yakma",         "renkYakma",       "colorBurn"},
    {LAYER_BLEND_LINEAR_BURN,   1, "Doğrusal yakma",     "dogrusalYakma",   "linearBurn"},
    {LAYER_BLEND_DARKER_COLOR,  1, "Koyu renk",          "koyuRenk",        "darkerColor"},
    {LAYER_BLEND_LIGHTEN,       2, "Açıklaştır",         "aciklastir",      "lighten"},
    {LAYER_BLEND_SCREEN,        2, "Ekran",              "ekran",           "screen"},
    {LAYER_BLEND_COLOR_DODGE,   2, "Renk soldurma",      "renkSoldurma",    "colorDodge"},
    {LAYER_BLEND_LINEAR_DODGE,  2, "Doğrusal soldurma (ekle)", "ekleme",    "linearDodge"},
    {LAYER_BLEND_LIGHTER_COLOR, 2, "Açık renk",          "acikRenk",        "lighterColor"},
    {LAYER_BLEND_OVERLAY,       3, "Kaplama",            "kaplama",         "overlay"},
    {LAYER_BLEND_SOFT_LIGHT,    3, "Yumuşak ışık",       "yumusakIsik",     "softLight"},
    {LAYER_BLEND_HARD_LIGHT,    3, "Sert ışık",          "sertIsik",        "hardLight"},
    {LAYER_BLEND_VIVID_LIGHT,   3, "Canlı ışık",         "canliIsik",       "vividLight"},
    {LAYER_BLEND_LINEAR_LIGHT,  3, "Doğrusal ışık",      "dogrusalIsik",    "linearLight"},
    {LAYER_BLEND_PIN_LIGHT,     3, "Nokta ışık",         "noktaIsik",       "pinLight"},
    {LAYER_BLEND_HARD_MIX,      3, "Sert karışım",       "sertKarisim",     "hardMix"},
    {LAYER_BLEND_DIFFERENCE,    4, "Fark",               "fark",            "difference"},
    {LAYER_BLEND_EXCLUSION,     4, "Dışlama",            "dislama",         "exclusion"},
    {LAYER_BLEND_SUBTRACT,      4, "Çıkar",              "cikar",           "subtract"},
    {LAYER_BLEND_DIVIDE,        4, "Böl",                "bol",             "divide"},
    {LAYER_BLEND_HUE,           5, "Ton",                "ton",             "hue"},
    {LAYER_BLEND_SATURATION,    5, "Doygunluk",          "doygunluk",       "saturation"},
    {LAYER_BLEND_COLOR,         5, "Renk",               "renk",            "color"},
    {LAYER_BLEND_LUMINOSITY,    5, "Parlaklık",          "parlaklik",       "luminosity"},
};

namespace BlendMath {

    KIVILCIM_BLEND_HD inline float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }
    KIVILCIM_BLEND_HD inline float luminance(const float* c) { return 0.3f * c[0] + 0.59f * c[1] + 0.11f * c[2]; }

    KIVILCIM_BLEND_HD inline float burn(float b, float s) {
        if (b >= 1.0f) return 1.0f;
        return s <= 0.0f ? 0.0f : 1.0f - fminf(1.0f, (1.0f - b) / s);
    }
    KIVILCIM_BLEND_HD inline float dodge(float b, float s) {
        if (b <= 0.0f) return 0.0f;
        return s >= 1.0f ? 1.0f : fminf(1.0f, b / (1.0f - s));
    }

    // Kanalı tek başına karışan modlar. b: alttaki, s: üstteki.
    KIVILCIM_BLEND_HD inline float channel(float b, float s, int mode) {
        switch (mode) {
            case LAYER_BLEND_MULTIPLY: return b * s;
            case LAYER_BLEND_SCREEN: return b + s - b * s;
            case LAYER_BLEND_OVERLAY: return b <= 0.5f ? 2.0f * b * s : 1.0f - 2.0f * (1.0f - b) * (1.0f - s);
            case LAYER_BLEND_DARKEN: return fminf(b, s);
            case LAYER_BLEND_COLOR_BURN: return burn(b, s);
            case LAYER_BLEND_LINEAR_BURN: return fmaxf(0.0f, b + s - 1.0f);
            case LAYER_BLEND_LIGHTEN: return fmaxf(b, s);
            case LAYER_BLEND_COLOR_DODGE: return dodge(b, s);
            case LAYER_BLEND_LINEAR_DODGE: return fminf(1.0f, b + s);
            case LAYER_BLEND_SOFT_LIGHT:
                return s <= 0.5f ? 2.0f * b * s + b * b * (1.0f - 2.0f * s)
                                 : 2.0f * b * (1.0f - s) + sqrtf(fmaxf(b, 0.0f)) * (2.0f * s - 1.0f);
            case LAYER_BLEND_HARD_LIGHT: return s <= 0.5f ? 2.0f * b * s : 1.0f - 2.0f * (1.0f - b) * (1.0f - s);
            case LAYER_BLEND_VIVID_LIGHT: return s <= 0.5f ? burn(b, 2.0f * s) : dodge(b, 2.0f * s - 1.0f);
            case LAYER_BLEND_LINEAR_LIGHT: return clamp01(b + 2.0f * s - 1.0f);
            case LAYER_BLEND_PIN_LIGHT: return s <= 0.5f ? fminf(b, 2.0f * s) : fmaxf(b, 2.0f * s - 1.0f);
            case LAYER_BLEND_HARD_MIX: return b + s >= 1.0f ? 1.0f : 0.0f;
            case LAYER_BLEND_DIFFERENCE: return fabsf(b - s);
            case LAYER_BLEND_EXCLUSION: return b + s - 2.0f * b * s;
            case LAYER_BLEND_SUBTRACT: return fmaxf(0.0f, b - s);
            case LAYER_BLEND_DIVIDE: return b <= 0.0f ? 0.0f : (s <= 0.0f ? 1.0f : fminf(1.0f, b / s));
            default: return s;
        }
    }

    // Parlaklığı hedefe taşır, taşan rengi parlaklığı koruyarak aralığa çeker (W3C SetLum / ClipColor).
    KIVILCIM_BLEND_HD inline void setLuminance(const float* color, float target, float* out) {
        const float shift = target - luminance(color);
        for (int c = 0; c < 3; ++c) out[c] = color[c] + shift;
        const float low = fminf(out[0], fminf(out[1], out[2]));
        const float high = fmaxf(out[0], fmaxf(out[1], out[2]));
        if (low < 0.0f && target > low) {
            for (int c = 0; c < 3; ++c) out[c] = target + (out[c] - target) * target / (target - low);
        }
        if (high > 1.0f && high > target) {
            for (int c = 0; c < 3; ++c) out[c] = target + (out[c] - target) * (1.0f - target) / (high - target);
        }
    }
    KIVILCIM_BLEND_HD inline float saturation(const float* c) {
        return fmaxf(c[0], fmaxf(c[1], c[2])) - fminf(c[0], fminf(c[1], c[2]));
    }
    KIVILCIM_BLEND_HD inline void setSaturation(const float* color, float target, float* out) {
        const float low = fminf(color[0], fminf(color[1], color[2]));
        const float range = saturation(color);
        for (int c = 0; c < 3; ++c) out[c] = range > 0.0f ? (color[c] - low) * target / range : 0.0f;
    }

    // Bir pikselin karışımı (alfa hariç). Çözülme ve geçirgen burada normaldir.
    KIVILCIM_BLEND_HD inline void pixel(const float* b, const float* s, int mode, float* out) {
        float scratch[3];
        switch (mode) {
            case LAYER_BLEND_DARKER_COLOR:
            case LAYER_BLEND_LIGHTER_COLOR: {
                const bool sourceDarker = luminance(s) < luminance(b);
                const float* chosen = sourceDarker == (mode == LAYER_BLEND_DARKER_COLOR) ? s : b;
                for (int c = 0; c < 3; ++c) out[c] = chosen[c];
                return;
            }
            case LAYER_BLEND_HUE:
                setSaturation(s, saturation(b), scratch);
                setLuminance(scratch, luminance(b), out);
                return;
            case LAYER_BLEND_SATURATION:
                setSaturation(b, saturation(s), scratch);
                setLuminance(scratch, luminance(b), out);
                return;
            case LAYER_BLEND_COLOR: setLuminance(s, luminance(b), out); return;
            case LAYER_BLEND_LUMINOSITY: setLuminance(b, luminance(s), out); return;
            default:
                for (int c = 0; c < 3; ++c) out[c] = channel(b[c], s[c], mode);
        }
    }

    // Çözülme deseni: piksel konumuna bağlı sabit rastgele değer (0-1).
    KIVILCIM_BLEND_HD inline float grain(int x, int y) {
        unsigned int h = static_cast<unsigned int>(x) * 374761393u + static_cast<unsigned int>(y) * 668265263u;
        h = (h ^ (h >> 13)) * 1274126177u;
        return static_cast<float>((h ^ (h >> 16)) & 0xFFFFFFu) / 16777216.0f;
    }

    // Kaynağı (düz RGBA) alttakinin üstüne bindirir. keepAlpha: kırpma maskesi; alttakinin alfası korunur ve
    // katman yalnızca onun kapladığı yerde görünür.
    KIVILCIM_BLEND_HD inline void over(float* backdrop, const float* source, float sourceAlpha, int mode, bool keepAlpha) {
        const float backdropAlpha = backdrop[3];
        if (sourceAlpha <= 0.0f || (keepAlpha && backdropAlpha <= 0.0f)) return;
        float blended[3];
        pixel(backdrop, source, mode, blended);
        if (keepAlpha) {
            for (int c = 0; c < 3; ++c) backdrop[c] = clamp01(backdrop[c] + (blended[c] - backdrop[c]) * sourceAlpha);
            return;
        }
        const float outputAlpha = sourceAlpha + backdropAlpha * (1.0f - sourceAlpha);
        for (int c = 0; c < 3; ++c) {
            // Altta görüntü yoksa karışım modu uygulanmaz, katman olduğu gibi görünür.
            const float mixed = (1.0f - backdropAlpha) * source[c] + backdropAlpha * blended[c];
            const float color = (sourceAlpha * mixed + backdropAlpha * (1.0f - sourceAlpha) * backdrop[c]) / outputAlpha;
            backdrop[c] = fminf(1.0f, fmaxf(0.0f, color));
        }
        backdrop[3] = outputAlpha;
    }

} // namespace BlendMath

#endif // KIVILCIM_VISION_KERNELS_BLENDMODES_CUH
