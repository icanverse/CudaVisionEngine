#include "Render/AdjustmentAdvisor.h"

#include "Render/AdjustmentRegistry.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace Krender {

namespace {

using Value = AdjustmentAdvisor::Value;
using Wish = AdjustmentAdvisor::Wish;
namespace Ids = AdjustmentIds;

// Hedef değerler: ortalama bir fotoğrafta beklenen dağılım.
constexpr float TARGET_MEDIAN = 0.44f;
constexpr float TARGET_SPREAD = 0.65f;
constexpr float TARGET_SATURATION = 0.42f;
constexpr float COLOR_SHIFT_PER_STEP = 0.15f / 100.0f;   // Sıcaklık / Ton kaydırıcısının bir adımı
constexpr float MIN_NEUTRAL_SHARE = 0.10f;               // bunun altında renk kayması ölçümüne güvenilmez

// Pozlama en parlak bölgeyi taşırmayacak kadar; kalanı orta tonları açan gama ile.
void brighten(const ImageAnalysis& a, float stops, std::vector<Value>& out) {
    const float room = std::max(0.0f, std::log2(1.0f / std::max(a.brightest, 0.02f)));
    const float exposure = std::min(stops, room);
    if (exposure > 0.04f) out.push_back({Ids::EXPOSURE_GAMMA, "pozlama", exposure});
    const float rest = stops - exposure;
    if (rest <= 0.04f) return;
    const float median = std::clamp(a.median * std::exp2(exposure), 0.02f, 0.8f);
    // median^(1/gama) = median · 2^rest
    const float inverse = std::clamp(1.0f + rest / std::log2(median), 0.4f, 1.0f);
    out.push_back({Ids::EXPOSURE_GAMMA, "gama", 1.0f / inverse});
}

float stopsTo(float target, const ImageAnalysis& a) {
    return std::log2(target / std::clamp(a.median, 0.02f, 1.0f));
}

void denoise(const ImageAnalysis& a, float strength, std::vector<Value>& out) {
    const float amount = std::clamp((8.0f + a.noise * 1900.0f) * strength, 10.0f, 90.0f);
    out.push_back({Ids::DENOISE, "parlaklik", amount});
    out.push_back({Ids::DENOISE, "renk", amount});
}

void shiftColor(const char* parameter, float shift, std::vector<Value>& out) {
    out.push_back({Ids::COLOR_BALANCE, parameter, std::clamp(shift / COLOR_SHIFT_PER_STEP, -100.0f, 100.0f)});
}

// Gürültüyü keskinleştirme büyütür: gürültülü görselde daha az.
float sharpening(const ImageAnalysis& a) {
    const float wanted = std::clamp((0.8f - a.sharpness) * 1.5f, 0.25f, 1.0f);
    return wanted * std::clamp(1.0f - a.noise * 20.0f, 0.4f, 1.0f);
}

std::vector<Value> automatic(const ImageAnalysis& a, float strength) {
    std::vector<Value> out;
    if (a.noise > 0.012f) denoise(a, 0.8f * strength, out);
    if (a.tiltConfidence > 0.5f && std::fabs(a.tilt) > 0.4f && std::fabs(a.tilt) < 8.0f) {
        out.push_back({Ids::PERSPECTIVE, "aci", a.tilt});
    }
    if (a.neutralShare > 0.2f) {
        // Kaymanın bir kısmı ortamın kendi ışığıdır: tamamı giderilmez.
        if (std::fabs(a.warmth) > 0.05f) shiftColor("sicaklik", -a.warmth * 0.5f * 0.7f * strength, out);
        if (std::fabs(a.green) > 0.02f) shiftColor("ton", a.green * 0.7f * strength, out);
    }
    // Yalnızca belirgin koyu / açık görsel; alacakaranlık ve kar sahnesi orta griye çekilmez.
    if (a.median < 0.27f) brighten(a, std::min(stopsTo(0.36f, a) * 0.7f, 1.4f) * strength, out);
    else if (a.median > 0.72f) out.push_back({Ids::EXPOSURE_GAMMA, "pozlama", std::max(stopsTo(0.60f, a), -0.6f) * strength});
    if (a.spread() < 0.42f) out.push_back({Ids::BRIGHTNESS_CONTRAST, "kontrast", 1.0f + std::clamp(0.5f / std::max(a.spread(), 0.1f) - 1.0f, 0.08f, 0.35f) * strength});
    if (a.clippedBright > 0.03f) out.push_back({Ids::SHADOWS_HIGHLIGHTS, "isik", -0.2f * strength});
    if (a.saturation < 0.18f && a.saturation > 0.04f) out.push_back({Ids::HUE_SATURATION, "doygunluk", 1.0f + 0.2f * strength});
    if (a.sharpness > 0.0f && a.sharpness < 0.45f && a.noise < 0.012f) out.push_back({Ids::BLUR_SHARPEN, "netlik", sharpening(a) * 0.7f * strength});
    return out;
}

} // namespace

std::vector<Value> AdjustmentAdvisor::advise(const ImageAnalysis& a, Wish wish, int direction, float strength) {
    std::vector<Value> out;
    if (!a.valid) return out;
    const bool up = direction >= 0;
    // Ölçüm isteğe karşı çıksa da (zaten parlak görseli aydınlatma) istek yerine gelir: en küçük adım vardır.
    switch (wish) {
        case Wish::EXPOSURE:
            if (up) brighten(a, std::clamp(stopsTo(TARGET_MEDIAN, a) * 0.8f, 0.35f, 1.8f) * strength, out);
            else out.push_back({Ids::EXPOSURE_GAMMA, "pozlama", std::clamp(stopsTo(TARGET_MEDIAN, a) * 0.8f, -1.5f, -0.35f) * strength});
            break;
        case Wish::CONTRAST:
            out.push_back({Ids::BRIGHTNESS_CONTRAST, "kontrast",
                           up ? 1.0f + std::clamp(TARGET_SPREAD / std::max(a.spread(), 0.05f) - 1.0f, 0.12f, 0.5f) * strength
                              : 1.0f - std::clamp((a.spread() - 0.5f) * 0.7f, 0.12f, 0.35f) * strength});
            break;
        case Wish::SATURATION:
            out.push_back({Ids::HUE_SATURATION, "doygunluk",
                           up ? 1.0f + std::clamp((TARGET_SATURATION - a.saturation) * 1.3f, 0.15f, 0.55f) * strength
                              : 1.0f - std::clamp((a.saturation - 0.25f) * 0.9f, 0.15f, 0.45f) * strength});
            break;
        case Wish::WARMTH: {
            const float cast = a.neutralShare > MIN_NEUTRAL_SHARE ? -a.warmth * 0.5f : 0.0f;   // kaymayı gideren kaydırma
            shiftColor("sicaklik", (up ? std::clamp(cast, 0.025f, 0.15f) : std::clamp(cast, -0.15f, -0.025f)) * strength, out);
            break;
        }
        case Wish::TINT: {
            const float cast = a.neutralShare > MIN_NEUTRAL_SHARE ? a.green : 0.0f;
            shiftColor("ton", (up ? std::clamp(cast, 0.015f, 0.15f) : std::clamp(cast, -0.15f, -0.015f)) * strength, out);
            break;
        }
        case Wish::SHADOWS:
            out.push_back({Ids::SHADOWS_HIGHLIGHTS, "golge",
                           up ? std::clamp((0.25f - a.shadows) * 0.9f, 0.10f, 0.25f) * strength
                              : -std::clamp(a.shadows * 0.7f, 0.06f, 0.20f) * strength});
            break;
        case Wish::HIGHLIGHTS:
            out.push_back({Ids::SHADOWS_HIGHLIGHTS, "isik",
                           up ? 0.12f * strength
                              : -std::clamp((a.highlights - 0.7f) * 0.6f + a.clippedBright * 1.5f, 0.12f, 0.35f) * strength});
            break;
        case Wish::SHARPNESS:
            out.push_back({Ids::BLUR_SHARPEN, "netlik", std::min(sharpening(a) * strength, 2.0f)});
            break;
        case Wish::BLUR: {
            // Yarıçap piksel cinsindendir: aynı görünüm için görsel büyüdükçe artar.
            const float radius = static_cast<float>(std::max(a.width, a.height)) / 400.0f * strength;
            out.push_back({Ids::BLUR_SHARPEN, "bulaniklik", std::clamp(std::round(radius), 1.0f, 20.0f)});
            break;
        }
        case Wish::NOISE:
            denoise(a, strength, out);
            break;
        case Wish::STRAIGHTEN:
            if (a.tiltConfidence > 0.3f && std::fabs(a.tilt) > 0.2f) out.push_back({Ids::PERSPECTIVE, "aci", a.tilt});
            break;
        case Wish::AUTOMATIC:
            return automatic(a, strength);
    }
    return out;
}

std::optional<Wish> AdjustmentAdvisor::parse(const std::string& name) {
    static const std::map<std::string, Wish> names = {
        {"pozlama", Wish::EXPOSURE}, {"kontrast", Wish::CONTRAST}, {"doygunluk", Wish::SATURATION}, {"sicaklik", Wish::WARMTH},
        {"yesil_macenta", Wish::TINT}, {"golgeler", Wish::SHADOWS}, {"isiklar", Wish::HIGHLIGHTS}, {"netlik", Wish::SHARPNESS},
        {"bulaniklik", Wish::BLUR}, {"gurultu", Wish::NOISE}, {"ufuk", Wish::STRAIGHTEN}, {"otomatik", Wish::AUTOMATIC}};
    const auto found = names.find(name);
    return found == names.end() ? std::nullopt : std::optional(found->second);
}

} // namespace Krender
