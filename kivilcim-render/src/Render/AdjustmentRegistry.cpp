#include "Render/AdjustmentRegistry.h"

#include "EngineFactory/EngineFactory.cuh"

#include <algorithm>
#include <cmath>
#include <mutex>

namespace Krender {

namespace {

constexpr float EPSILON = 1e-4f;

// Arayüz kaydırıcılarından kernel parametrelerine dönüşüm.
// Sıcaklık ve ton arayüzde -100..100'dür; kernel kanala doğrudan ekler (0..1).
constexpr float WHITE_BALANCE_SCALE = 0.15f / 100.0f;

bool isNot(float value, float neutral) {
    return std::fabs(value - neutral) > EPSILON;
}

// Parlaklık, kontrast, gölge/ışık ve gama RGB'de yapılır: HSV'de yalnızca V
// değişince siyaha yakın piksellerin kararsız S/H değerleri renkli lekeye
// dönüşür (JPEG'in karanlık bloklarında gri yama + renkli benek).
void brightnessContrast(EngineFactory& vision, const AdjustmentValues& v) {
    if (isNot(v[0], 0.0f)) vision.applyBrightnessRgb(v[0]);
    if (isNot(v[1], 1.0f)) vision.applyContrastRgb(v[1], 0.5f);
}

void colorBalance(EngineFactory& vision, const AdjustmentValues& v) {
    if (isNot(v[0], 0.0f)) vision.applyTemperature(v[0] * WHITE_BALANCE_SCALE);
    if (isNot(v[1], 0.0f)) vision.applyTint(v[1] * WHITE_BALANCE_SCALE);
}

void exposureGamma(EngineFactory& vision, const AdjustmentValues& v) {
    if (isNot(v[0], 0.0f)) vision.applyExposure(v[0]);
    // Kernel c^gamma uygular; kaydırıcı sağa gittikçe aydınlatsın diye tersi verilir.
    if (isNot(v[1], 1.0f)) vision.applyGammaRgb(1.0f / std::fmax(v[1], 0.01f));
}

void shadowsHighlights(EngineFactory& vision, const AdjustmentValues& v) {
    if (isNot(v[0], 0.0f) || isNot(v[1], 0.0f)) vision.applyShadowsHighlightsRgb(v[0], v[1]);
}

// HSV yalnızca renk işlemleri için.
void hueSaturation(EngineFactory& vision, const AdjustmentValues& v) {
    if (!isNot(v[0], 0.0f) && !isNot(v[1], 1.0f) && !isNot(v[2], 1.0f)) return;
    vision.rgbToHsv();
    if (isNot(v[0], 0.0f)) vision.applyHueShift(v[0]);
    if (isNot(v[1], 1.0f)) vision.applySaturation(v[1]);
    if (isNot(v[2], 1.0f)) vision.applyLightness(v[2]);
    vision.hsvToRgb();
}

void blurSharpen(EngineFactory& vision, const AdjustmentValues& v) {
    const int blurRadius = static_cast<int>(std::lround(v[0]));
    if (blurRadius > 0) vision.applyBoxBlur(blurRadius);
    if (isNot(v[1], 0.0f)) vision.applySharpen(v[1]);
}

std::vector<AdjustmentDefinition> builtins() {
    std::vector<AdjustmentDefinition> list;
    list.push_back({AdjustmentIds::BRIGHTNESS_CONTRAST, "Parlaklık / Kontrast", "Brightness / Contrast",
                    {{"parlaklik", "Parlaklık", "Brightness", 0.0f, -1.0f, 1.0f},
                     {"kontrast", "Kontrast", "Contrast", 1.0f, 0.0f, 3.0f}},
                    brightnessContrast});
    list.push_back({AdjustmentIds::COLOR_BALANCE, "Renk dengesi", "Color balance",
                    {{"sicaklik", "Sıcaklık", "Temperature", 0.0f, -100.0f, 100.0f},
                     {"ton", "Ton", "Tint", 0.0f, -100.0f, 100.0f}},
                    colorBalance});
    list.push_back({AdjustmentIds::EXPOSURE_GAMMA, "Pozlama / Gama", "Exposure / Gamma",
                    {{"pozlama", "Pozlama", "Exposure", 0.0f, -5.0f, 5.0f},
                     {"gama", "Gama", "Gamma", 1.0f, 0.1f, 3.0f}},
                    exposureGamma});
    list.push_back({AdjustmentIds::SHADOWS_HIGHLIGHTS, "Gölge / Işık", "Shadows / Highlights",
                    {{"golge", "Gölge", "Shadows", 0.0f, -1.0f, 1.0f},
                     {"isik", "Işık", "Highlights", 0.0f, -1.0f, 1.0f}},
                    shadowsHighlights});
    list.push_back({AdjustmentIds::HUE_SATURATION, "Ton / Doygunluk", "Hue / Saturation",
                    {{"aci", "Ton açısı", "Hue", 0.0f, -180.0f, 180.0f},
                     {"doygunluk", "Doygunluk", "Saturation", 1.0f, 0.0f, 3.0f},
                     {"aciklik", "Açıklık", "Lightness", 1.0f, 0.0f, 3.0f}},
                    hueSaturation});
    list.push_back({AdjustmentIds::BLUR_SHARPEN, "Bulanıklık / Netlik", "Blur / Sharpen",
                    {{"bulaniklik", "Bulanıklık", "Blur", 0.0f, 0.0f, 50.0f},
                     {"netlik", "Netlik", "Sharpen", 0.0f, 0.0f, 5.0f}},
                    blurSharpen});
    return list;
}

struct RegistryState {
    std::mutex mutex;
    std::vector<AdjustmentDefinition> definitions = builtins();
};

RegistryState& state() {
    static RegistryState instance;
    return instance;
}

} // namespace

AdjustmentValues AdjustmentDefinition::neutralValues() const {
    AdjustmentValues values{};
    for (std::size_t i = 0; i < parameters.size() && i < values.size(); ++i) values[i] = parameters[i].neutral;
    return values;
}

bool AdjustmentDefinition::isNeutral(const AdjustmentValues& values) const {
    for (std::size_t i = 0; i < parameters.size() && i < values.size(); ++i) {
        if (isNot(values[i], parameters[i].neutral)) return false;
    }
    return true;
}

int AdjustmentDefinition::parameterIndex(const std::string& key) const {
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i].key == key) return static_cast<int>(i);
    }
    return -1;
}

bool AdjustmentRegistry::add(AdjustmentDefinition definition) {
    if (definition.id.empty() || definition.apply == nullptr ||
        definition.parameters.size() > static_cast<std::size_t>(MAX_ADJUSTMENT_PARAMETERS)) {
        return false;
    }
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    const bool exists = std::any_of(registry.definitions.begin(), registry.definitions.end(),
                                    [&](const AdjustmentDefinition& d) { return d.id == definition.id; });
    if (exists) return false;
    registry.definitions.push_back(std::move(definition));
    return true;
}

const AdjustmentDefinition* AdjustmentRegistry::find(const std::string& id) {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    for (const AdjustmentDefinition& definition : registry.definitions) {
        if (definition.id == id) return &definition;
    }
    return nullptr;
}

const std::vector<AdjustmentDefinition>& AdjustmentRegistry::all() {
    return state().definitions;
}

bool AdjustmentRegistry::apply(EngineFactory& engine, const std::string& id, const AdjustmentValues& values) {
    const AdjustmentDefinition* definition = find(id);
    if (definition == nullptr) return false;
    definition->apply(engine, values);
    return true;
}

} // namespace Krender
