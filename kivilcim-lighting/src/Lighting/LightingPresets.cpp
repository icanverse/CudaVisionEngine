#include "Lighting/LightingPresets.h"

#include <algorithm>
#include <array>

namespace Klight {

namespace {

using Color = std::array<float, 3>;

LightSource light(LightType type, const Color& color, float intensity) {
    LightSource result;
    result.type = type;
    std::copy(color.begin(), color.end(), result.color);
    result.intensity = intensity;
    return result;
}

LightSource sun(const Color& color, float intensity, float azimuth, float elevation) {
    LightSource result = light(LightType::DIRECTIONAL, color, intensity);
    result.azimuth = azimuth;
    result.elevation = elevation;
    return result;
}

LightSource point(const Color& color, float intensity, float x, float y, float height, float radius) {
    LightSource result = light(LightType::POINT, color, intensity);
    result.x = x;
    result.y = y;
    result.height = height;
    result.radius = radius;
    return result;
}

LightSource spot(const Color& color, float intensity, float x, float y, float targetX, float targetY, float angle, float softness) {
    LightSource result = light(LightType::SPOT, color, intensity);
    result.x = x;
    result.y = y;
    result.height = 0.45f;
    result.radius = 1.6f;
    result.targetX = targetX;
    result.targetY = targetY;
    result.coneAngle = angle;
    result.coneSoftness = softness;
    return result;
}

LightingPreset preset(const char* id, const char* name, std::vector<LightSource> lights, const Color& ambient, float ambientIntensity,
                      float specular, float shadowStrength, float shadowSoftness) {
    LightingPreset result{id, name, {}};
    result.settings.lights = std::move(lights);
    std::copy(ambient.begin(), ambient.end(), result.settings.ambientColor);
    result.settings.ambientIntensity = ambientIntensity;
    result.settings.specularStrength = specular;
    result.settings.shadowStrength = shadowStrength;
    result.settings.shadowSoftness = shadowSoftness;
    return result;
}

} // namespace

const std::vector<LightingPreset>& LightingPresets::all() {
    static const std::vector<LightingPreset> presets = {
        preset("gun_batimi", "Gün batımı", {sun({1.0f, 0.56f, 0.26f}, 1.5f, 165.0f, 16.0f)}, {0.70f, 0.62f, 0.88f}, 0.55f, 0.30f, 0.75f, 0.6f),
        preset("studyo", "Stüdyo",
               {spot({1.0f, 0.97f, 0.92f}, 1.7f, 0.12f, 0.08f, 0.5f, 0.55f, 38.0f, 0.8f),
                point({0.90f, 0.95f, 1.0f}, 0.45f, 0.95f, 0.45f, 0.45f, 1.2f)},
               {1.0f, 1.0f, 1.0f}, 0.35f, 0.35f, 0.6f, 0.85f),
        preset("pencere", "Pencere ışığı", {sun({0.93f, 0.97f, 1.0f}, 1.25f, 175.0f, 32.0f)}, {0.95f, 0.97f, 1.0f}, 0.40f, 0.15f, 0.7f, 0.95f),
        preset("ay_isigi", "Ay ışığı", {sun({0.56f, 0.70f, 1.0f}, 0.80f, 60.0f, 48.0f)}, {0.36f, 0.46f, 0.80f}, 0.32f, 0.30f, 0.85f, 0.4f),
        preset("mum_isigi", "Mum ışığı", {point({1.0f, 0.62f, 0.28f}, 1.7f, 0.5f, 0.75f, 0.16f, 0.65f)}, {1.0f, 0.74f, 0.52f}, 0.20f, 0.20f, 0.9f, 0.6f),
        preset("neon", "Neon",
               {point({1.0f, 0.16f, 0.66f}, 1.6f, 0.02f, 0.4f, 0.25f, 0.95f), point({0.10f, 0.86f, 1.0f}, 1.6f, 0.98f, 0.5f, 0.25f, 0.95f)},
               {0.52f, 0.46f, 0.82f}, 0.32f, 0.55f, 0.6f, 0.7f),
        preset("sahne", "Sahne ışığı", {spot({1.0f, 0.96f, 0.88f}, 2.4f, 0.5f, -0.1f, 0.5f, 0.55f, 20.0f, 0.4f)}, {0.70f, 0.74f, 0.95f}, 0.18f, 0.30f, 0.9f, 0.35f),
    };
    return presets;
}

const LightingPreset* LightingPresets::find(std::string_view id) {
    const auto found = std::find_if(all().begin(), all().end(), [&](const LightingPreset& item) { return id == item.id; });
    return found == all().end() ? nullptr : &*found;
}

void LightingPresets::apply(const LightingPreset& preset, LightingSettings& target) {
    const float relief = target.reliefHeight;
    const float smoothing = target.surfaceSmoothing;
    const bool portrait = target.portrait;
    target = preset.settings;
    target.reliefHeight = relief;
    target.surfaceSmoothing = smoothing;
    target.portrait = portrait;
}

} // namespace Klight
