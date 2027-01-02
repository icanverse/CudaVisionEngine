#include "Processing/LightingPipeline.h"

#include "Processing/LayerStack.h"

#include <cstring>
#include <iterator>
#include <vector>

namespace Kui {

std::uint64_t LightingPipeline::settingsHash(const Klight::LightingSettings& settings) {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mix = [&hash](const void* data, std::size_t size) {
        const unsigned char* bytes = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
    };
    for (const Klight::LightSource& light : settings.lights) {
        const int type = static_cast<int>(light.type);
        mix(&type, sizeof(type));
        mix(&light.enabled, sizeof(light.enabled));
        mix(light.color, sizeof(light.color));
        const float values[] = {light.intensity, light.x, light.y, light.height, light.radius, light.azimuth,
                                light.elevation, light.targetX, light.targetY, light.coneAngle, light.coneSoftness};
        mix(values, sizeof(values));
    }
    mix(settings.ambientColor, sizeof(settings.ambientColor));
    const float globals[] = {settings.ambientIntensity, settings.reliefHeight, settings.specularStrength,
                             settings.shininess, settings.shadowStrength, settings.shadowSoftness,
                             settings.surfaceSmoothing};
    mix(globals, sizeof(globals));
    mix(&settings.shadows, sizeof(settings.shadows));
    mix(&settings.portrait, sizeof(settings.portrait));
    mix(&settings.keepEdges, sizeof(settings.keepEdges));
    const std::size_t count = settings.lights.size();
    mix(&count, sizeof(count));
    return hash;
}

void LightingPipeline::reset() {
    entries.clear();
}

const Klight::LightingRenderer* LightingPipeline::find(int layerId) const {
    const auto it = entries.find(layerId);
    if (it == entries.end() || !it->second.valid || !it->second.renderer) return nullptr;
    return it->second.renderer.get();
}

void LightingPipeline::update(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    std::vector<int> alive;

    for (const Kdata::Layer& layer : state.layers.layers) {
        if (layer.type != Kdata::LayerType::LIGHT) continue;
        alive.push_back(layer.id);

        Entry& entry = entries[layer.id];
        const Kdepth::DepthLayerDocument* document = layerStack.getDepthDocument(layer.lightDepthLayerId);
        if (document == nullptr || !document->isReady()) {
            if (entry.valid) layerStack.markContentChanged();   // derinlik silindi: ışık etkisizleşir
            entry.valid = false;
            entry.signature = 0;
            continue;
        }

        const std::uint64_t signature = settingsHash(layer.lighting) ^ (document->getRevision() * 0x9E3779B97F4A7C15ULL) ^
                                        (static_cast<std::uint64_t>(layer.lightDepthLayerId) << 32);
        if (entry.valid && entry.signature == signature) continue;

        if (!entry.renderer) entry.renderer = std::make_unique<Klight::LightingRenderer>();
        const Kdepth::DepthMap& depth = document->getDepth();
        entry.valid = entry.renderer->render(depth.data(), depth.getWidth(), depth.getHeight(), layer.lighting);
        entry.signature = signature;
        layerStack.markContentChanged();
    }

    // Silinen ışık katmanları
    for (auto it = entries.begin(); it != entries.end();) {
        bool found = false;
        for (int id : alive) found = found || id == it->first;
        it = found ? std::next(it) : entries.erase(it);
    }
}

} // namespace Kui
