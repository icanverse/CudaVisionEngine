#include "Processing/ShapePipeline.h"

#include "Shape/ShapeRasterizer.h"

namespace Kui {

std::uint64_t ShapePipeline::contentHash(const Kdata::ShapeContent& content, int width, int height) {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mixBytes = [&hash](const void* data, std::size_t size) {
        const unsigned char* bytes = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
    };
    const Kdata::ShapeStyle& style = content.style;
    const int numbers[] = {static_cast<int>(content.type), content.closed ? 1 : 0, static_cast<int>(style.drawMode),
                           style.smooth ? 1 : 0, width, height};
    mixBytes(numbers, sizeof(numbers));
    mixBytes(&style.thickness, sizeof(style.thickness));
    mixBytes(&style.cornerRadius, sizeof(style.cornerRadius));
    mixBytes(style.color, sizeof(style.color));
    mixBytes(content.points.data(), content.points.size() * sizeof(Kutil::RoiPoint));
    if (content.type == Kdata::ShapeType::GRADIENT) {
        const int kind = static_cast<int>(content.gradient.kind);
        mixBytes(&kind, sizeof(kind));
        mixBytes(content.gradient.stops.data(), content.gradient.stops.size() * sizeof(Kutil::GradientStop));
    }
    return hash;
}

void ShapePipeline::reset() {
    renderedBuffers.clear();
    scratch.clear();
    scratch.shrink_to_fit();
}

void ShapePipeline::update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, int projectWidth) {
    const int width = layerStack.getWidth();
    const int height = layerStack.getHeight();
    if (width <= 0 || height <= 0) return;
    const float projectToBuffer = projectWidth > 0 ? static_cast<float>(width) / projectWidth : 1.0f;

    for (const Kdata::Layer& layer : state.layers.layers) {
        if (layer.type != Kdata::LayerType::SHAPE) continue;

        const std::uint64_t hash = contentHash(layer.shape, width, height);
        if (const auto current = layerStack.pixelBuffer(layer.id)) {
            const auto it = renderedBuffers.find(current.get());
            if (it != renderedBuffers.end() && it->second == hash) continue;   // güncel
        }
        Kutil::ShapeRasterizer::render(layer.shape, width, height, projectToBuffer, scratch);
        if (!layerStack.replacePixels(layer.id, scratch.data())) continue;

        if (renderedBuffers.size() >= MAX_REMEMBERED_BUFFERS) renderedBuffers.clear();
        renderedBuffers[layerStack.pixelBuffer(layer.id).get()] = hash;
    }
}

} // namespace Kui
