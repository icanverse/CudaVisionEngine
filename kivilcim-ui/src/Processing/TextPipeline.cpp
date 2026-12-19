#include "Processing/TextPipeline.h"

#include <cstring>

namespace Kui {

std::uint64_t TextPipeline::contentHash(const Kdata::TextContent& content, int width, int height) {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mixBytes = [&hash](const void* data, std::size_t size) {
        const unsigned char* bytes = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
    };
    mixBytes(content.text.data(), content.text.size());
    mixBytes(&content.x, sizeof(content.x));
    mixBytes(&content.y, sizeof(content.y));
    mixBytes(&content.boxWidth, sizeof(content.boxWidth));
    const Kdata::TextStyle& style = content.style;
    mixBytes(style.fontFamily.data(), style.fontFamily.size());
    mixBytes(&style.fontSize, sizeof(style.fontSize));
    mixBytes(style.color, sizeof(style.color));
    const int flags = static_cast<int>(style.alignment) | (style.isBold ? 8 : 0) | (style.isItalic ? 16 : 0) |
                      (style.isUnderline ? 32 : 0) | (style.isStrikethrough ? 64 : 0) |
                      (style.hasOutline ? 128 : 0) | (style.hasShadow ? 256 : 0);
    mixBytes(&flags, sizeof(flags));
    const float metrics[] = {style.letterSpacing, style.lineSpacing, style.outlineWidth, style.shadowOffsetX,
                             style.shadowOffsetY, style.shadowBlur};
    mixBytes(metrics, sizeof(metrics));
    mixBytes(style.outlineColor, sizeof(style.outlineColor));
    mixBytes(style.shadowColor, sizeof(style.shadowColor));
    mixBytes(&width, sizeof(width));
    mixBytes(&height, sizeof(height));
    return hash;
}

void TextPipeline::reset() {
    renderedBuffers.clear();
    scratch.clear();
    scratch.shrink_to_fit();
}

void TextPipeline::update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, int projectWidth) {
    const int width = layerStack.getWidth();
    const int height = layerStack.getHeight();
    if (width <= 0 || height <= 0) return;

    const float projectToBuffer = projectWidth > 0 ? static_cast<float>(width) / projectWidth : 1.0f;

    for (Kdata::Layer& layer : state.layers.layers) {
        if (layer.type != Kdata::LayerType::TEXT) continue;

        const std::uint64_t hash = contentHash(layer.text, width, height);
        const auto current = layerStack.pixelBuffer(layer.id);
        if (current) {
            const auto it = renderedBuffers.find(current.get());
            if (it != renderedBuffers.end() && it->second == hash) continue;   // güncel
        }

        const Kdata::TextContent& content = layer.text;
        Kutil::TextLayout layout;
        rasterizer.render(content.text, content.x, content.y, content.boxWidth, content.style, width, height, projectToBuffer,
                          scratch, layout);
        if (!layerStack.replacePixels(layer.id, scratch.data())) continue;

        layer.text.boundsX = layout.left / width;
        layer.text.boundsY = layout.top / height;
        layer.text.boundsWidth = layout.width / width;
        layer.text.boundsHeight = layout.height / height;

        if (renderedBuffers.size() >= MAX_REMEMBERED_BUFFERS) renderedBuffers.clear();
        renderedBuffers[layerStack.pixelBuffer(layer.id).get()] = hash;
    }
}

} // namespace Kui
