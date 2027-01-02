#include "Processing/LayerThumbnails.h"

#include "OperationWrapper.cuh"
#include "TextureUtility/TextureUtility.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <vector>

namespace Kui {

namespace {

constexpr double STROKE_INTERVAL = 0.2;   // vuruş sürerken yenileme aralığı (saniye)

bool hasThumbnail(const Kdata::Layer& layer) {
    return !layer.isBackground && (layer.type == Kdata::LayerType::PIXEL || layer.type == Kdata::LayerType::TEXT ||
                                    layer.type == Kdata::LayerType::SMART);
}

} // namespace

void LayerThumbnails::update(Kdata::LayerData& layers, const LayerStack& layerStack, double now) {
    // Silinen katmanların dokusu bırakılır.
    std::erase_if(entries, [&](const auto& item) {
        const int index = Kdata::LayerTree::indexOf(layers, item.first);
        if (index >= 0 && hasThumbnail(layers.layers[index])) return false;
        TextureUtility::deleteTexture(item.second.texture);
        return true;
    });

    bool refreshed = false;
    for (int i = 0; i < static_cast<int>(layers.layers.size()); ++i) {
        Kdata::Layer& layer = layers.layers[i];
        if (layer.isBackground) continue;   // projenin küçük resmini kullanır
        layer.thumbnailTextureID = 0;
        if (!hasThumbnail(layer)) continue;
        const auto pixels = layerStack.pixelBuffer(layer.id);
        if (!pixels) continue;

        Entry& entry = entries[layer.id];
        const bool replaced = entry.source.lock() != pixels;
        if (replaced) entry.stale = true;
        // Vuruşlar tampona yerinde yazar ve hep seçili katmandadır.
        if (i == layers.activeLayerIndex && entry.revision != layerStack.getContentRevision()) {
            entry.stale = true;
            entry.revision = layerStack.getContentRevision();
        }
        if (entry.stale && !refreshed && (replaced || now - entry.refreshedAt >= STROKE_INTERVAL)) {
            refreshed = true;
            entry.stale = false;
            entry.source = pixels;
            entry.refreshedAt = now;
            if (!refresh(entry, *pixels, layerStack.getWidth(), layerStack.getHeight())) {
                TextureUtility::deleteTexture(entry.texture);
                entry.texture = 0;
            }
        }
        layer.thumbnailTextureID = entry.texture;
    }
}

bool LayerThumbnails::refresh(Entry& entry, const LayerStack::PixelBuffer& pixels, int width, int height) {
    if (width <= 0 || height <= 0) return false;
    try {
        const float scale = std::min(1.0f, static_cast<float>(SIDE) / static_cast<float>(std::max(width, height)));
        const int w = std::max(1, static_cast<int>(std::lround(width * scale)));
        const int h = std::max(1, static_cast<int>(std::lround(height * scale)));
        const std::size_t count = static_cast<std::size_t>(w) * h * 4;
        LayerStack::PixelBuffer small(count);
        OperationWrapper::resizeRgba8(pixels.data(), width, height, small.data(), w, h);
        std::vector<unsigned char> host(count);
        small.copyToHost(host.data(), count);

        if (entry.texture != 0 && entry.width == w && entry.height == h) {
            glBindTexture(GL_TEXTURE_2D, entry.texture);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, host.data());
            glBindTexture(GL_TEXTURE_2D, 0);
            return true;
        }
        TextureUtility::deleteTexture(entry.texture);
        entry.texture = TextureUtility::createTextureFromPixels(host.data(), w, h);
        entry.width = w;
        entry.height = h;
        return entry.texture != 0;
    } catch (const std::exception& error) {
        std::cerr << "[LayerThumbnails] Kucuk resim uretilemedi: " << error.what() << "\n";
        return false;
    }
}

void LayerThumbnails::release() {
    for (auto& [id, entry] : entries) TextureUtility::deleteTexture(entry.texture);
    entries.clear();
}

} // namespace Kui
