#include "Presentation/TransitionPlayer.h"

#include "TextureUtility/CudaDynamicTexture.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace Kui {

namespace {

Krender::TransitionFrame makeFrame(const Krender::TransitionDefinition& definition, const Kdata::PageTransition& settings,
                                   float progress, int width, int height) {
    Krender::TransitionFrame frame;
    frame.width = width;
    frame.height = height;
    frame.progress = std::clamp(progress, 0.0f, 1.0f);
    frame.seconds = frame.progress * settings.duration;
    frame.direction = static_cast<Krender::TransitionDirection>(std::clamp(settings.direction, 0, 3));
    frame.values = definition.defaultValues();
    for (std::size_t i = 0; i < definition.parameters.size() && i < frame.values.size(); ++i) {
        const Krender::ParameterDefinition& parameter = definition.parameters[i];
        const auto found = settings.values.find(parameter.key);
        if (found != settings.values.end()) frame.values[i] = std::clamp(found->second, parameter.minimum, parameter.maximum);
    }
    return frame;
}

} // namespace

TransitionPlayer::TransitionPlayer() = default;
TransitionPlayer::~TransitionPlayer() = default;

void TransitionPlayer::release() {
    renderer.reset();
    target.reset();
    pixels.clear();
    pixels.shrink_to_fit();
}

bool TransitionPlayer::capture(Slot slot, unsigned int texture, float pageWidth, float pageHeight, const Kdata::CropData* crop) {
    if (texture == 0) return false;
    GLint width = 0;
    GLint height = 0;
    glBindTexture(GL_TEXTURE_2D, texture);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &width);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &height);
    if (width <= 0 || height <= 0) {
        glBindTexture(GL_TEXTURE_2D, 0);
        return false;
    }
    pixels.resize(static_cast<std::size_t>(width) * height * 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glBindTexture(GL_TEXTURE_2D, 0);
    // Gösterimin zemini siyahtır: saydam pikseller ekrandaki gibi siyahla karışır.
    for (std::size_t i = 0; i < pixels.size(); i += 4) {
        const unsigned alpha = pixels[i + 3];
        if (alpha == 255) continue;
        for (int c = 0; c < 3; ++c) pixels[i + c] = static_cast<unsigned char>((pixels[i + c] * alpha + 127) / 255);
        pixels[i + 3] = 255;
    }
    if (!renderer) renderer = std::make_unique<Krender::TransitionRenderer>();
    if (!renderer->setImage(slot, pixels.data(), width, height)) return false;

    Source source;
    if (crop != nullptr && crop->isCropped()) {
        source.left = crop->left;
        source.right = crop->right;
        source.bottom = 1.0f - crop->bottom;
        source.top = 1.0f - crop->top;
    }
    source.width = std::max((pageWidth > 0.0f ? pageWidth : static_cast<float>(width)) * (source.right - source.left), 1.0f);
    source.height = std::max((pageHeight > 0.0f ? pageHeight : static_cast<float>(height)) * (source.top - source.bottom), 1.0f);
    sources[static_cast<int>(slot)] = source;
    return true;
}

bool TransitionPlayer::captureBlack(Slot slot) {
    const unsigned char black[4] = {0, 0, 0, 255};
    if (!renderer) renderer = std::make_unique<Krender::TransitionRenderer>();
    sources[static_cast<int>(slot)] = Source{};
    return renderer->setImage(slot, black, 1, 1);
}

bool TransitionPlayer::captureImage(Slot slot, const unsigned char* rgba, int width, int height) {
    if (!renderer) renderer = std::make_unique<Krender::TransitionRenderer>();
    Source source;
    source.width = static_cast<float>(width);
    source.height = static_cast<float>(height);
    sources[static_cast<int>(slot)] = source;
    return renderer->setImage(slot, rgba, width, height);
}

bool TransitionPlayer::renderPixels(const Krender::TransitionDefinition& definition, const Kdata::PageTransition& settings,
                                    float progress, int width, int height, std::vector<unsigned char>& rgba) {
    if (!renderer || !renderer->ready() || width <= 0 || height <= 0) return false;
    return renderer->renderToMemory(definition, makeFrame(definition, settings, progress, width, height), rgba);
}

unsigned int TransitionPlayer::render(const Krender::TransitionDefinition& definition, const Kdata::PageTransition& settings,
                                      float progress, int width, int height) {
    if (!renderer || !renderer->ready() || width <= 0 || height <= 0) return 0;
    if (!target || target->getWidth() != width || target->getHeight() != height) {
        target.reset();
        target = std::make_unique<CudaDynamicTexture>(width, height, true);
    }
    Krender::TransitionFrame frame = makeFrame(definition, settings, progress, width, height);
    const auto fit = [&](const Source& source) {
        Krender::TransitionFit result = Krender::TransitionFit::contain(source.width, source.height, static_cast<float>(width),
                                                                        static_cast<float>(height));
        result.source[0] = source.left;
        result.source[1] = source.bottom;
        result.source[2] = source.right;
        result.source[3] = source.top;
        return result;
    };
    frame.fromFit = fit(sources[0]);
    frame.toFit = fit(sources[1]);

    const cudaSurfaceObject_t surface = target->map();
    if (surface == 0) return 0;
    frame.out = surface;
    bool ok = renderer->render(definition, frame);
    ok = cudaDeviceSynchronize() == cudaSuccess && ok;
    target->unmap();
    return ok ? target->getTextureID() : 0;
}

const Krender::TransitionDefinition* transitionOf(const Kdata::PageData& page) {
    return page.transition.id.empty() ? nullptr : Krender::TransitionRegistry::find(page.transition.id);
}

} // namespace Kui
