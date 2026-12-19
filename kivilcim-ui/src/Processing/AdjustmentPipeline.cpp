#include "Processing/AdjustmentPipeline.h"

#include <cuda_runtime.h>

#include "EngineFactory/EngineFactory.cuh"
#include "OperationWrapper.cuh"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "Processing/LightingPipeline.h"
#include "Processing/MaterialPipeline.h"
#include "Processing/SelectionPipeline.h"
#include "TextureUtility/CudaDynamicTexture.cuh"
#include "TextureUtility/TextureUtility.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <iterator>

namespace Kui {

namespace {

// Arayüz kaydırıcılarından kernel parametrelerine dönüşüm.
// Sıcaklık ve ton arayüzde -100..100'dür; kernel kanala doğrudan ekler (0..1).
constexpr float TEMPERATURE_SCALE = 0.15f / 100.0f;
constexpr float TINT_SCALE = 0.15f / 100.0f;
constexpr float EPSILON = 1e-4f;

bool isNot(float value, float neutral) {
    return std::fabs(value - neutral) > EPSILON;
}


} // namespace

AdjustmentPipeline::AdjustmentPipeline() = default;

AdjustmentPipeline::~AdjustmentPipeline() {
    release();
}

bool AdjustmentPipeline::loadSource(const std::string& imagePath, int maxProxySide) {
    release();

    int width = 0;
    int height = 0;
    int sourceWidth = 0;
    int sourceHeight = 0;
    unsigned char* pixels = TextureUtility::loadFittedPixels(
        imagePath, maxProxySide, CHANNELS, width, height, sourceWidth, sourceHeight
    );

    if (pixels == nullptr) {
        return false;
    }

    const bool loaded = uploadSource(pixels, width, height, sourceWidth, sourceHeight);

    // CPU kopyası artık gerekmez; orijinal VRAM'de.
    std::free(pixels);
    return loaded;
}

bool AdjustmentPipeline::loadSolidColor(int canvasWidth, int canvasHeight, const float rgb[3], int maxProxySide) {
    release();
    if (canvasWidth <= 0 || canvasHeight <= 0 || maxProxySide <= 0) return false;

    const int longSide = std::max(canvasWidth, canvasHeight);
    const double scale = longSide > maxProxySide ? static_cast<double>(maxProxySide) / longSide : 1.0;
    const int width = std::max(1, static_cast<int>(canvasWidth * scale + 0.5));
    const int height = std::max(1, static_cast<int>(canvasHeight * scale + 0.5));

    std::vector<unsigned char> pixels(static_cast<std::size_t>(width) * height * CHANNELS);
    for (std::size_t i = 0; i < pixels.size(); i += CHANNELS) {
        for (int c = 0; c < CHANNELS; ++c) {
            pixels[i + c] = static_cast<unsigned char>(std::clamp(rgb[c], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
    }

    return uploadSource(pixels.data(), width, height, canvasWidth, canvasHeight);
}

bool AdjustmentPipeline::uploadSource(const unsigned char* pixels, int width, int height,
                                      int sourceWidth, int sourceHeight) {
    try {
        const std::size_t byteCount =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * CHANNELS;

        sourcePixels.resizeDiscard(byteCount);
        sourcePixels.copyFromHost(pixels, byteCount);
        compositeBuffer.resizeDiscard(static_cast<std::size_t>(width) * height * 4);
        backgroundRgb.resizeDiscard(static_cast<std::size_t>(width) * height * CHANNELS);

        engine = std::make_unique<EngineFactory>(width, height, CHANNELS);
        displayTexture = std::make_unique<CudaDynamicTexture>(width, height);
    } catch (const std::exception& error) {
        std::cerr << "[AdjustmentPipeline] Kaynak yuklenemedi: " << error.what() << "\n";
        release();
        return false;
    }

    proxyWidth = width;
    proxyHeight = height;
    originalWidth = sourceWidth;
    originalHeight = sourceHeight;
    hasRendered = false;
    backgroundSignature = 0;
    adjustedLayers.clear();
    lastLayers.clear();
    lastContentRevision = ~0ULL;

    std::cout << "[AdjustmentPipeline] Proxy hazir: " << width << "x" << height
              << " (orijinal " << sourceWidth << "x" << sourceHeight << ")\n";
    return true;
}

void AdjustmentPipeline::release() {
    displayTexture.reset();
    engine.reset();
    sourcePixels.reset();
    compositeBuffer.reset();
    backgroundRgb.reset();
    adjustedLayers.clear();
    adjustmentMasks.clear();
    maskScratch.reset();
    backgroundSignature = 0;
    lastLayers.clear();
    lastContentRevision = ~0ULL;

    proxyWidth = 0;
    proxyHeight = 0;
    originalWidth = 0;
    originalHeight = 0;
    hasRendered = false;
}

bool AdjustmentPipeline::isReady() const {
    return engine != nullptr && displayTexture != nullptr && !sourcePixels.empty();
}

bool AdjustmentPipeline::readComposite(std::vector<float>& rgba) const {
    if (!hasRendered || compositeBuffer.empty() || proxyWidth <= 0 || proxyHeight <= 0) return false;
    const std::size_t count = static_cast<std::size_t>(proxyWidth) * proxyHeight * 4;
    rgba.resize(count);
    try {
        compositeBuffer.copyToHost(rgba.data(), count);
    } catch (const std::exception& error) {
        std::cerr << "[AdjustmentPipeline] Birlestirme okunamadi: " << error.what() << "\n";
        return false;
    }
    return true;
}

unsigned int AdjustmentPipeline::getTextureId() const {
    return displayTexture != nullptr ? displayTexture->getTextureID() : 0;
}

const float* AdjustmentPipeline::getAdjustedRgb() const {
    return hasRendered ? backgroundRgb.data() : nullptr;
}

bool AdjustmentPipeline::render(const Kdata::LayerData& layers, const LayerStack& layerStack) {
    if (!isReady()) return false;

    std::vector<LayerSignature> signature;
    signature.reserve(layers.layers.size());
    for (const Kdata::Layer& layer : layers.layers) {
        signature.push_back({layer.id, layer.isVisible, layer.opacity,
                             static_cast<int>(layer.blendMode), static_cast<int>(layer.type),
                             LayerAdjustments::signature(layer.adjustments)});
    }

    if (hasRendered && signature == lastLayers && layerStack.getContentRevision() == lastContentRevision) {
        return false;
    }

    // Hata olsa bile aynı durumla her karede yeniden denenmez.
    lastLayers = std::move(signature);
    lastContentRevision = layerStack.getContentRevision();

    try {
        pruneAdjustmentMasks(layers);

        const Kdata::Layer* background = nullptr;
        for (const Kdata::Layer& layer : layers.layers) {
            if (layer.isBackground) {
                background = &layer;
                break;
            }
        }
        processBackground(background);
        hasRendered = true;

        composite(layers, layerStack);
        return displayTexture->updateFromDeviceData(compositeBuffer.data(), 4, 1.0f);
    } catch (const std::exception& error) {
        std::cerr << "[AdjustmentPipeline] Isleme basarisiz: " << error.what() << "\n";
        return false;
    }
}

void AdjustmentPipeline::processBackground(const Kdata::Layer* background) {
    static const std::vector<Kdata::LayerAdjustment> noAdjustments;
    const std::vector<Kdata::LayerAdjustment>& adjustments = background ? background->adjustments : noAdjustments;

    const std::uint64_t signature = LayerAdjustments::signature(adjustments);
    if (hasRendered && signature == backgroundSignature) return;

    // Her seferinde değişmeyen orijinalden başlanır (tahribatsız).
    engine->loadFromVRAM(sourcePixels.data());
    applyAdjustments(adjustments);
    backgroundRgb.copyFromDevice(engine->getDeviceData(), backgroundRgb.size());
    backgroundSignature = signature;
}

const unsigned char* AdjustmentPipeline::processPixelLayer(const Kdata::Layer& layer, const unsigned char* pixels,
                                                           unsigned long long contentRevision) {
    if (!LayerAdjustments::hasVisible(layer.adjustments)) {
        adjustedLayers.erase(layer.id);
        return pixels;
    }

    // İçerik değişmeden yalnızca başka katman değiştiyse önbellek kullanılır.
    const std::uint64_t signature = LayerAdjustments::signature(layer.adjustments) ^
                                    (static_cast<std::uint64_t>(contentRevision) * 0x9E3779B97F4A7C15ull);
    AdjustedLayer& cached = adjustedLayers[layer.id];
    if (!cached.pixels.empty() && cached.signature == signature) {
        return cached.pixels.data();
    }

    cached.pixels.resizeDiscard(static_cast<std::size_t>(proxyWidth) * proxyHeight * 4);
    OperationWrapper::convertRgba8ToRgb(pixels, engine->getDeviceData(), proxyWidth, proxyHeight, CHANNELS);
    applyAdjustments(layer.adjustments);
    OperationWrapper::convertRgbToRgba8KeepAlpha(engine->getDeviceData(), pixels, cached.pixels.data(),
                                                 proxyWidth, proxyHeight, CHANNELS);
    cached.signature = signature;
    return cached.pixels.data();
}

void AdjustmentPipeline::composite(const Kdata::LayerData& layers, const LayerStack& layerStack) {
    // Arka plan katmanı gizliyse tuval saydam başlar (dama deseni görünür).
    float backgroundAlpha = 1.0f;
    for (const Kdata::Layer& layer : layers.layers) {
        if (layer.isBackground) {
            backgroundAlpha = layer.isVisible ? std::clamp(layer.opacity, 0.0f, 1.0f) : 0.0f;
            break;
        }
    }

    OperationWrapper::initializeCompositeFromRgb(backgroundRgb.data(), compositeBuffer.data(),
                                                 proxyWidth, proxyHeight, CHANNELS, backgroundAlpha);

    // Silinmiş katmanların önbelleği bırakılır.
    for (auto it = adjustedLayers.begin(); it != adjustedLayers.end();) {
        const bool exists = std::any_of(layers.layers.begin(), layers.layers.end(),
                                        [&](const Kdata::Layer& layer) { return layer.id == it->first; });
        it = exists ? std::next(it) : adjustedLayers.erase(it);
    }

    // Alttan üste: yalnızca görünür piksel katmanları.
    for (const Kdata::Layer& layer : layers.layers) {
        // Metin katmanları da piksel tamponuyla birleşir (TextPipeline üretir).
        // Işık katmanı: o ana kadarki birleşimi (altındaki her şeyi) aydınlatır.
        if (layer.type == Kdata::LayerType::LIGHT) {
            const Klight::LightingRenderer* light = lightingSource != nullptr ? lightingSource->find(layer.id) : nullptr;
            if (layer.isVisible && light != nullptr && light->isReady()) {
                OperationWrapper::applyLightingRgba(compositeBuffer.data(), proxyWidth, proxyHeight,
                                                    light->shade(), light->specular(), light->getWidth(), light->getHeight(),
                                                    layer.opacity);
            }
            continue;
        }

        // Materyal katmanı: altındaki birleşimden üretilir, maskesi kadar karışır.
        if (layer.type == Kdata::LayerType::MATERIAL) {
            if (!layer.isVisible || materialSource == nullptr) continue;
            const unsigned char* material = materialSource->render(layer, compositeBuffer.data(), proxyWidth, proxyHeight,
                                                                   originalWidth, layerStack);
            if (material != nullptr) {
                OperationWrapper::compositeLayerRgba8(compositeBuffer.data(), material, proxyWidth, proxyHeight,
                                                      std::clamp(layer.opacity, 0.0f, 1.0f), static_cast<int>(layer.blendMode));
            }
            continue;
        }

        const bool hasPixels = layer.type == Kdata::LayerType::PIXEL || layer.type == Kdata::LayerType::TEXT;
        if (layer.isBackground || !layer.isVisible || !hasPixels) continue;

        const unsigned char* pixels = layerStack.getPixels(layer.id);
        if (pixels == nullptr) continue;

        const unsigned char* adjusted = processPixelLayer(layer, pixels, layerStack.getContentRevision());
        OperationWrapper::compositeLayerRgba8(compositeBuffer.data(), adjusted, proxyWidth, proxyHeight,
                                              std::clamp(layer.opacity, 0.0f, 1.0f),
                                              static_cast<int>(layer.blendMode));
    }
}

void AdjustmentPipeline::applyAdjustments(const std::vector<Kdata::LayerAdjustment>& adjustments) {
    for (const Kdata::LayerAdjustment& adjustment : adjustments) {
        if (!adjustment.isVisible) continue;

        const unsigned char* mask = adjustment.hasMask() ? adjustmentMask(adjustment) : nullptr;
        if (mask == nullptr) {
            applyAdjustment(adjustment);
            continue;
        }

        // Ayar öncesi görüntü saklanır; ayar uygulanır; maskenin dışı geri karıştırılır.
        const std::size_t count = static_cast<std::size_t>(proxyWidth) * proxyHeight * CHANNELS;
        if (maskScratch.size() < count) maskScratch.resizeDiscard(count);
        cudaMemcpy(maskScratch.data(), engine->getDeviceData(), count * sizeof(float), cudaMemcpyDeviceToDevice);

        applyAdjustment(adjustment);
        OperationWrapper::blendRgbByMask(engine->getDeviceData(), maskScratch.data(), mask,
                                         proxyWidth, proxyHeight, CHANNELS);
    }
}

const unsigned char* AdjustmentPipeline::adjustmentMask(const Kdata::LayerAdjustment& adjustment) {
    std::unique_ptr<Kutil::SelectionMask>& mask = adjustmentMasks[adjustment.id];
    if (!mask) mask = std::make_unique<Kutil::SelectionMask>();

    mask->resize(proxyWidth, proxyHeight);
    mask->update(adjustment.maskShapes,
                 SelectionPipeline::featherToProxy(adjustment.maskFeather, proxyWidth, originalWidth), true);
    return mask->data();
}

void AdjustmentPipeline::pruneAdjustmentMasks(const Kdata::LayerData& layers) {
    if (adjustmentMasks.empty()) return;

    for (auto it = adjustmentMasks.begin(); it != adjustmentMasks.end();) {
        bool alive = false;
        for (const Kdata::Layer& layer : layers.layers) {
            for (const Kdata::LayerAdjustment& adjustment : layer.adjustments) {
                if (adjustment.id == it->first && adjustment.hasMask()) alive = true;
            }
        }
        it = alive ? std::next(it) : adjustmentMasks.erase(it);
    }
}

void AdjustmentPipeline::applyAdjustment(const Kdata::LayerAdjustment& adjustment) {
    EngineFactory& vision = *engine;
    const Kdata::AdjustmentContext& a = adjustment.params;

    // Parlaklık, kontrast, gölge/ışık ve gama RGB'de yapılır: HSV'de yalnızca V
    // değişince siyaha yakın piksellerin kararsız S/H değerleri renkli lekeye
    // dönüşür (JPEG'in karanlık bloklarında gri yama + renkli benek).
    switch (adjustment.type) {
        case Kdata::AdjustmentTool::BRIGHTNESS_CONTRAST:
            if (isNot(a.brightness, 0.0f)) vision.applyBrightnessRgb(a.brightness);
            if (isNot(a.contrast, 1.0f))   vision.applyContrastRgb(a.contrast, 0.5f);
            break;

        case Kdata::AdjustmentTool::COLOR_BALANCE:
            if (isNot(a.temperature, 0.0f)) vision.applyTemperature(a.temperature * TEMPERATURE_SCALE);
            if (isNot(a.tint, 0.0f))        vision.applyTint(a.tint * TINT_SCALE);
            break;

        case Kdata::AdjustmentTool::EXPOSURE_GAMMA:
            if (isNot(a.exposure, 0.0f)) vision.applyExposure(a.exposure);
            // Kernel c^gamma uygular; kaydırıcı sağa gittikçe aydınlatsın diye tersi verilir.
            if (isNot(a.gamma, 1.0f))    vision.applyGammaRgb(1.0f / std::fmax(a.gamma, 0.01f));
            break;

        case Kdata::AdjustmentTool::SHADOWS_HIGHLIGHTS:
            if (isNot(a.shadows, 0.0f) || isNot(a.highlights, 0.0f)) {
                vision.applyShadowsHighlightsRgb(a.shadows, a.highlights);
            }
            break;

        case Kdata::AdjustmentTool::HUE_SATURATION:
            // HSV yalnızca renk işlemleri için
            if (isNot(a.hue, 0.0f) || isNot(a.saturation, 1.0f) || isNot(a.lightness, 1.0f)) {
                vision.rgbToHsv();
                if (isNot(a.hue, 0.0f))        vision.applyHueShift(a.hue);
                if (isNot(a.saturation, 1.0f)) vision.applySaturation(a.saturation);
                if (isNot(a.lightness, 1.0f))  vision.applyLightness(a.lightness);
                vision.hsvToRgb();
            }
            break;

        case Kdata::AdjustmentTool::BLUR_SHARPEN: {
            const int blurRadius = static_cast<int>(std::lround(a.blur));
            if (blurRadius > 0)         vision.applyBoxBlur(blurRadius);
            if (isNot(a.sharpen, 0.0f)) vision.applySharpen(a.sharpen);
            break;
        }

        default:
            break;
    }
}

} // namespace Kui
