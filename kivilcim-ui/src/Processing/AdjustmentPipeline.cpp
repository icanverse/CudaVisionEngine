#include "Processing/AdjustmentPipeline.h"

#include <cuda_runtime.h>

#include "EngineFactory/EngineFactory.cuh"
#include "OperationWrapper.cuh"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "Processing/LightingPipeline.h"
#include "Processing/MaterialPipeline.h"
#include "Processing/SelectionPipeline.h"
#include "Render/AdjustmentRegistry.h"
#include "Render/ColorProfile.h"
#include "TextureUtility/CudaDynamicTexture.cuh"
#include "TextureUtility/TextureUtility.h"
#include "stb_image_resize.h"
#include "Import/ImageReader.h"
#include "Text/TextRasterizer.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <iterator>

namespace Kui {

namespace {


} // namespace

AdjustmentPipeline::AdjustmentPipeline(bool offscreen) : offscreen(offscreen) {}

AdjustmentPipeline::~AdjustmentPipeline() {
    release();
}

namespace {

// Son açılan görsellerin çözülmüş önizlemesi (çalışma uzayında, float). Belge / sayfa değiştirirken aynı
// görsele dönmek diskten yeniden çözmeyi (büyük JPEG'de ~0,4 sn) gerektirmesin. Yalnızca önizleme boyutu
// tutulur (tam çözünürlük dışa aktarmada her seferinde okunur); dosya değişirse (zaman / boyut) geçersizdir.
struct DecodedSource {
    std::string path;
    int maxSide = 0;
    std::filesystem::file_time_type time;
    std::uintmax_t size = 0;
    Kio::FloatImage image;
    int sourceWidth = 0;
    int sourceHeight = 0;
};
constexpr std::size_t DECODED_CACHE_ENTRIES = 8;   // 2048 px önizlemede tanesi ~33 MB
std::vector<DecodedSource> decodedCache;   // en yeni sonda

bool fileStamp(const std::string& path, std::filesystem::file_time_type& time, std::uintmax_t& size) {
    std::error_code error;
    const std::filesystem::path file = std::filesystem::u8path(path);
    time = std::filesystem::last_write_time(file, error);
    if (error) return false;
    size = std::filesystem::file_size(file, error);
    return !error;
}

} // namespace

bool AdjustmentPipeline::loadSource(const std::string& imagePath, int maxProxySide) {
    release();

    // Float okuma: 16 bit PNG / TIFF hassasiyet kaybı olmadan gelir (satır 0 alt kenar).
    Kio::FloatImage image;
    int sourceWidth = 0;
    int sourceHeight = 0;
    const bool cacheable = maxProxySide < FULL_RESOLUTION;
    std::filesystem::file_time_type time;
    std::uintmax_t size = 0;
    const bool stamped = cacheable && fileStamp(imagePath, time, size);
    const auto cached = std::find_if(decodedCache.begin(), decodedCache.end(), [&](const DecodedSource& entry) {
        return stamped && entry.path == imagePath && entry.maxSide == maxProxySide && entry.time == time && entry.size == size;
    });
    if (cached != decodedCache.end()) {
        image = cached->image;
        sourceWidth = cached->sourceWidth;
        sourceHeight = cached->sourceHeight;
        std::rotate(cached, cached + 1, decodedCache.end());   // en yeni sona
    } else {
        std::string error;
        if (!Kio::ImageReader::readFitted(imagePath, maxProxySide, CHANNELS, true, image, sourceWidth, sourceHeight, error)) {
            std::cerr << "[AdjustmentPipeline] Gorsel okunamadi: " << imagePath << " (" << error << ")\n";
            return false;
        }
        // Renk yönetimi: gömülü profil varsa çalışma uzayına (sRGB) çevrilir.
        std::string colorNote;
        Krender::ColorManagement::toWorkingSpace(image.pixels.data(), static_cast<std::size_t>(image.width) * image.height,
                                                 CHANNELS, image.iccProfile, colorNote);
        if (!colorNote.empty()) std::cout << "[AdjustmentPipeline] Renk: " << colorNote << "\n";
        if (stamped) {
            decodedCache.erase(std::remove_if(decodedCache.begin(), decodedCache.end(),
                                              [&](const DecodedSource& entry) { return entry.path == imagePath && entry.maxSide == maxProxySide; }),
                               decodedCache.end());
            if (decodedCache.size() >= DECODED_CACHE_ENTRIES) decodedCache.erase(decodedCache.begin());
            decodedCache.push_back(DecodedSource{imagePath, maxProxySide, time, size, image, sourceWidth, sourceHeight});
        }
    }
    if (!uploadSource(image.pixels.data(), image.width, image.height, sourceWidth, sourceHeight)) return false;
    sourcePath = imagePath;
    sourceBits = image.sourceBits;
    sourceIcc = std::move(image.iccProfile);
    return true;
}

bool AdjustmentPipeline::loadSolidColor(int canvasWidth, int canvasHeight, const float rgb[3], int maxProxySide) {
    release();
    if (canvasWidth <= 0 || canvasHeight <= 0 || maxProxySide <= 0) return false;

    const int longSide = std::max(canvasWidth, canvasHeight);
    const double scale = longSide > maxProxySide ? static_cast<double>(maxProxySide) / longSide : 1.0;
    const int width = std::max(1, static_cast<int>(canvasWidth * scale + 0.5));
    const int height = std::max(1, static_cast<int>(canvasHeight * scale + 0.5));

    std::vector<float> pixels(static_cast<std::size_t>(width) * height * CHANNELS);
    for (std::size_t i = 0; i < pixels.size(); i += CHANNELS) {
        for (int c = 0; c < CHANNELS; ++c) pixels[i + c] = std::clamp(rgb[c], 0.0f, 1.0f);
    }

    if (!uploadSource(pixels.data(), width, height, canvasWidth, canvasHeight)) return false;
    sourcePath.clear();
    std::copy(rgb, rgb + 3, solidColor);
    return true;
}

bool AdjustmentPipeline::uploadSource(const float* pixels, int width, int height,
                                      int sourceWidth, int sourceHeight) {
    try {
        const std::size_t count =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * CHANNELS;

        sourceFloat.resizeDiscard(count);
        sourceFloat.copyFromHost(pixels, count);
        std::vector<unsigned char> bytes(count);
        for (std::size_t i = 0; i < count; ++i) {
            bytes[i] = static_cast<unsigned char>(std::clamp(pixels[i], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
        sourcePixels.resizeDiscard(count);
        sourcePixels.copyFromHost(bytes.data(), count);
        compositeBuffer.resizeDiscard(static_cast<std::size_t>(width) * height * 4);
        backgroundRgb.resizeDiscard(static_cast<std::size_t>(width) * height * CHANNELS);

        engine = std::make_unique<EngineFactory>(width, height, CHANNELS);
        if (!offscreen) displayTexture = std::make_unique<CudaDynamicTexture>(width, height);
    } catch (const std::exception& error) {
        std::cerr << "[AdjustmentPipeline] Kaynak yuklenemedi: " << error.what() << "\n";
        release();
        return false;
    }

    proxyWidth = width;
    proxyHeight = height;
    originalWidth = sourceWidth;
    originalHeight = sourceHeight;
    {
        const int longSide = std::max(sourceWidth, sourceHeight);
        const double scale = longSide > MAX_DOCUMENT_SIDE ? static_cast<double>(MAX_DOCUMENT_SIDE) / longSide : 1.0;
        documentWidth = std::max(1, static_cast<int>(sourceWidth * scale + 0.5));
        documentHeight = std::max(1, static_cast<int>(sourceHeight * scale + 0.5));
    }
    hasRendered = false;
    ++sourceKey;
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
    sourceFloat.reset();
    sourceBits = 8;
    sourceIcc.clear();
    compositeBuffer.reset();
    backgroundRgb.reset();
    adjustedLayers.clear();
    scaledLayers.clear();
    adjustmentMasks.clear();
    maskScratch.reset();
    backgroundSignature = 0;
    lastLayers.clear();
    lastContentRevision = ~0ULL;

    proxyWidth = 0;
    proxyHeight = 0;
    originalWidth = 0;
    originalHeight = 0;
    documentWidth = 0;
    documentHeight = 0;
    documentBackground.reset();
    sourcePath.clear();
    hasRendered = false;
}

const float* AdjustmentPipeline::adjustedBackgroundAt(const Kdata::LayerData& layers, int width, int height) {
    if (width == proxyWidth && height == proxyHeight) return getAdjustedRgb();
    if (width <= 0 || height <= 0 || engine == nullptr) return nullptr;

    try {
        const int side = std::max(width, height);
        if (!documentBackground || documentBackground->proxyWidth != width || documentBackground->proxyHeight != height) {
            documentBackground = std::make_unique<AdjustmentPipeline>(true);
            const bool loaded = !sourcePath.empty()
                ? documentBackground->loadSource(sourcePath, side)
                : documentBackground->loadSolidColor(originalWidth, originalHeight, solidColor, side);
            if (!loaded || documentBackground->proxyWidth != width || documentBackground->proxyHeight != height) {
                std::cerr << "[AdjustmentPipeline] Belge cozunurlugunde arka plan uretilemedi (" << width << "x" << height << ")\n";
                documentBackground.reset();
                return nullptr;
            }
        }
        const Kdata::Layer* background = nullptr;
        for (const Kdata::Layer& layer : layers.layers) {
            if (layer.isBackground) { background = &layer; break; }
        }
        documentBackground->processBackground(background);
        documentBackground->hasRendered = true;   // aynı ayarlarla tekrar istenirse yeniden işlenmez
        return documentBackground->backgroundRgb.data();
    } catch (const std::exception& error) {
        std::cerr << "[AdjustmentPipeline] Belge arka plani: " << error.what() << "\n";
        documentBackground.reset();
        return nullptr;
    }
}

bool AdjustmentPipeline::isReady() const {
    return engine != nullptr && (offscreen || displayTexture != nullptr) && !sourcePixels.empty();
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

    // Özelliklerde başka ayar açıldıysa yalnızca onun girişi yakalanır (aşağıda).
    bool capture = false;
    if (watchedAdjustment >= 0) {
        for (const Kdata::Layer& layer : layers.layers) {
            if (!layer.isBackground && !layer.isVisible) continue;
            const std::uint64_t key = layer.isBackground ? 0 : static_cast<std::uint64_t>(layerStack.getContentRevision()) + 1;
            if (pendingCapture(layer.adjustments, key) != 0) capture = true;
        }
    }

    if (!capture && hasRendered && signature == lastLayers && layerStack.getContentRevision() == lastContentRevision) {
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
        histogramValid = false;

        composite(layers, layerStack);
        if (offscreen) return true;
        if (displayDecode.empty()) return displayTexture->updateFromDeviceData(compositeBuffer.data(), 4, 1.0f);
        // Ekran profili: birleştirilmiş görüntünün kopyası monitör uzayına çevrilir.
        if (displayBuffer.size() != compositeBuffer.size()) displayBuffer.resizeDiscard(compositeBuffer.size());
        displayBuffer.copyFromDevice(compositeBuffer);
        OperationWrapper::applyColorTransformRgba(displayBuffer.data(), proxyWidth, proxyHeight, displayDecode.data(),
                                                  displayMatrix.data(), displayEncode.data(),
                                                  Krender::ColorTransform::LUT_SIZE);
        return displayTexture->updateFromDeviceData(displayBuffer.data(), 4, 1.0f);
    } catch (const std::exception& error) {
        std::cerr << "[AdjustmentPipeline] Isleme basarisiz: " << error.what() << "\n";
        return false;
    }
}

void AdjustmentPipeline::setDisplayProfile(const Krender::ColorProfile* profile) {
    lastContentRevision = ~0ULL;   // doku yeni profille yeniden yazılır
    if (profile == nullptr || profile->isSrgbEquivalent()) {
        displayDecode.reset();
        displayMatrix.reset();
        displayEncode.reset();
        displayBuffer.reset();
        return;
    }
    const Krender::ColorTransform transform(Krender::ColorProfile::srgb(), *profile);
    displayDecode.resizeDiscard(transform.decodeTable().size());
    displayDecode.copyFromHost(transform.decodeTable().data(), transform.decodeTable().size());
    displayMatrix.resizeDiscard(9);
    displayMatrix.copyFromHost(transform.matrix().data(), 9);
    displayEncode.resizeDiscard(transform.encodeTable().size());
    displayEncode.copyFromHost(transform.encodeTable().data(), transform.encodeTable().size());
}

void AdjustmentPipeline::processBackground(const Kdata::Layer* background) {
    static const std::vector<Kdata::LayerAdjustment> noAdjustments;
    const std::vector<Kdata::LayerAdjustment>& adjustments = background ? background->adjustments : noAdjustments;

    const std::uint64_t signature = LayerAdjustments::signature(adjustments);
    if (hasRendered && signature == backgroundSignature && pendingCapture(adjustments, 0) == 0) return;

    // Her seferinde değişmeyen orijinalden başlanır (tahribatsız).
    engine->updateDeviceData(sourceFloat.data());
    applyAdjustments(adjustments);
    backgroundRgb.copyFromDevice(engine->getDeviceData(), backgroundRgb.size());
    backgroundSignature = signature;
}

const unsigned char* AdjustmentPipeline::processPixelLayer(const Kdata::Layer& layer, const unsigned char* pixels,
                                                           unsigned long long contentRevision) {
    const std::uint64_t contentKey = static_cast<std::uint64_t>(contentRevision) + 1;
    const bool capture = pendingCapture(layer.adjustments, contentKey) != 0;
    if (!capture && !LayerAdjustments::hasVisible(layer.adjustments)) {
        adjustedLayers.erase(layer.id);
        return pixels;
    }

    // İçerik değişmeden yalnızca başka katman değiştiyse önbellek kullanılır.
    const std::uint64_t signature = LayerAdjustments::signature(layer.adjustments) ^
                                    (static_cast<std::uint64_t>(contentRevision) * 0x9E3779B97F4A7C15ull);
    AdjustedLayer& cached = adjustedLayers[layer.id];
    if (!capture && !cached.pixels.empty() && cached.signature == signature) {
        return cached.pixels.data();
    }

    cached.pixels.resizeDiscard(static_cast<std::size_t>(proxyWidth) * proxyHeight * 4);
    OperationWrapper::convertRgba8ToRgb(pixels, engine->getDeviceData(), proxyWidth, proxyHeight, CHANNELS);
    applyAdjustments(layer.adjustments, pixels, contentKey);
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
    for (auto it = scaledLayers.begin(); it != scaledLayers.end();) {
        const bool exists = std::any_of(layers.layers.begin(), layers.layers.end(),
                                        [&](const Kdata::Layer& layer) { return layer.id == it->first; });
        it = exists ? std::next(it) : scaledLayers.erase(it);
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

        const unsigned char* pixels = layerPixels(layer, layerStack);
        if (pixels == nullptr) continue;

        const unsigned char* adjusted = processPixelLayer(layer, pixels, layerStack.getContentRevision());
        OperationWrapper::compositeLayerRgba8(compositeBuffer.data(), adjusted, proxyWidth, proxyHeight,
                                              std::clamp(layer.opacity, 0.0f, 1.0f),
                                              static_cast<int>(layer.blendMode));
    }
}

const unsigned char* AdjustmentPipeline::layerPixels(const Kdata::Layer& layer, const LayerStack& layerStack) {
    const int layerId = layer.id;
    const unsigned char* pixels = layerStack.getPixels(layerId);
    if (pixels == nullptr) return nullptr;
    const int stackWidth = layerStack.getWidth();
    const int stackHeight = layerStack.getHeight();
    if (stackWidth == proxyWidth && stackHeight == proxyHeight) return pixels;
    if (stackWidth <= 0 || stackHeight <= 0) return nullptr;

    // Katman belge çözünürlüğünde; bu hattın boyutu farklı (önizleme: küçük, dışa aktarma: büyük olabilir).
    ScaledLayer& scaled = scaledLayers[layerId];
    if (!scaled.pixels.empty() && scaled.revision == layerStack.getContentRevision() && scaled.source == pixels) {
        return scaled.pixels.data();
    }
    const std::size_t count = static_cast<std::size_t>(proxyWidth) * proxyHeight * 4;
    if (scaled.pixels.size() != count) scaled.pixels.resizeDiscard(count);

    // Metin büyütülecekse bu boyutta ayarlarından yeniden çizilir (keskin; TextPipeline ile aynı ölçek).
    const bool upscale = proxyWidth > stackWidth || proxyHeight > stackHeight;
    if (upscale && layer.type == Kdata::LayerType::TEXT) {
        if (!textRasterizer) textRasterizer = std::make_unique<Kutil::TextRasterizer>();
        const Kdata::TextContent& content = layer.text;
        const float projectToBuffer = originalWidth > 0 ? static_cast<float>(proxyWidth) / originalWidth : 1.0f;
        std::vector<unsigned char> rgba;
        Kutil::TextLayout layout;
        if (textRasterizer->render(content.text, content.x, content.y, content.boxWidth, content.style, proxyWidth,
                                   proxyHeight, projectToBuffer, rgba, layout) && rgba.size() == count) {
            scaled.pixels.copyFromHost(rgba.data(), rgba.size());
            scaled.revision = layerStack.getContentRevision();
            scaled.source = pixels;
            return scaled.pixels.data();
        }
        // Font yüklenemezse katman büyütülür.
    }

    OperationWrapper::resizeRgba8(pixels, stackWidth, stackHeight, scaled.pixels.data(), proxyWidth, proxyHeight);
    scaled.revision = layerStack.getContentRevision();
    scaled.source = pixels;
    return scaled.pixels.data();
}

std::uint64_t AdjustmentPipeline::pendingCapture(const std::vector<Kdata::LayerAdjustment>& adjustments,
                                                 std::uint64_t contentKey) const {
    if (watchedAdjustment < 0) return 0;
    const auto found = std::find_if(adjustments.begin(), adjustments.end(),
                                    [this](const Kdata::LayerAdjustment& adjustment) { return adjustment.id == watchedAdjustment; });
    if (found == adjustments.end()) return 0;
    std::uint64_t key = LayerAdjustments::signature({adjustments.begin(), found});
    for (const std::uint64_t part : {contentKey, sourceKey, static_cast<std::uint64_t>(watchedAdjustment)}) {
        key = (key ^ part) * 1099511628211ull;
    }
    key |= 1;   // 0 "gerek yok" demektir
    return key == inputKey ? 0 : key;
}

const Krender::ImageHistogram* AdjustmentPipeline::compositeHistogram() {
    if (!hasRendered || compositeBuffer.empty()) return nullptr;
    if (!histogramValid) {
        histogramValid = true;   // hatada her karede yeniden denenmez
        try {
            histogram = Krender::ImageHistogram::compute(compositeBuffer.data(), proxyWidth, proxyHeight, 4);
        } catch (const std::exception& error) {
            histogram = {};
            std::cerr << "[AdjustmentPipeline] Histogram: " << error.what() << "\n";
        }
    }
    return &histogram;
}

void AdjustmentPipeline::applyAdjustments(const std::vector<Kdata::LayerAdjustment>& adjustments,
                                          const unsigned char* coverage, std::uint64_t contentKey) {
    const std::uint64_t captureKey = pendingCapture(adjustments, contentKey);
    for (const Kdata::LayerAdjustment& adjustment : adjustments) {
        if (captureKey != 0 && adjustment.id == watchedAdjustment) {
            inputKey = captureKey;
            input.histogram = Krender::ImageHistogram::compute(engine->getDeviceData(), proxyWidth, proxyHeight, CHANNELS, coverage);
            input.image = Krender::SmallCopy::make(engine->getDeviceData(), proxyWidth, proxyHeight, CHANNELS, INPUT_SIDE);
            input.adjustmentId = watchedAdjustment;
            ++input.revision;
        }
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
    // Ayarın anlamı (parametre dönüşümleri, adım sırası, etkisiz değerler) kayıt defterinde tek yerde.
    Krender::AdjustmentRegistry::apply(*engine, adjustment.kind,
                                       LayerAdjustments::registryValues(adjustment));
}

} // namespace Kui
