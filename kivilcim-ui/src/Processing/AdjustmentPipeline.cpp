#include "Processing/AdjustmentPipeline.h"

#include <cuda_runtime.h>

#include "EngineFactory/EngineFactory.cuh"
#include "OperationWrapper.cuh"
#include "Data/LayerTree.h"
#include "Depth/DepthEffects.h"
#include "Depth/DepthLayerDocument.h"
#include "Kernels/BlendModes.cuh"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "Processing/LightingPipeline.h"
#include "Processing/MaterialPipeline.h"
#include "Processing/SelectionPipeline.h"
#include "Render/AdjustmentRegistry.h"
#include "Render/ColorProfile.h"
#include "Render/PrintProfile.h"
#include "TextureUtility/CudaDynamicTexture.cuh"
#include "TextureUtility/TextureUtility.h"
#include "stb_image_resize.h"
#include "Import/ImageReader.h"
#include "Shape/ShapeRasterizer.h"
#include "Text/TextDetail.h"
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

constexpr float MASK_TINT = 0.55f;   // düzenlenen maskenin gizlediği yerin kırmızı örtüsü

// Katmanın sıvılaştırmasının sürümü; 0: yok.
std::uint64_t liquifyKey(const Kdata::Layer& layer) {
    return layer.liquify != nullptr ? layer.liquify->getRevision() : 0;
}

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
    int maxSide = 0;
    std::filesystem::file_time_type time;
    std::uintmax_t size = 0;
    AdjustmentPipeline::DecodedImage decoded;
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

bool AdjustmentPipeline::decode(const std::string& imagePath, int maxProxySide, DecodedImage& decoded) {
    // Float okuma: 16 bit PNG / TIFF hassasiyet kaybı olmadan gelir (satır 0 alt kenar).
    std::string error;
    Kio::FloatImage& image = decoded.image;
    if (!Kio::ImageReader::readFitted(imagePath, maxProxySide, CHANNELS, true, image, decoded.sourceWidth, decoded.sourceHeight, error)) {
        std::cerr << "[AdjustmentPipeline] Gorsel okunamadi: " << imagePath << " (" << error << ")\n";
        return false;
    }
    // Renk yönetimi: gömülü profil varsa çalışma uzayına (sRGB) çevrilir.
    std::string colorNote;
    Krender::ColorManagement::toWorkingSpace(image.pixels.data(), static_cast<std::size_t>(image.width) * image.height,
                                             CHANNELS, image.iccProfile, colorNote);
    if (!colorNote.empty()) std::cout << "[AdjustmentPipeline] Renk: " << colorNote << "\n";
    decoded.path = imagePath;
    return true;
}

bool AdjustmentPipeline::loadDecoded(const DecodedImage& decoded) {
    release();
    const Kio::FloatImage& image = decoded.image;
    if (!uploadSource(image.pixels.data(), image.width, image.height, decoded.sourceWidth, decoded.sourceHeight)) return false;
    sourcePath = decoded.path;
    sourceBits = image.sourceBits;
    sourceIcc = image.iccProfile;
    return true;
}

bool AdjustmentPipeline::loadSource(const std::string& imagePath, int maxProxySide) {
    release();

    const bool cacheable = maxProxySide <= DEFAULT_PROXY_SIDE;   // büyük boyutlar yüzlerce MB tutardı
    std::filesystem::file_time_type time;
    std::uintmax_t size = 0;
    const bool stamped = cacheable && fileStamp(imagePath, time, size);
    const auto cached = std::find_if(decodedCache.begin(), decodedCache.end(), [&](const DecodedSource& entry) {
        return stamped && entry.decoded.path == imagePath && entry.maxSide == maxProxySide && entry.time == time && entry.size == size;
    });
    if (cached != decodedCache.end()) {
        std::rotate(cached, cached + 1, decodedCache.end());   // en yeni sona
        return loadDecoded(decodedCache.back().decoded);
    }

    DecodedImage decoded;
    if (!decode(imagePath, maxProxySide, decoded) || !loadDecoded(decoded)) return false;
    if (stamped) {
        decodedCache.erase(std::remove_if(decodedCache.begin(), decodedCache.end(),
                                          [&](const DecodedSource& entry) { return entry.decoded.path == imagePath && entry.maxSide == maxProxySide; }),
                           decodedCache.end());
        if (decodedCache.size() >= DECODED_CACHE_ENTRIES) decodedCache.erase(decodedCache.begin());
        decodedCache.push_back(DecodedSource{maxProxySide, time, size, std::move(decoded)});
    }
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
        if (!offscreen) displayTexture = std::make_unique<CudaDynamicTexture>(width, height, true);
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
    estimatedDepth.reset();
    depthDocument = nullptr;
    depthKey = 0;
    adjustmentMasks.clear();
    movedMasks.clear();
    detailedLayers.clear();
    resampler.release();
    maskScratch.reset();
    scaledMasks.clear();
    scratchImages.clear();
    coverageBytes.reset();
    attemptedCapture = 0;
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

bool AdjustmentPipeline::ensureDocumentPipeline(int width, int height) {
    if (documentBackground && documentBackground->proxyWidth == width && documentBackground->proxyHeight == height) return true;
    const int side = std::max(width, height);
    documentBackground = std::make_unique<AdjustmentPipeline>(true);
    const bool loaded = !sourcePath.empty()
        ? documentBackground->loadSource(sourcePath, side)
        : documentBackground->loadSolidColor(originalWidth, originalHeight, solidColor, side);
    if (loaded && documentBackground->proxyWidth == width && documentBackground->proxyHeight == height) return true;
    std::cerr << "[AdjustmentPipeline] Belge cozunurlugunde arka plan uretilemedi (" << width << "x" << height << ")\n";
    documentBackground.reset();
    return false;
}

bool AdjustmentPipeline::sampleAt(const Kdata::LayerData& layers, const LayerStack& layerStack, Kdata::SampleScope scope,
                                  Kivilcim::Core::Cuda::CudaBuffer<unsigned char>& rgba) {
    const int width = layerStack.getWidth(), height = layerStack.getHeight();
    if (width <= 0 || height <= 0 || engine == nullptr) return false;
    if (!layers.hasActiveLayer()) scope = Kdata::SampleScope::ALL;

    Kdata::LayerData visible = layers;
    visible.maskEditing = false;
    if (scope != Kdata::SampleScope::ALL) {
        const int active = layers.activeLayerIndex;
        const int begin = Kdata::LayerTree::subtreeBegin(layers, active);
        for (int i = 0; i < static_cast<int>(visible.layers.size()); ++i) {
            Kdata::Layer& layer = visible.layers[i];
            const bool ancestor = i > active && Kdata::LayerTree::isInside(layers, layers.layers[active].id, layer.id);
            if (ancestor || (i == active && layer.isRetouch)) {
                // Üst grupların etkisi sonradan yeniden uygulanacağı için örneğe girmez.
                layer.isVisible = true;
                layer.opacity = 1.0f;
                layer.adjustments.clear();
                layer.pixelMask = {};
                layer.blendMode = ancestor ? Kdata::BlendMode::PASS_THROUGH : Kdata::BlendMode::NORMAL;
            } else if (i > active || (scope == Kdata::SampleScope::LAYER && i < begin)) {
                layer.isVisible = false;
            }
            if (scope == Kdata::SampleScope::LAYER && i == active) {
                layer.isVisible = true;
                layer.isClipped = false;
            }
        }
    }

    try {
        const std::size_t count = static_cast<std::size_t>(width) * height * 4;
        const FloatBuffer* composite = nullptr;
        if (scope == Kdata::SampleScope::ALL && hasRendered && width == proxyWidth && height == proxyHeight) {
            composite = &compositeBuffer;
        } else {
            if (!ensureDocumentPipeline(width, height)) return false;
            documentBackground->setLightingSource(lightingSource);
            documentBackground->setMaterialSource(materialSource);
            documentBackground->render(visible, layerStack);
            composite = &documentBackground->compositeBuffer;
        }
        if (rgba.size() != count) rgba.resizeDiscard(count);
        OperationWrapper::packRgba8(composite->data(), rgba.data(), width, height);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[AdjustmentPipeline] Ornek goruntu: " << error.what() << "\n";
        documentBackground.reset();
        return false;
    }
}

const float* AdjustmentPipeline::adjustedBackgroundAt(const Kdata::LayerData& layers, int width, int height) {
    if (width == proxyWidth && height == proxyHeight) return getAdjustedRgb();
    if (width <= 0 || height <= 0 || engine == nullptr) return nullptr;

    try {
        if (!ensureDocumentPipeline(width, height)) return nullptr;
        const Kdata::Layer* background = nullptr;
        for (const Kdata::Layer& layer : layers.layers) {
            if (layer.isBackground) { background = &layer; break; }
        }
        documentBackground->maskSource = maskSource;
        documentBackground->depthDocument = depthDocument;
        documentBackground->depthKey = depthKey;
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

bool AdjustmentPipeline::readColor(float x, float y, int side, float rgb[3]) const {
    if (!hasRendered || compositeBuffer.empty() || x < 0.0f || y < 0.0f || x >= 1.0f || y >= 1.0f) return false;
    const int centerX = std::min(static_cast<int>(x * proxyWidth), proxyWidth - 1);
    const int centerY = std::min(static_cast<int>((1.0f - y) * proxyHeight), proxyHeight - 1);   // satır 0 alt kenar
    const int half = std::clamp(side, 1, 15) / 2;
    const int left = std::max(centerX - half, 0), right = std::min(centerX + half, proxyWidth - 1);
    const int low = std::max(centerY - half, 0), high = std::min(centerY + half, proxyHeight - 1);
    const int columns = right - left + 1, rows = high - low + 1;
    std::vector<float> pixels(static_cast<std::size_t>(columns) * rows * 4);
    const std::size_t rowBytes = static_cast<std::size_t>(columns) * 4 * sizeof(float);
    if (cudaMemcpy2D(pixels.data(), rowBytes, compositeBuffer.data() + (static_cast<std::size_t>(low) * proxyWidth + left) * 4,
                     static_cast<std::size_t>(proxyWidth) * 4 * sizeof(float), rowBytes, rows, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    for (int c = 0; c < 3; ++c) {
        float sum = 0.0f;
        for (std::size_t i = 0; i < pixels.size(); i += 4) sum += pixels[i + c];
        rgb[c] = std::clamp(sum / static_cast<float>(columns * rows), 0.0f, 1.0f);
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

    maskSource = &layerStack;
    selectDepth(layers, layerStack);
    const Kdata::PixelMask* editedMask = !offscreen && layers.maskEditing && layers.maskOverlay ? layers.activeMask() : nullptr;
    overlayMask = editedMask != nullptr ? editedMask->id : 0;
    if (overlayMask != 0) overlayChain = chainOf(layers, layers.activeLayerIndex);
    std::vector<LayerSignature> signature;
    signature.reserve(layers.layers.size());
    for (const Kdata::Layer& layer : layers.layers) {
        signature.push_back({layer.id, layer.isVisible, layer.opacity,
                             static_cast<int>(layer.blendMode), static_cast<int>(layer.type),
                             adjustmentsKey(layer.adjustments), layer.parentId, layer.isClipped, layer.pixelMask,
                             layerStack.maskRevision(layer.pixelMask.id), layer.transform, liquifyKey(layer), layer.styles.signature()});
    }

    // Özelliklerde başka ayar açıldıysa yalnızca onun girişi yakalanır (aşağıda).
    bool capture = false;
    if (watchedAdjustment >= 0) {
        for (int i = 0; i < static_cast<int>(layers.layers.size()); ++i) {
            const Kdata::Layer& layer = layers.layers[i];
            if (!layer.isBackground && !Kdata::LayerTree::isShown(layers, i)) continue;
            const std::uint64_t pending = pendingCapture(layer.adjustments, contentKeyOf(layers, i, layerStack));
            if (pending != 0 && pending != attemptedCapture) {
                attemptedCapture = pending;
                capture = true;
            }
        }
    }

    if (!capture && hasRendered && signature == lastLayers && layerStack.getContentRevision() == lastContentRevision) {
        if (overlayMask == shownOverlay || offscreen) return false;
        try {
            return presentDisplay(layerStack);   // yalnızca maske görünümü açıldı / kapandı
        } catch (const std::exception& error) {
            std::cerr << "[AdjustmentPipeline] Maske gorunumu: " << error.what() << "\n";
            shownOverlay = overlayMask;
            return false;
        }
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
        return presentDisplay(layerStack);
    } catch (const std::exception& error) {
        std::cerr << "[AdjustmentPipeline] Isleme basarisiz: " << error.what() << "\n";
        return false;
    }
}

bool AdjustmentPipeline::presentDisplay(const LayerStack& layerStack) {
    shownOverlay = overlayMask;
    const unsigned char* tint = overlayMask != 0 ? pixelMask({overlayMask, true}, layerStack, overlayChain) : nullptr;
    if (displayDecode.empty() && proofTable.empty() && tint == nullptr) return displayTexture->updateFromDeviceData(compositeBuffer.data(), 4, 1.0f);

    // Önizleme kopyası: maske örtüsü ve ekran profili birleştirilmiş görüntüyü değiştirmez.
    if (displayBuffer.size() != compositeBuffer.size()) displayBuffer.resizeDiscard(compositeBuffer.size());
    displayBuffer.copyFromDevice(compositeBuffer);
    if (tint != nullptr) OperationWrapper::tintByMask(displayBuffer.data(), tint, proxyWidth, proxyHeight, MASK_TINT);
    if (!proofTable.empty()) OperationWrapper::applyProofRgba(displayBuffer.data(), proxyWidth, proxyHeight, proofTable.data(), Krender::PrintProof::SIZE, proofWarn);
    if (!displayDecode.empty()) {
        OperationWrapper::applyColorTransformRgba(displayBuffer.data(), proxyWidth, proxyHeight, displayDecode.data(),
                                                  displayMatrix.data(), displayEncode.data(),
                                                  Krender::ColorTransform::LUT_SIZE);
    }
    return displayTexture->updateFromDeviceData(displayBuffer.data(), 4, 1.0f);
}

void AdjustmentPipeline::setPrintProof(const std::vector<float>& table, float warnAbove) {
    lastContentRevision = ~0ULL;
    proofWarn = warnAbove;
    if (table.empty()) {
        proofTable.reset();
        return;
    }
    proofTable.resizeDiscard(table.size());
    proofTable.copyFromHost(table.data(), table.size());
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

    const std::uint64_t liquify = background != nullptr ? liquifyKey(*background) : 0;
    const std::uint64_t signature = adjustmentsKey(adjustments) ^ (liquify * 0x9E3779B97F4A7C15ull);
    if (hasRendered && signature == backgroundSignature && pendingCapture(adjustments, liquify) == 0) return;

    // Her seferinde değişmeyen orijinalden başlanır (tahribatsız).
    if (liquify != 0) warper.rgbFloat(sourceFloat.data(), engine->getDeviceData(), proxyWidth, proxyHeight, *background->liquify);
    else engine->updateDeviceData(sourceFloat.data());
    applyAdjustments(adjustments, {}, nullptr, liquify);
    backgroundRgb.copyFromDevice(engine->getDeviceData(), backgroundRgb.size());
    backgroundSignature = signature;
}

const unsigned char* AdjustmentPipeline::processPixelLayer(const Kdata::Layer& layer, const unsigned char* pixels,
                                                           unsigned long long contentRevision,
                                                           const Kutil::TransformChain& chain) {
    const std::uint64_t contentKey = (static_cast<std::uint64_t>(contentRevision) + 1) ^ chain.signature() ^ (liquifyKey(layer) * 0x9E3779B97F4A7C15ull);
    const bool capture = pendingCapture(layer.adjustments, contentKey) != 0;
    if (!capture && !LayerAdjustments::hasVisible(layer.adjustments)) {
        adjustedLayers.erase(layer.id);
        return pixels;
    }

    // İçerik değişmeden yalnızca başka katman değiştiyse önbellek kullanılır.
    const std::uint64_t signature = adjustmentsKey(layer.adjustments) ^
                                    (contentKey * 0x9E3779B97F4A7C15ull);
    AdjustedLayer& cached = adjustedLayers[layer.id];
    if (!capture && !cached.pixels.empty() && cached.signature == signature) {
        return cached.pixels.data();
    }

    cached.pixels.resizeDiscard(static_cast<std::size_t>(proxyWidth) * proxyHeight * 4);
    OperationWrapper::convertRgba8ToRgb(pixels, engine->getDeviceData(), proxyWidth, proxyHeight, CHANNELS);
    applyAdjustments(layer.adjustments, chain, pixels, contentKey);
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
    for (const Kdata::Layer& layer : layers.layers) {
        if (!layer.isBackground) continue;
        if (const unsigned char* mask = pixelMask(layer.pixelMask, layerStack)) {
            OperationWrapper::scaleAlphaByMaskFloat(compositeBuffer.data(), mask, proxyWidth, proxyHeight);
        }
        break;
    }

    // Silinmiş katmanların ve maskelerin önbelleği bırakılır.
    const auto layerExists = [&](const auto& entry) { return Kdata::LayerTree::indexOf(layers, entry.first) >= 0; };
    std::erase_if(adjustedLayers, [&](const auto& entry) { return !layerExists(entry); });
    std::erase_if(detailedLayers, [&](const auto& entry) { return !layerExists(entry); });
    std::erase_if(scaledLayers, [&](const auto& entry) { return !layerExists(entry); });
    if (std::none_of(layers.layers.begin(), layers.layers.end(), [](const Kdata::Layer& layer) { return layer.styles.active(); })) styleRenderer.reset();
    std::erase_if(scaledMasks, [&](const auto& entry) { return layerStack.maskBuffer(entry.first) == nullptr; });

    compositeRange(layers, layerStack, -1, 0, static_cast<int>(layers.layers.size()), compositeBuffer.data());
}

AdjustmentPipeline::ScratchImage::ScratchImage(AdjustmentPipeline& pipeline) : owner(pipeline) {
    if (owner.scratchImages.empty()) {
        image = std::make_unique<FloatBuffer>();
    } else {
        image = std::move(owner.scratchImages.back());
        owner.scratchImages.pop_back();
    }
    const std::size_t count = static_cast<std::size_t>(owner.proxyWidth) * owner.proxyHeight * 4;
    if (image->size() != count) image->resizeDiscard(count);
}

AdjustmentPipeline::ScratchImage::~ScratchImage() {
    owner.scratchImages.push_back(std::move(image));
}

void AdjustmentPipeline::compositeRange(const Kdata::LayerData& layers, const LayerStack& layerStack, int parentId,
                                        int begin, int end, float* target) {
    using Kdata::LayerTree;
    using Kdata::LayerType;
    for (int cursor = begin; cursor < end;) {
        // Aralık ebeveynin doğrudan üyelerine bölünür; grubun üyeleri kendisinden önce gelir.
        const int index = LayerTree::ancestorUnder(layers, cursor, parentId);
        if (index < cursor || index >= end) {   // bozuk sıra (LayerTree::normalize düzeltir): katman atlanır
            ++cursor;
            continue;
        }
        cursor = index + 1;
        const Kdata::Layer& layer = layers.layers[index];
        if (LayerTree::clipBase(layers, index) >= 0) continue;   // tabanıyla birlikte çizilir

        // Bu katmana kırpılmış görünür katmanlar.
        std::vector<int> clipped;
        for (int above = cursor; above < end;) {
            const int sibling = LayerTree::ancestorUnder(layers, above, parentId);
            if (sibling < above || sibling >= end) break;
            if (!layers.layers[sibling].isClipped && layers.layers[sibling].type != LayerType::DEPTH) break;
            if (layers.layers[sibling].isVisible && LayerTree::clipBase(layers, sibling) == index) clipped.push_back(sibling);
            above = sibling + 1;
        }

        const auto styleOf = [&](const Kdata::Layer& source, bool keepAlpha) {
            return DrawStyle{std::clamp(source.opacity, 0.0f, 1.0f), static_cast<int>(source.blendMode), keepAlpha};
        };
        if (layer.isBackground) {   // tamponda zaten var
            for (const int i : clipped) drawStyled(layers, layerStack, i, target, target, styleOf(layers.layers[i], true));
            continue;
        }
        if (!layer.isVisible) continue;   // gizli tabanın kırpılmışları da görünmez
        if (clipped.empty()) {
            drawStyled(layers, layerStack, index, target, target, styleOf(layer, false));
            continue;
        }

        ScratchImage unit(*this);
        unit.buffer().zero();
        float* pixels = unit.buffer().data();
        drawLayer(layers, layerStack, index, pixels, target, {});
        for (const int i : clipped) drawStyled(layers, layerStack, i, pixels, pixels, styleOf(layers.layers[i], true));
        const DrawStyle style = styleOf(layer, false);
        if (Kdata::canStyle(layer) && layer.styles.active()) {
            compositeStyled(layer, pixels, target, style);
            continue;
        }
        OperationWrapper::compositeLayerRgbaFloat(target, pixels, proxyWidth, proxyHeight, style.opacity, style.blendMode);
    }
}

void AdjustmentPipeline::drawStyled(const Kdata::LayerData& layers, const LayerStack& layerStack, int index, float* target,
                                    float* backdrop, const DrawStyle& style) {
    const Kdata::Layer& layer = layers.layers[index];
    if (!Kdata::canStyle(layer) || !layer.styles.active()) {
        drawLayer(layers, layerStack, index, target, backdrop, style);
        return;
    }
    ScratchImage unit(*this);
    if (layer.type == Kdata::LayerType::ADJUSTMENT) {
        // Ayarlar alttakilere, stiller maskenin kenarına uygulanır; katmanın kendi görüntüsü yoktur.
        drawLayer(layers, layerStack, index, target, backdrop, style);
        Kutil::LayerStyleRenderer::areaFromMask(pixelMask(layer.pixelMask, layerStack), unit.buffer().data(), proxyWidth, proxyHeight);
        Kutil::LayerStyles styles = layer.styles;
        styles.fillOpacity = 0.0f;
        compositeStyled(layer, styles, unit.buffer().data(), target, style);
        return;
    }
    unit.buffer().zero();
    drawLayer(layers, layerStack, index, unit.buffer().data(), backdrop, {});
    compositeStyled(layer, unit.buffer().data(), target, style);
}

void AdjustmentPipeline::compositeStyled(const Kdata::Layer& layer, float* unit, float* target, const DrawStyle& style) {
    compositeStyled(layer, layer.styles, unit, target, style);
}

void AdjustmentPipeline::compositeStyled(const Kdata::Layer& layer, const Kutil::LayerStyles& styles, float* unit, float* target,
                                         const DrawStyle& style) {
    if (style.opacity <= 0.0f) return;
    if (styleRenderer == nullptr) styleRenderer = std::make_unique<Kutil::LayerStyleRenderer>();
    const float scale = originalWidth > 0 ? static_cast<float>(proxyWidth) / static_cast<float>(originalWidth) : 1.0f;
    // Çizgiyle çizilmiş şekilde neon borusu çizginin kendisidir.
    const bool line = layer.type == Kdata::LayerType::SHAPE && layer.shape.type != Kdata::ShapeType::GRADIENT &&
                      (layer.shape.type == Kdata::ShapeType::LINE || layer.shape.style.drawMode == Kdata::ShapeDrawMode::STROKE);
    styleRenderer->begin(unit, proxyWidth, proxyHeight, styles, scale, line ? layer.shape.style.thickness : 0.0f);
    const int blendMode = style.blendMode == LAYER_BLEND_PASS_THROUGH ? LAYER_BLEND_NORMAL : style.blendMode;
    if (styles.has(Kutil::StyleKind::SHADOW)) {
        ScratchImage shadow(*this);
        if (styleRenderer->shadow(shadow.buffer().data())) {
            OperationWrapper::compositeLayerRgbaFloat(target, shadow.buffer().data(), proxyWidth, proxyHeight, style.opacity, LAYER_BLEND_NORMAL,
                                                      nullptr, style.keepAlpha);
        }
    }
    styleRenderer->decorate(unit);
    OperationWrapper::compositeLayerRgbaFloat(target, unit, proxyWidth, proxyHeight, style.opacity, blendMode, nullptr, style.keepAlpha);
    styleRenderer->light(target, style.opacity, style.keepAlpha);
}

void AdjustmentPipeline::drawLayer(const Kdata::LayerData& layers, const LayerStack& layerStack, int index, float* target,
                                   float* backdrop, const DrawStyle& style) {
    const Kdata::Layer& layer = layers.layers[index];
    switch (layer.type) {
        case Kdata::LayerType::GROUP:
            drawGroup(layers, layerStack, index, target, style);
            return;

        case Kdata::LayerType::LIGHT: {
            // Işık katmanı: o ana kadarki birleşimi (altındaki her şeyi) aydınlatır.
            const Klight::LightingRenderer* light = lightingSource != nullptr ? lightingSource->find(layer.id) : nullptr;
            if (light == nullptr || !light->isReady()) return;
            const auto apply = [&](float opacity) {
                OperationWrapper::applyLightingRgba(target, proxyWidth, proxyHeight, light->shade(), light->specular(),
                                                    light->getWidth(), light->getHeight(), opacity);
            };
            const unsigned char* mask = pixelMask(layer.pixelMask, layerStack);
            if (mask == nullptr) {
                apply(layer.opacity);
                return;
            }
            ScratchImage before(*this);
            cudaMemcpy(before.buffer().data(), target, before.buffer().size() * sizeof(float), cudaMemcpyDeviceToDevice);
            apply(layer.opacity);
            OperationWrapper::mixRgbaByMask(target, before.buffer().data(), mask, proxyWidth, proxyHeight, 1.0f);
            return;
        }

        case Kdata::LayerType::ADJUSTMENT: {
            // Ayar katmanı: o ana kadarki birleşimi ayarlar; maskesi ve opaklığı kadar etkilidir.
            const std::uint64_t contentKey = contentKeyOf(layers, index, layerStack);
            if (pendingCapture(layer.adjustments, contentKey) == 0 && !LayerAdjustments::hasVisible(layer.adjustments)) return;
            ScratchImage before(*this);
            cudaMemcpy(before.buffer().data(), target, before.buffer().size() * sizeof(float), cudaMemcpyDeviceToDevice);
            OperationWrapper::copyRgbaToRgb(target, engine->getDeviceData(), proxyWidth, proxyHeight, CHANNELS);
            applyAdjustments(layer.adjustments, {}, nullptr, contentKey);
            OperationWrapper::copyRgbToRgbaKeepAlpha(engine->getDeviceData(), target, proxyWidth, proxyHeight, CHANNELS);
            const unsigned char* mask = pixelMask(layer.pixelMask, layerStack);
            if (style.blendMode == LAYER_BLEND_NORMAL) {
                if (mask != nullptr || layer.opacity < 1.0f) {
                    OperationWrapper::mixRgbaByMask(target, before.buffer().data(), mask, proxyWidth, proxyHeight, std::clamp(layer.opacity, 0.0f, 1.0f));
                }
                return;
            }
            OperationWrapper::compositeLayerRgbaFloat(before.buffer().data(), target, proxyWidth, proxyHeight, std::clamp(layer.opacity, 0.0f, 1.0f),
                                                      style.blendMode, mask, true);
            cudaMemcpy(target, before.buffer().data(), before.buffer().size() * sizeof(float), cudaMemcpyDeviceToDevice);
            return;
        }

        case Kdata::LayerType::MATERIAL: {
            // Materyal katmanı: altındaki birleşimden üretilir, maskesi kadar karışır.
            if (materialSource == nullptr) return;
            const unsigned char* material = materialSource->render(layer, backdrop, proxyWidth, proxyHeight, originalWidth, layerStack);
            if (material == nullptr) return;
            OperationWrapper::compositeLayerRgba8(target, material, proxyWidth, proxyHeight, style.opacity, style.blendMode,
                                                  pixelMask(layer.pixelMask, layerStack), style.keepAlpha);
            return;
        }

        case Kdata::LayerType::PIXEL:
        case Kdata::LayerType::SHAPE:    // şeklin pikselleri ShapePipeline'dan, metninki TextPipeline'dan
        case Kdata::LayerType::SMART:    // akıllı nesneninki SmartObjects'ten
        case Kdata::LayerType::TEXT: {
            const Kutil::TransformChain chain = chainOf(layers, index);
            const unsigned char* pixels = layerPixels(layer, layerStack, chain);
            if (pixels == nullptr) return;
            const unsigned char* adjusted = processPixelLayer(layer, pixels, layerStack.getContentRevision(), chain);
            OperationWrapper::compositeLayerRgba8(target, adjusted, proxyWidth, proxyHeight, style.opacity, style.blendMode,
                                                  pixelMask(layer.pixelMask, layerStack, chain), style.keepAlpha);
            return;
        }

        default:
            return;   // fiziksel katman çizilmez
    }
}

void AdjustmentPipeline::drawGroup(const Kdata::LayerData& layers, const LayerStack& layerStack, int index, float* target,
                                   const DrawStyle& style) {
    const Kdata::Layer& group = layers.layers[index];
    const int begin = Kdata::LayerTree::subtreeBegin(layers, index);
    if (begin == index) return;   // boş grup
    const Kutil::TransformChain chain = chainOf(layers, index);
    const unsigned char* mask = pixelMask(group.pixelMask, layerStack, chain);
    const std::uint64_t contentKey = contentKeyOf(layers, index, layerStack);
    const std::uint64_t capture = pendingCapture(group.adjustments, contentKey);
    const bool adjusted = capture != 0 || LayerAdjustments::hasVisible(group.adjustments);

    if (style.blendMode == LAYER_BLEND_PASS_THROUGH && !adjusted && !style.keepAlpha) {
        if (style.opacity <= 0.0f) return;
        if (style.opacity >= 1.0f && mask == nullptr) {
            compositeRange(layers, layerStack, group.id, begin, index, target);
            return;
        }
        ScratchImage before(*this);
        cudaMemcpy(before.buffer().data(), target, before.buffer().size() * sizeof(float), cudaMemcpyDeviceToDevice);
        compositeRange(layers, layerStack, group.id, begin, index, target);
        OperationWrapper::mixRgbaByMask(target, before.buffer().data(), mask, proxyWidth, proxyHeight, style.opacity);
        return;
    }

    // Yalıtılmış grup: üyeler saydam tamponda birleşir, sonuç tek katman gibi bindirilir.
    ScratchImage image(*this);
    image.buffer().zero();
    float* pixels = image.buffer().data();
    compositeRange(layers, layerStack, group.id, begin, index, pixels);
    if (adjusted) {
        const unsigned char* coverage = nullptr;
        if (capture != 0) {   // histogramda saydam pikseller sayılmaz
            const std::size_t count = static_cast<std::size_t>(proxyWidth) * proxyHeight * 4;
            if (coverageBytes.size() != count) coverageBytes.resizeDiscard(count);
            OperationWrapper::packRgba8(pixels, coverageBytes.data(), proxyWidth, proxyHeight);
            coverage = coverageBytes.data();
        }
        OperationWrapper::copyRgbaToRgb(pixels, engine->getDeviceData(), proxyWidth, proxyHeight, CHANNELS);
        applyAdjustments(group.adjustments, chain, coverage, contentKey);
        OperationWrapper::copyRgbToRgbaKeepAlpha(engine->getDeviceData(), pixels, proxyWidth, proxyHeight, CHANNELS);
    }
    const int blendMode = style.blendMode == LAYER_BLEND_PASS_THROUGH ? LAYER_BLEND_NORMAL : style.blendMode;
    OperationWrapper::compositeLayerRgbaFloat(target, pixels, proxyWidth, proxyHeight, style.opacity, blendMode, mask, style.keepAlpha);
}

Kutil::TransformChain AdjustmentPipeline::chainOf(const Kdata::LayerData& layers, int index) const {
    return Kdata::LayerTree::transformChain(layers, index, originalHeight > 0 ? static_cast<float>(originalWidth) / originalHeight : 1.0f);
}

const unsigned char* AdjustmentPipeline::pixelMask(const Kdata::PixelMask& mask, const LayerStack& layerStack,
                                                   const Kutil::TransformChain& chain) {
    if (!mask.exists() || !mask.enabled) return nullptr;
    const std::shared_ptr<const LayerStack::PixelBuffer> source = layerStack.maskBuffer(mask.id);
    if (!source) return nullptr;
    if (chain.isIdentity() && layerStack.getWidth() == proxyWidth && layerStack.getHeight() == proxyHeight) return source->data();

    ScaledMask& scaled = scaledMasks[mask.id];
    const unsigned long long revision = layerStack.maskRevision(mask.id);
    const std::uint64_t transform = chain.signature();
    if (scaled.pixels.empty() || scaled.revision != revision || scaled.transform != transform) {
        const std::size_t count = static_cast<std::size_t>(proxyWidth) * proxyHeight;
        if (scaled.pixels.size() != count) scaled.pixels.resizeDiscard(count);
        if (chain.isIdentity()) {
            OperationWrapper::resizeMask8(source->data(), layerStack.getWidth(), layerStack.getHeight(), scaled.pixels.data(),
                                          proxyWidth, proxyHeight);
        } else {
            resampler.mask8(source->data(), layerStack.getWidth(), layerStack.getHeight(), scaled.pixels.data(), proxyWidth, proxyHeight, chain);
        }
        scaled.revision = revision;
        scaled.transform = transform;
    }
    return scaled.pixels.data();
}

std::uint64_t AdjustmentPipeline::adjustmentsKey(const std::vector<Kdata::LayerAdjustment>& adjustments) const {
    std::uint64_t key = LayerAdjustments::signature(adjustments);
    for (const Kdata::LayerAdjustment& adjustment : adjustments) {
        if (!adjustment.isVisible) continue;
        const Krender::AdjustmentDefinition* definition = LayerAdjustments::definition(adjustment);
        if (definition != nullptr && definition->usesDepth()) key = (key ^ (depthKey + 0xD5)) * 1099511628211ull;
    }
    if (maskSource == nullptr) return key;
    for (const Kdata::LayerAdjustment& adjustment : adjustments) {
        if (!adjustment.isVisible || !adjustment.pixelMask.exists()) continue;
        key = (key ^ maskSource->maskRevision(adjustment.pixelMask.id)) * 1099511628211ull;
    }
    return key;
}

std::uint64_t AdjustmentPipeline::contentKeyOf(const Kdata::LayerData& layers, int index, const LayerStack& layerStack) const {
    const Kdata::Layer& layer = layers.layers[index];
    if (layer.isBackground) return liquifyKey(layer);
    std::uint64_t key = static_cast<std::uint64_t>(layerStack.getContentRevision()) + 1;
    // Ayar katmanı altındaki her şeyi, grup üyelerini görür.
    const bool below = layer.type == Kdata::LayerType::ADJUSTMENT;
    if (layer.type != Kdata::LayerType::GROUP && !below) return key ^ (liquifyKey(layer) * 0x9E3779B97F4A7C15ull);
    const auto mix = [&](std::uint64_t value) { key = (key ^ value) * 1099511628211ull; };
    for (int i = below ? 0 : Kdata::LayerTree::subtreeBegin(layers, index); i < index; ++i) {
        const Kdata::Layer& member = layers.layers[i];
        mix(static_cast<std::uint64_t>(member.id));
        mix((member.isVisible ? 1u : 0u) | (member.isClipped ? 2u : 0u) | (member.pixelMask.enabled ? 4u : 0u) |
            (static_cast<std::uint64_t>(member.blendMode) << 8));
        mix(static_cast<std::uint64_t>(std::lround(member.opacity * 1.0e6f)));
        mix(layerStack.maskRevision(member.pixelMask.id));
        mix(adjustmentsKey(member.adjustments));
        mix(chainOf(layers, i).signature());
        mix(liquifyKey(member));
        mix(member.styles.signature());
    }
    return key;
}

const unsigned char* AdjustmentPipeline::layerPixels(const Kdata::Layer& layer, const LayerStack& layerStack,
                                                     const Kutil::TransformChain& chain) {
    const int layerId = layer.id;
    const unsigned char* pixels = layerStack.getPixels(layerId);
    if (pixels == nullptr) return nullptr;
    const int stackWidth = layerStack.getWidth();
    const int stackHeight = layerStack.getHeight();
    const std::uint64_t transform = chain.signature();
    const std::uint64_t liquify = liquifyKey(layer);
    const bool isSmart = layer.type == Kdata::LayerType::SMART && layer.smart.source != nullptr;
    if (const auto it = detailedLayers.find(layerId); !isSmart && it != detailedLayers.end() && it->second.smart != 0) {
        detailedLayers.erase(it);      // pikselleştirildi: özgün görsel ekran kartında kalmasın
    }
    if (transform == 0 && liquify == 0 && stackWidth == proxyWidth && stackHeight == proxyHeight) return pixels;
    if (stackWidth <= 0 || stackHeight <= 0) return nullptr;

    // Katman belge çözünürlüğünde; bu hattın boyutu farklı (önizleme: küçük, dışa aktarma: büyük olabilir).
    ScaledLayer& scaled = scaledLayers[layerId];
    if (!scaled.pixels.empty() && scaled.revision == layerStack.getContentRevision() && scaled.source == pixels &&
        scaled.transform == transform && scaled.liquify == liquify) {
        return scaled.pixels.data();
    }
    scaled.liquify = liquify;
    const unsigned char* original = pixels;      // önbellek anahtarı: katmanın kendi tamponu
    if (liquify != 0) {
        warped.resizeDiscard(static_cast<std::size_t>(stackWidth) * stackHeight * 4);
        warper.rgba8(pixels, warped.data(), stackWidth, stackHeight, *layer.liquify);
        pixels = warped.data();
    }
    const std::size_t count = static_cast<std::size_t>(proxyWidth) * proxyHeight * 4;
    if (scaled.pixels.size() != count) scaled.pixels.resizeDiscard(count);

    scaled.transform = transform;
    if (isSmart && liquify == 0 && (transform != 0 || proxyWidth > stackWidth || proxyHeight > stackHeight)) {
        // Özgün görselden, tek adımda: büyütmede ayrıntı geri gelir, tuvalin dışında kalan kısım kaybolmaz.
        const Kdata::SmartSource& smart = *layer.smart.source;
        DetailedLayer& detailed = detailedLayers[layerId];
        if (detailed.smart != smart.serial || detailed.pixels.size() != smart.rgba.size()) {
            detailed.smart = 0;
            detailed.pixels.resizeDiscard(smart.rgba.size());
            detailed.pixels.copyFromHost(smart.rgba.data(), smart.rgba.size());
            detailed.smart = smart.serial;
        }
        Kutil::TransformChain sourceChain(chain.getAspect());
        sourceChain.add(layer.smart.placement);
        for (const Kutil::LayerTransform& step : chain.getSteps()) sourceChain.add(step);
        resampler.rgba8(detailed.pixels.data(), smart.width, smart.height, scaled.pixels.data(), proxyWidth, proxyHeight, sourceChain);
        scaled.revision = layerStack.getContentRevision();
        scaled.source = original;
        return scaled.pixels.data();
    }
    if (transform != 0) {
        const unsigned char* source = pixels;
        int sourceWidth = stackWidth, sourceHeight = stackHeight;
        const float enlarge = chain.magnification() * static_cast<float>(proxyWidth) / stackWidth;
        Kutil::TransformChain sourceChain = chain;
        const bool isText = layer.type == Kdata::LayerType::TEXT && liquify == 0;      // sıvılaştırılan, pikselinden büyütülür
        const bool isShape = layer.type == Kdata::LayerType::SHAPE && liquify == 0;
        const int factor = isText || isShape ? Kutil::LayerDetail::factorFor(enlarge) : 1;
        if (factor > 1) {
            // Büyütülen metin ve şekil yüksek çözünürlükte yeniden çizilir; ölçek sürüklenirken yalnızca kat değişince yenilenir.
            DetailedLayer& detailed = detailedLayers[layerId];
            if (detailed.factor != factor || detailed.source != pixels || detailed.revision != layerStack.getContentRevision()) {
                detailed.factor = factor;
                detailed.source = pixels;
                detailed.revision = layerStack.getContentRevision();
                detailed.width = 0;
                float left = 0.0f, top = 0.0f, right = 1.0f, bottom = 1.0f;
                const float projectToBuffer = originalWidth > 0 ? static_cast<float>(stackWidth) / originalWidth : 1.0f;
                const auto keep = [&](const Kutil::LayerDetail& detail) {
                    detailed.pixels.resizeDiscard(detail.rgba.size());
                    detailed.pixels.copyFromHost(detail.rgba.data(), detail.rgba.size());
                    detailed.width = detail.width;
                    detailed.height = detail.height;
                    detailed.placement = detail.placement;
                };
                if (!Kutil::LayerResampler::contentBounds(pixels, stackWidth, stackHeight, left, top, right, bottom)) {
                    // boş katman
                } else if (isShape) {
                    Kutil::ShapeDetail detail;
                    if (detail.render(layer.shape, stackWidth, stackHeight, projectToBuffer, factor, left, top, right, bottom)) keep(detail);
                } else {
                    if (!textRasterizer) textRasterizer = std::make_unique<Kutil::TextRasterizer>();
                    const Kdata::TextContent& content = layer.text;
                    Kutil::TextDetail detail;
                    if (detail.render(*textRasterizer, content.text, content.x, content.y, content.boxWidth, content.style, stackWidth,
                                      stackHeight, projectToBuffer, factor, left, top, right, bottom)) keep(detail);
                }
            }
            if (detailed.width > 0) {
                source = detailed.pixels.data();
                sourceWidth = detailed.width;
                sourceHeight = detailed.height;
                sourceChain = Kutil::TransformChain(chain.getAspect());
                sourceChain.add(detailed.placement);
                for (const Kutil::LayerTransform& step : chain.getSteps()) sourceChain.add(step);
            }
        } else {
            detailedLayers.erase(layerId);
        }
        resampler.rgba8(source, sourceWidth, sourceHeight, scaled.pixels.data(), proxyWidth, proxyHeight, sourceChain);
        scaled.revision = layerStack.getContentRevision();
        scaled.source = original;
        return scaled.pixels.data();
    }

    // Şekil ve metin büyütülecekse bu boyutta ayarlarından yeniden çizilir (keskin; TextPipeline ile aynı ölçek).
    const bool upscale = liquify == 0 && (proxyWidth > stackWidth || proxyHeight > stackHeight);
    if (upscale && layer.type == Kdata::LayerType::SHAPE) {
        std::vector<unsigned char> rgba;
        const float projectToBuffer = originalWidth > 0 ? static_cast<float>(proxyWidth) / originalWidth : 1.0f;
        Kutil::ShapeRasterizer::render(layer.shape, proxyWidth, proxyHeight, projectToBuffer, rgba);
        scaled.pixels.copyFromHost(rgba.data(), rgba.size());
        scaled.revision = layerStack.getContentRevision();
        scaled.source = pixels;
        return scaled.pixels.data();
    }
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
    scaled.source = original;
    return scaled.pixels.data();
}

std::uint64_t AdjustmentPipeline::pendingCapture(const std::vector<Kdata::LayerAdjustment>& adjustments,
                                                 std::uint64_t contentKey) const {
    if (watchedAdjustment < 0) return 0;
    const auto found = std::find_if(adjustments.begin(), adjustments.end(),
                                    [this](const Kdata::LayerAdjustment& adjustment) { return adjustment.id == watchedAdjustment; });
    if (found == adjustments.end()) return 0;
    std::uint64_t key = adjustmentsKey({adjustments.begin(), found});
    for (const std::uint64_t part : {contentKey, sourceKey, depthKey, static_cast<std::uint64_t>(watchedAdjustment)}) {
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

Krender::ImageAnalysis AdjustmentPipeline::analyzeActiveLayer(const Kdata::LayerData& layers, const LayerStack& layerStack,
                                                              const std::vector<Kutil::SelectionShape>& selection) {
    if (!hasRendered || backgroundRgb.empty() || !layers.hasActiveLayer()) return {};
    try {
        maskSource = &layerStack;
        ScratchImage image(*this);
        float* pixels = image.buffer().data();
        if (layers.layers[layers.activeLayerIndex].isBackground) {
            OperationWrapper::initializeCompositeFromRgb(backgroundRgb.data(), pixels, proxyWidth, proxyHeight, CHANNELS, 1.0f);
        } else if (layers.layers[layers.activeLayerIndex].type == Kdata::LayerType::ADJUSTMENT) {   // gördüğü görüntü: birleşim
            image.buffer().copyFromDevice(compositeBuffer);
        } else {
            image.buffer().zero();
            drawLayer(layers, layerStack, layers.activeLayerIndex, pixels, pixels, {});
        }
        if (!selection.empty()) {
            Kutil::SelectionMask mask;
            mask.resize(proxyWidth, proxyHeight);
            mask.update(selection, 0.0f, true);
            if (mask.data() != nullptr) OperationWrapper::scaleAlphaByMaskFloat(pixels, mask.data(), proxyWidth, proxyHeight);
        }
        return Krender::ImageAnalysis::compute(pixels, proxyWidth, proxyHeight, 4);
    } catch (const std::exception& error) {
        std::cerr << "[AdjustmentPipeline] Olcum: " << error.what() << "\n";
        return {};
    }
}

void AdjustmentPipeline::applyAdjustments(const std::vector<Kdata::LayerAdjustment>& adjustments, const Kutil::TransformChain& chain,
                                          const unsigned char* coverage, std::uint64_t contentKey) {
    const std::uint64_t captureKey = pendingCapture(adjustments, contentKey);
    for (const Kdata::LayerAdjustment& adjustment : adjustments) {
        if (captureKey != 0 && adjustment.id == watchedAdjustment) {
            inputKey = captureKey;
            input.histogram = Krender::ImageHistogram::compute(engine->getDeviceData(), proxyWidth, proxyHeight, CHANNELS, coverage);
            input.image = Krender::SmallCopy::make(engine->getDeviceData(), proxyWidth, proxyHeight, CHANNELS, INPUT_SIDE);
            input.adjustmentId = watchedAdjustment;
            input.depth.clear();
            const Krender::AdjustmentDefinition* watched = LayerAdjustments::definition(adjustment);
            if (const Kdepth::DepthMap* depth = watched != nullptr && watched->usesDepth() ? adjustmentDepth() : nullptr) {
                depth->download(input.depth);
                input.depthWidth = depth->getWidth();
                input.depthHeight = depth->getHeight();
            }
            ++input.revision;
        }
        if (!adjustment.isVisible) continue;

        const unsigned char* mask = adjustment.hasMask() ? adjustmentMask(adjustment, chain) : nullptr;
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

const unsigned char* AdjustmentPipeline::adjustmentMask(const Kdata::LayerAdjustment& adjustment, const Kutil::TransformChain& chain) {
    if (adjustment.pixelMask.exists()) {
        return maskSource != nullptr ? pixelMask(adjustment.pixelMask, *maskSource, chain) : nullptr;
    }
    std::unique_ptr<Kutil::SelectionMask>& mask = adjustmentMasks[adjustment.id];
    if (!mask) mask = std::make_unique<Kutil::SelectionMask>();

    mask->resize(proxyWidth, proxyHeight);
    mask->update(adjustment.maskShapes,
                 SelectionPipeline::featherToProxy(adjustment.maskFeather, proxyWidth, originalWidth), true);
    if (chain.isIdentity() || mask->data() == nullptr) return mask->data();
    auto& moved = movedMasks[adjustment.id];
    const std::size_t count = static_cast<std::size_t>(proxyWidth) * proxyHeight;
    if (moved.size() != count) moved.resizeDiscard(count);
    resampler.mask8(mask->data(), proxyWidth, proxyHeight, moved.data(), proxyWidth, proxyHeight, chain);
    return moved.data();
}

void AdjustmentPipeline::pruneAdjustmentMasks(const Kdata::LayerData& layers) {
    if (adjustmentMasks.empty()) return;

    for (auto it = adjustmentMasks.begin(); it != adjustmentMasks.end();) {
        bool alive = false;
        for (const Kdata::Layer& layer : layers.layers) {
            for (const Kdata::LayerAdjustment& adjustment : layer.adjustments) {
                if (adjustment.id == it->first && !adjustment.maskShapes.empty()) alive = true;
            }
        }
        if (!alive) movedMasks.erase(it->first);
        it = alive ? std::next(it) : adjustmentMasks.erase(it);
    }
}

void AdjustmentPipeline::applyAdjustment(const Kdata::LayerAdjustment& adjustment) {
    // Ayarın anlamı (parametre dönüşümleri, adım sırası, etkisiz değerler) kayıt defterinde tek yerde.
    const Krender::AdjustmentDefinition* definition = LayerAdjustments::definition(adjustment);
    if (definition == nullptr) return;
    const Krender::AdjustmentValues values = LayerAdjustments::registryValues(adjustment);
    const bool needsDepth = definition->usesDepth() && values[0] != 0.0f;
    Krender::AdjustmentRegistry::apply(*engine, adjustment.kind, values, needsDepth ? adjustmentDepth() : nullptr);
}

void AdjustmentPipeline::selectDepth(const Kdata::LayerData& layers, const LayerStack& layerStack) {
    depthDocument = nullptr;
    depthKey = 0;
    for (auto layer = layers.layers.rbegin(); layer != layers.layers.rend(); ++layer) {
        if (layer->type != Kdata::LayerType::DEPTH) continue;
        const Kdepth::DepthLayerDocument* document = layerStack.getDepthDocument(layer->id);
        if (document == nullptr || !document->isReady()) continue;
        depthDocument = document;
        depthKey = (document->getRevision() + 1) * 1000003ull + static_cast<std::uint64_t>(layer->id);
        return;
    }
}

const Kdepth::DepthMap* AdjustmentPipeline::adjustmentDepth() {
    if (depthDocument != nullptr && depthDocument->isReady()) return &depthDocument->getDepth();
    if (estimatedDepth == nullptr) {
        // Ayarlardan etkilenmesin diye değişmeyen kaynaktan.
        auto depth = std::make_unique<Kdepth::DepthMap>();
        if (!Kdepth::DepthEffects::estimate(sourceFloat.data(), proxyWidth, proxyHeight, CHANNELS, *depth)) return nullptr;
        estimatedDepth = std::move(depth);
    }
    return estimatedDepth.get();
}

} // namespace Kui
