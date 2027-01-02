#include "Depth/DepthLayerDocument.h"
#include "Depth/ContourTopology.h"
#include "Depth/HeuristicDepthEstimator.h"
#include "OperationWrapper.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <istream>
#include <limits>
#include <ostream>

namespace Kdepth {

namespace {

constexpr int CHANNELS = 3;
constexpr std::uint32_t FILE_MAGIC = 0x5450444B;   // "KDPT"
constexpr std::uint32_t FILE_VERSION = 1;
constexpr std::uint32_t FILE_VERSION_PAINT = 2;    // sonuna fırça düzeltmesi eklenir; boya yoksa 1 yazılır

// Tüm belgelerde benzersiz revizyon: geri alınan bir durumun numarası
// sonradan başka bir duruma verilmez.
std::uint64_t nextRevision() {
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1);
}

// Kaynak RGB8'i kutu ortalamasıyla hedef boyuta indirip 0..1 float'a çevirir.
__global__ void downsampleRgb8ToFloat(const unsigned char* source, int sourceWidth, int sourceHeight,
                                      float* target, int targetWidth, int targetHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= targetWidth || y >= targetHeight) return;

    const int x0 = x * sourceWidth / targetWidth;
    const int x1 = max(x0 + 1, (x + 1) * sourceWidth / targetWidth);
    const int y0 = y * sourceHeight / targetHeight;
    const int y1 = max(y0 + 1, (y + 1) * sourceHeight / targetHeight);

    float sum[3] = {0.0f, 0.0f, 0.0f};
    int count = 0;
    for (int sy = y0; sy < min(y1, sourceHeight); ++sy) {
        for (int sx = x0; sx < min(x1, sourceWidth); ++sx) {
            const int index = (sx + sy * sourceWidth) * 3;
            sum[0] += source[index];
            sum[1] += source[index + 1];
            sum[2] += source[index + 2];
            ++count;
        }
    }

    const float scale = count > 0 ? 1.0f / (255.0f * count) : 0.0f;
    const int out = (x + y * targetWidth) * 3;
    target[out] = sum[0] * scale;
    target[out + 1] = sum[1] * scale;
    target[out + 2] = sum[2] * scale;
}

// ------------------------------------------------------------- ikili yardımcılar

template <typename T>
void writeValue(std::ostream& stream, const T& value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
bool readValue(std::istream& stream, T& value) {
    stream.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(stream);
}

void writePoints(std::ostream& stream, const std::vector<Kutil::RoiPoint>& points) {
    writeValue(stream, static_cast<std::uint32_t>(points.size()));
    for (const Kutil::RoiPoint& point : points) {
        writeValue(stream, point.x);
        writeValue(stream, point.y);
    }
}

bool readPoints(std::istream& stream, std::vector<Kutil::RoiPoint>& points) {
    std::uint32_t count = 0;
    if (!readValue(stream, count) || count > 1000000u) return false;
    points.resize(count);
    for (Kutil::RoiPoint& point : points) {
        if (!readValue(stream, point.x) || !readValue(stream, point.y)) return false;
    }
    return true;
}

} // namespace

DepthLayerDocument::DepthLayerDocument()
    : estimator(std::make_unique<HeuristicDepthEstimator>()),
      revision(nextRevision()) {
}

DepthLayerDocument::~DepthLayerDocument() = default;

bool DepthLayerDocument::initialize(const unsigned char* d_sourceRgb8, int sourceWidth, int sourceHeight) {
    if (d_sourceRgb8 == nullptr || sourceWidth <= 0 || sourceHeight <= 0) return false;

    try {
        const int longSide = std::max(sourceWidth, sourceHeight);
        const float scale = longSide > WORKING_SIDE ? static_cast<float>(WORKING_SIDE) / longSide : 1.0f;
        workingWidth = std::max(2, static_cast<int>(std::lround(sourceWidth * scale)));
        workingHeight = std::max(2, static_cast<int>(std::lround(sourceHeight * scale)));

        workingRgb.resizeDiscard(static_cast<std::size_t>(workingWidth) * workingHeight * CHANNELS);

        const dim3 block(16, 16);
        const dim3 grid((workingWidth + block.x - 1) / block.x, (workingHeight + block.y - 1) / block.y);
        downsampleRgb8ToFloat<<<grid, block>>>(d_sourceRgb8, sourceWidth, sourceHeight,
                                               workingRgb.data(), workingWidth, workingHeight);
        cudaDeviceSynchronize();

        // Başlangıçta düz (uzak) taban; analyze() veya load() değiştirir.
        auto flatBase = std::make_shared<DepthBase>();
        flatBase->map.resize(workingWidth, workingHeight);
        flatBase->host.assign(flatBase->map.pixelCount(), 0.0f);
        flatBase->map.upload(flatBase->host);
        replaceBase(flatBase);
        painter.resize(workingWidth, workingHeight);
        paint = nullptr;
        unpainted.copyFrom(base->map);
        result.copyFrom(base->map);
        return cudaGetLastError() == cudaSuccess;
    } catch (const std::exception& error) {
        std::cerr << "[Kdepth] Fiziksel katman hazirlanamadi: " << error.what() << "\n";
        return false;
    }
}

void DepthLayerDocument::replaceBase(std::shared_ptr<DepthBase> newBase) {
    base = std::move(newBase);
}

void DepthLayerDocument::setEstimator(std::unique_ptr<DepthEstimator> newEstimator) {
    if (newEstimator) estimator = std::move(newEstimator);
}

const char* DepthLayerDocument::getEstimatorName() const {
    return estimator ? estimator->getName() : "";
}

bool DepthLayerDocument::analyze() {
    if (workingRgb.empty() || !estimator) return false;

    const auto started = std::chrono::steady_clock::now();
    try {
        auto estimated = std::make_shared<DepthBase>();
        if (!estimator->estimate(workingRgb.data(), workingWidth, workingHeight, CHANNELS, true, estimated->map)) {
            return false;
        }
        estimated->map.download(estimated->host);
        useAutomaticBase(estimated);
    } catch (const std::exception& error) {
        std::cerr << "[Kdepth] Analiz basarisiz: " << error.what() << "\n";
        return false;
    }
    lastAnalysisMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - started).count();
    return true;
}

bool DepthLayerDocument::analyzeWith(std::vector<float> depth) {
    if (workingRgb.empty() || depth.size() != static_cast<std::size_t>(workingWidth) * workingHeight) return false;
    try {
        auto given = std::make_shared<DepthBase>();
        given->map.resize(workingWidth, workingHeight);
        given->map.upload(depth);
        given->host = std::move(depth);
        useAutomaticBase(given);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[Kdepth] Derinlik yerlestirilemedi: " << error.what() << "\n";
        return false;
    }
}

bool DepthLayerDocument::readWorkingRgb(std::vector<float>& outRgb) const {
    if (workingRgb.empty()) return false;
    outRgb.resize(static_cast<std::size_t>(workingWidth) * workingHeight * CHANNELS);
    workingRgb.copyToHost(outRgb.data(), outRgb.size());
    return true;
}

void DepthLayerDocument::useAutomaticBase(std::shared_ptr<DepthBase> newBase) {
    replaceBase(std::move(newBase));
    mode = DepthMode::AUTOMATIC;
    synthesisSettings.anchorBorders = false;   // otomatik tabanda kenarlar zaten tahminden gelir
    regions.clear();
    setPaint(nullptr);
    unpainted.copyFrom(base->map);
    result.copyFrom(base->map);
    // Hatlar tabanın kendi seviye eğrileridir: onlardan sentez tabanı yeniden üretir.
    // Sonuç zaten taban olduğu için ayrıca sentez yapılmaz (açılışta tam bir çözüm kazanılır).
    extractContours();
}

void DepthLayerDocument::startManual(float baseDepth) {
    if (!base) return;

    auto flatBase = std::make_shared<DepthBase>();
    flatBase->map.resize(workingWidth, workingHeight);
    flatBase->host.assign(flatBase->map.pixelCount(), std::clamp(baseDepth, 0.0f, 1.0f));
    flatBase->map.upload(flatBase->host);
    replaceBase(flatBase);

    mode = DepthMode::MANUAL;
    contours.clear();
    regions.clear();
    setPaint(nullptr);
    unpainted.copyFrom(base->map);
    result.copyFrom(base->map);
    touch();
}

void DepthLayerDocument::invert() {
    if (!base) return;

    auto inverted = std::make_shared<DepthBase>();
    inverted->host = base->host;
    for (float& value : inverted->host) value = 1.0f - value;
    inverted->map.resize(workingWidth, workingHeight);
    inverted->map.upload(inverted->host);
    replaceBase(inverted);

    for (IsoContour& contour : contours) contour.level = 1.0f - contour.level;
    for (DepthRegion& region : regions) {
        region.depthA = 1.0f - region.depthA;
        region.depthB = 1.0f - region.depthB;
    }
    if (paint) {
        // 1 − ((1 − w)·d + p) = (1 − w)·(1 − d) + (w − p)
        std::vector<float> weight, offset;
        paint->unpack(weight, offset);
        for (std::size_t i = 0; i < offset.size(); ++i) offset[i] = weight[i] - offset[i];
        setPaint(DepthPaint::pack(weight, offset, workingWidth, workingHeight, nullptr));
    }
    rebuild();
}

void DepthLayerDocument::extractContours() {
    if (result.empty()) return;
    std::vector<float> current;
    unpainted.download(current);   // fırça ayrı durur: hatlara iki kez girmesin
    contours = ContourExtractor::extract(current, result.getWidth(), result.getHeight(), contourSettings);
    touch();
}

void DepthLayerDocument::synthesizeTimed(const std::vector<IsoContour>& constraints) {
    const auto started = std::chrono::steady_clock::now();
    synthesizer.synthesize(base->map, base->host, constraints, regions, synthesisSettings, unpainted);
    painter.compose(unpainted, result);
    lastSynthesisMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - started).count();
}

void DepthLayerDocument::rebuild() {
    if (!base) return;

    try {
        synthesizeTimed(contours);
    } catch (const std::exception& error) {
        std::cerr << "[Kdepth] Derinlik uretilemedi: " << error.what() << "\n";
    }
    touch();
}

int DepthLayerDocument::applyContourEdit(int index, float margin) {
    if (!base || index < 0 || index >= static_cast<int>(contours.size())) {
        rebuild();
        return index;
    }

    const std::vector<int> conflicts = ContourTopology::findConflicts(contours, index, margin);
    if (conflicts.empty()) {
        rebuild();
        return index;
    }

    try {
        // 1. Çakışan hatlar olmadan derinliği üret.
        std::vector<char> isConflict(contours.size(), 0);
        for (int k : conflicts) isConflict[k] = 1;

        std::vector<IsoContour> constraints;
        for (int k = 0; k < static_cast<int>(contours.size()); ++k) {
            if (!isConflict[k]) constraints.push_back(contours[k]);
        }
        // Bu ara çözüm yalnızca çakışan hatları yeniden çıkarmak içindir: hızlı mod yeterli.
        const bool wasInteractive = synthesisSettings.interactive;
        synthesisSettings.interactive = true;
        synthesizer.synthesize(base->map, base->host, constraints, regions, synthesisSettings, unpainted);
        synthesisSettings.interactive = wasInteractive;

        // 2. Çakışan her hattı yeni derinlikten aynı seviyede çıkar; en yakın parçayla değiştir.
        std::vector<float> current;
        unpainted.download(current);

        std::vector<char> remove(contours.size(), 0);
        for (int k : conflicts) {
            std::vector<IsoContour> candidates = ContourExtractor::extractLevel(
                current, result.getWidth(), result.getHeight(), contours[k].level, contourSettings);

            int best = -1;
            float bestDistance = std::numeric_limits<float>::max();
            for (int c = 0; c < static_cast<int>(candidates.size()); ++c) {
                const float distance = ContourTopology::averageDistance(contours[k], candidates[c]);
                if (distance < bestDistance) {
                    bestDistance = distance;
                    best = c;
                }
            }

            if (best >= 0) {
                const float level = contours[k].level;
                contours[k] = std::move(candidates[best]);
                contours[k].level = level;
            } else {
                remove[k] = 1;   // bu seviye artık görüntüde yok (tamamen itildi)
            }
        }

        // 3. Eşleşmeyenleri sil; düzenlenen hattın indeksini koru.
        int editedIndex = index;
        for (int k = static_cast<int>(contours.size()) - 1; k >= 0; --k) {
            if (!remove[k]) continue;
            contours.erase(contours.begin() + k);
            if (k < editedIndex) --editedIndex;
        }

        rebuild();
        return editedIndex;
    } catch (const std::exception& error) {
        std::cerr << "[Kdepth] Hat duzenlemesi uygulanamadi: " << error.what() << "\n";
        rebuild();
        return index;
    }
}

// =====================================================================
// FIRÇA
// =====================================================================

void DepthLayerDocument::setPaint(std::shared_ptr<const DepthPaint> newPaint) {
    paint = std::move(newPaint);
    painter.setPaint(paint.get());
}

bool DepthLayerDocument::beginStroke(const DepthBrush& brush, const Kutil::RoiPoint& point) {
    if (!isReady() || unpainted.empty()) return false;
    try {
        painter.begin(brush, unpainted, result, workingRgb.data());
        strokePoint = point;
        strokeTo(point);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[Kdepth] Firca baslatilamadi: " << error.what() << "\n";
        setPaint(paint);
        return false;
    }
}

void DepthLayerDocument::strokeTo(const Kutil::RoiPoint& point) {
    if (!painter.isActive()) return;
    painter.stamp(strokePoint, point);
    painter.apply(unpainted, result);
    strokePoint = point;
}

void DepthLayerDocument::endStroke() {
    if (!painter.isActive()) return;
    try {
        paint = painter.end(paint.get());
        painter.compose(unpainted, result);
    } catch (const std::exception& error) {
        std::cerr << "[Kdepth] Firca duzeltmesi saklanamadi: " << error.what() << "\n";
        setPaint(paint);
    }
    touch();
}

void DepthLayerDocument::clearPaint() {
    if (!paint) return;
    setPaint(nullptr);
    painter.compose(unpainted, result);
    touch();
}

float DepthLayerDocument::depthAt(const Kutil::RoiPoint& point) const {
    if (result.empty()) return 0.0f;
    const int x = std::clamp(static_cast<int>(point.x), 0, result.getWidth() - 1);
    const int y = std::clamp(static_cast<int>(point.y), 0, result.getHeight() - 1);
    float value = 0.0f;
    cudaMemcpy(&value, result.data() + static_cast<std::size_t>(y) * result.getWidth() + x, sizeof(float), cudaMemcpyDeviceToHost);
    return value;
}

bool DepthLayerDocument::edgeCost(std::vector<float>& outCost) const {
    if (workingRgb.empty()) return false;
    try {
        Kivilcim::Core::Cuda::CudaBuffer<float> cost(static_cast<std::size_t>(workingWidth) * workingHeight);
        OperationWrapper::edgeCostMap(workingRgb.data(), workingWidth, workingHeight, CHANNELS, cost.data(), workingWidth, workingHeight);
        std::vector<float> host(cost.size());
        cost.copyToHost(host.data(), host.size());
        // Kernel 0..255 renk bekler ve üst satırdan başlar: maliyet = 1 / (1 + kazanç · eğim), eğim 255 ile
        // çarpılır; satırlar derinlik haritasının düzenine (satır 0 alt kenar) çevrilir.
        outCost.resize(host.size());
        for (int y = 0; y < workingHeight; ++y) {
            for (int x = 0; x < workingWidth; ++x) {
                const float value = host[static_cast<std::size_t>(workingHeight - 1 - y) * workingWidth + x];
                outCost[static_cast<std::size_t>(y) * workingWidth + x] = 1.0f / (1.0f + (1.0f / value - 1.0f) * 255.0f);
            }
        }
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[Kdepth] Kenar haritasi uretilemedi: " << error.what() << "\n";
        return false;
    }
}

void DepthLayerDocument::touch() {
    revision = nextRevision();
}

DepthDocumentState DepthLayerDocument::captureState() const {
    DepthDocumentState state;
    state.revision = revision;
    state.mode = mode;
    state.contourSettings = contourSettings;
    state.synthesisSettings = synthesisSettings;
    state.contours = contours;
    state.regions = regions;
    state.base = base;
    state.paint = paint;
    return state;
}

void DepthLayerDocument::restoreState(const DepthDocumentState& state) {
    mode = state.mode;
    contourSettings = state.contourSettings;
    synthesisSettings = state.synthesisSettings;
    contours = state.contours;
    regions = state.regions;
    if (state.base) base = state.base;
    if (state.paint != paint) setPaint(state.paint);

    rebuild();
    // Aynı durum aynı numarayı taşır; geçmiş bu sayede değişiklik görmez.
    revision = state.revision;
}

bool DepthLayerDocument::save(std::ostream& stream) const {
    if (!base) return false;

    writeValue(stream, FILE_MAGIC);
    writeValue(stream, paint ? FILE_VERSION_PAINT : FILE_VERSION);
    writeValue(stream, static_cast<std::int32_t>(workingWidth));
    writeValue(stream, static_cast<std::int32_t>(workingHeight));
    writeValue(stream, static_cast<std::int32_t>(mode));
    writeValue(stream, static_cast<std::int32_t>(contourSettings.levelCount));
    writeValue(stream, static_cast<std::uint8_t>(synthesisSettings.anchorBorders ? 1 : 0));
    writeValue(stream, synthesisSettings.borderDepth);

    writeValue(stream, static_cast<std::uint32_t>(contours.size()));
    for (const IsoContour& contour : contours) {
        writeValue(stream, contour.level);
        writeValue(stream, static_cast<std::uint8_t>(contour.closed ? 1 : 0));
        writePoints(stream, contour.points);
    }

    writeValue(stream, static_cast<std::uint32_t>(regions.size()));
    for (const DepthRegion& region : regions) {
        writeValue(stream, static_cast<std::int32_t>(region.fillMode));
        writeValue(stream, region.depthA);
        writeValue(stream, region.depthB);
        writeValue(stream, region.gradientStart.x);
        writeValue(stream, region.gradientStart.y);
        writeValue(stream, region.gradientEnd.x);
        writeValue(stream, region.gradientEnd.y);
        writePoints(stream, region.polygon.getPoints());
    }

    // Taban 16 bit'e nicemlenir (65536 seviye, ışıklandırma için fazlasıyla yeterli).
    std::vector<std::uint16_t> quantized(base->host.size());
    for (std::size_t i = 0; i < quantized.size(); ++i) {
        quantized[i] = static_cast<std::uint16_t>(std::clamp(base->host[i], 0.0f, 1.0f) * 65535.0f + 0.5f);
    }
    stream.write(reinterpret_cast<const char*>(quantized.data()),
                 static_cast<std::streamsize>(quantized.size() * sizeof(std::uint16_t)));
    if (paint && !paint->save(stream)) return false;
    return static_cast<bool>(stream);
}

DepthLayerDocument::FileState DepthLayerDocument::checkFile(std::istream& stream) {
    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    if (!readValue(stream, magic) || magic != FILE_MAGIC || !readValue(stream, version) || version < FILE_VERSION) {
        return FileState::INVALID;
    }
    return version > FILE_VERSION_PAINT ? FileState::NEWER : FileState::OK;
}

bool DepthLayerDocument::load(std::istream& stream) {
    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    std::int32_t width = 0;
    std::int32_t height = 0;
    std::int32_t modeValue = 0;
    std::int32_t levelCount = 0;
    std::uint8_t anchorBorders = 0;
    float borderDepth = 0.0f;

    if (!readValue(stream, magic) || magic != FILE_MAGIC) return false;
    if (!readValue(stream, version) || (version != FILE_VERSION && version != FILE_VERSION_PAINT)) return false;
    if (!readValue(stream, width) || !readValue(stream, height)) return false;
    if (width != workingWidth || height != workingHeight) {
        std::cerr << "[Kdepth] Kayitli derinlik boyutu gorselle uyusmuyor: "
                  << width << "x" << height << " / " << workingWidth << "x" << workingHeight << "\n";
        return false;
    }
    if (!readValue(stream, modeValue) || !readValue(stream, levelCount) ||
        !readValue(stream, anchorBorders) || !readValue(stream, borderDepth)) {
        return false;
    }

    std::vector<IsoContour> loadedContours;
    std::uint32_t contourCount = 0;
    if (!readValue(stream, contourCount) || contourCount > 100000u) return false;
    loadedContours.resize(contourCount);
    for (IsoContour& contour : loadedContours) {
        std::uint8_t closed = 0;
        if (!readValue(stream, contour.level) || !readValue(stream, closed) || !readPoints(stream, contour.points)) {
            return false;
        }
        contour.closed = closed != 0;
    }

    std::vector<DepthRegion> loadedRegions;
    std::uint32_t regionCount = 0;
    if (!readValue(stream, regionCount) || regionCount > 100000u) return false;
    loadedRegions.resize(regionCount);
    for (DepthRegion& region : loadedRegions) {
        std::int32_t fill = 0;
        std::vector<Kutil::RoiPoint> points;
        if (!readValue(stream, fill) || !readValue(stream, region.depthA) || !readValue(stream, region.depthB) ||
            !readValue(stream, region.gradientStart.x) || !readValue(stream, region.gradientStart.y) ||
            !readValue(stream, region.gradientEnd.x) || !readValue(stream, region.gradientEnd.y) ||
            !readPoints(stream, points)) {
            return false;
        }
        region.fillMode = fill == 1 ? RegionFillMode::GRADIENT : RegionFillMode::CONSTANT;
        region.polygon = Kutil::RoiPolygon(std::move(points));
    }

    std::vector<std::uint16_t> quantized(static_cast<std::size_t>(width) * height);
    stream.read(reinterpret_cast<char*>(quantized.data()),
                static_cast<std::streamsize>(quantized.size() * sizeof(std::uint16_t)));
    if (!stream) return false;

    std::shared_ptr<const DepthPaint> loadedPaint;
    if (version == FILE_VERSION_PAINT) {
        bool valid = false;
        loadedPaint = DepthPaint::load(stream, width, height, valid);
        if (!valid) return false;
    }

    auto loadedBase = std::make_shared<DepthBase>();
    loadedBase->map.resize(width, height);
    loadedBase->host.resize(quantized.size());
    for (std::size_t i = 0; i < quantized.size(); ++i) {
        loadedBase->host[i] = quantized[i] / 65535.0f;
    }
    loadedBase->map.upload(loadedBase->host);
    replaceBase(loadedBase);
    setPaint(std::move(loadedPaint));

    mode = modeValue == 1 ? DepthMode::MANUAL : DepthMode::AUTOMATIC;
    contourSettings.levelCount = std::clamp(static_cast<int>(levelCount), 2, 64);
    synthesisSettings.anchorBorders = anchorBorders != 0;
    synthesisSettings.borderDepth = borderDepth;
    contours = std::move(loadedContours);
    regions = std::move(loadedRegions);
    rebuild();
    return true;
}

void DepthLayerDocument::colorize(float* d_rgbOut) const {
    DepthSynthesizer::colorize(result, d_rgbOut);
}

} // namespace Kdepth
