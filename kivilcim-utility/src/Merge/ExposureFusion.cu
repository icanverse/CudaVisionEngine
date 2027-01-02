#include "Merge/ExposureFusion.h"

#include "Merge/FrameMap.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace Kutil {

namespace {

constexpr int BLOCK = 16;
constexpr float TARGET_BRIGHTNESS = 0.45f;      // tabana en yakın ortalama
constexpr float RELIABLE = 0.3f;                // çevreye göre parlaklıkta benzerlik eşiği
constexpr float GHOST = 0.11f;                  // beklenen parlaklıktan bu kadar sapma hareket sayılmaya başlar

__device__ inline float lumaOf(const float* v) { return 0.299f * v[0] + 0.587f * v[1] + 0.114f * v[2]; }

// 3x3 ortalama renk (gürültü hareket sanılmasın)
__device__ inline float3 meanOf(const float* rgb, int x, int y, int width, int height) {
    float sum[3] = {0.0f, 0.0f, 0.0f};
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const float* v = rgb + (static_cast<size_t>(min(max(y + j, 0), height - 1)) * width + min(max(x + i, 0), width - 1)) * 3;
            for (int c = 0; c < 3; ++c) sum[c] += v[c];
        }
    }
    return make_float3(sum[0] / 9.0f, sum[1] / 9.0f, sum[2] / 9.0f);
}

__global__ void meanKernel(const float* rgb, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float3 mean = meanOf(rgb, x, y, width, height);
    float* target = out + (static_cast<size_t>(y) * width + x) * 3;
    target[0] = mean.x;
    target[1] = mean.y;
    target[2] = mean.z;
}

__device__ inline float toneOf(const float* tones, int count, float value) {
    const float from = fminf(fmaxf(value, 0.0f), 1.0f) * (count - 1);
    const int tone = min(static_cast<int>(from), count - 2);
    return tones[tone] + (tones[tone + 1] - tones[tone]) * (from - tone);
}

// Tabandaki değerin bu karede olabileceği aralıktan sapma. Tabanın ezik yerinde yalnızca alt, patlak yerinde yalnızca üst
// sınır bilinmez: taban patlaksa daha aydınlık kare de patlak olmalıdır.
__device__ inline float deviation(const float* tones, int count, float base, float here) {
    constexpr float DARK = 0.04f, BRIGHT = 0.93f;
    const float low = base < DARK ? 0.0f : toneOf(tones, count, fminf(base, BRIGHT));
    const float high = base > BRIGHT ? 1.0f : toneOf(tones, count, fmaxf(base, DARK));
    return fmaxf(fmaxf(low - here, here - high), 0.0f);
}

// Ağırlık: iyi pozlanmışlık x renklilik x ayrıntı x (taban değilse) tabanla uyum
__global__ void fusionWeightKernel(const float* rgb, const float* base, const float* tones, int toneCount, float* mask, int width, int height, FrameMap map) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t index = static_cast<size_t>(y) * width + x;
    const float* v = rgb + index * 3;
    const auto luma = [&](int px, int py) {
        return lumaOf(rgb + (static_cast<size_t>(min(max(py, 0), height - 1)) * width + min(max(px, 0), width - 1)) * 3);
    };
    const float center = luma(x, y);
    const float detail = fabsf(4.0f * center - luma(x - 1, y) - luma(x + 1, y) - luma(x, y - 1) - luma(x, y + 1));
    const float mean = (v[0] + v[1] + v[2]) / 3.0f;
    const float color = sqrtf(((v[0] - mean) * (v[0] - mean) + (v[1] - mean) * (v[1] - mean) + (v[2] - mean) * (v[2] - mean)) / 3.0f);
    float exposed = 1.0f;
    for (int c = 0; c < 3; ++c) exposed *= expf(-(v[c] - 0.5f) * (v[c] - 0.5f) / (2.0f * 0.2f * 0.2f));
    float weight = (detail + 0.02f) * (color + 0.05f) * exposed + 1e-7f;
    if (tones != nullptr) {
        if (!inside(map, sourceOf(map, static_cast<float>(x), static_cast<float>(y)))) {
            weight = 0.0f;
        } else {
            // Kanallar ayrı ayrı: aynı parlaklıkta başka renkte bir nesne de harekettir.
            const float3 here = meanOf(rgb, x, y, width, height);
            const float* b = base + index * 3;
            const float most = fmaxf(fmaxf(deviation(tones, toneCount, b[0], here.x), deviation(tones, toneCount, b[1], here.y)),
                                     deviation(tones, toneCount, b[2], here.z));
            const float off = fmaxf(most - GHOST * 0.5f, 0.0f) / GHOST;
            weight *= expf(-off * off * 4.0f);
        }
    }
    mask[index] = weight;
}

dim3 gridOf(int width, int height) { return dim3((width + BLOCK - 1) / BLOCK, (height + BLOCK - 1) / BLOCK); }

const dim3 TILE(BLOCK, BLOCK);

void check() {
    const cudaError_t launched = cudaGetLastError();
    const cudaError_t status = launched != cudaSuccess ? launched : cudaDeviceSynchronize();
    if (status != cudaSuccess) throw std::runtime_error(std::string("HDR birleştirme: ") + cudaGetErrorString(status));
}

} // namespace

std::size_t ExposureFusion::memoryNeeded(int w, int h, std::size_t) const {
    return static_cast<std::size_t>(static_cast<double>(w) * h * sizeof(float) * 9.0) + PyramidBlender::memoryNeeded(w, h, true);
}

bool ExposureFusion::measure(const std::vector<float>& rgb, int frameWidth, int frameHeight) {
    if (frames.empty()) {
        if (frameWidth < 64 || frameHeight < 64) throw std::runtime_error("kare çok küçük");
        width = frameWidth;
        height = frameHeight;
        const float scale = std::min(1.0f, static_cast<float>(ImageAligner::WORKING_SIDE) / std::max(width, height));
        grayWidth = std::max(8, static_cast<int>(std::lround(width * scale)));
        grayHeight = std::max(8, static_cast<int>(std::lround(height * scale)));
    }
    if (frameWidth != width || frameHeight != height || rgb.size() != static_cast<std::size_t>(width) * height * 3) {
        throw std::runtime_error("kareler aynı boyutta değil");
    }
    Frame frame;
    frame.gray = ImageAligner::grayCopy(rgb, width, height, grayWidth, grayHeight);
    double sum = 0.0;
    for (const float value : frame.gray) sum += value;
    frame.brightness = static_cast<float>(sum / static_cast<double>(frame.gray.size()));
    frames.push_back(std::move(frame));
    return true;
}

void ExposureFusion::analyze() {
    if (frames.empty()) throw std::runtime_error("birleştirilecek kare yok");
    std::vector<std::size_t> order = FrameMerger::blendOrder(frames.size());
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return frames[a].brightness < frames[b].brightness; });
    std::size_t middle = 0;
    for (std::size_t i = 1; i < order.size(); ++i) {
        if (std::fabs(frames[order[i]].brightness - TARGET_BRIGHTNESS) < std::fabs(frames[order[middle]].brightness - TARGET_BRIGHTNESS)) middle = i;
    }
    reference = order[middle];
    if (aligning) {
        // Tabandan dışarı doğru, her kare pozlaması en yakın kullanılan kareye hizalanır.
        const auto chain = [&](int step) {
            std::size_t last = reference;
            std::vector<float> lastContrast = ImageAligner::localContrast(frames[reference].gray, grayWidth, grayHeight);
            for (int i = static_cast<int>(middle) + step; i >= 0 && i < static_cast<int>(order.size()); i += step) {
                Frame& frame = frames[order[i]];
                std::vector<float> contrast = ImageAligner::localContrast(frame.gray, grayWidth, grayHeight);
                ImageAligner::Options options;
                options.reliable = RELIABLE;
                const ImageAligner::Result result = ImageAligner::align(lastContrast, contrast, grayWidth, grayHeight, options);
                frame.used = result.reliable;
                if (!frame.used) continue;
                frame.transform = frames[last].transform.then(result.transform);
                last = order[i];
                lastContrast = std::move(contrast);
            }
        };
        chain(-1);
        chain(1);
    }
    // Beklenen parlaklık: iki karenin örtüşen yerdeki dağılımları eşlenir (az sayıda hareketli nokta sonucu bozmaz).
    const Frame& base = frames[reference];
    const float side = static_cast<float>(std::max(grayWidth, grayHeight)), cx = grayWidth * 0.5f - 0.5f, cy = grayHeight * 0.5f - 0.5f;
    for (Frame& frame : frames) {
        if (!frame.used) continue;
        std::vector<float> mine, theirs;
        for (int y = 0; y < grayHeight; y += 2) {
            for (int x = 0; x < grayWidth; x += 2) {
                const float u = (x - cx) / side, v = (y - cy) / side;
                const int sx = static_cast<int>(std::lround((frame.transform.a * u - frame.transform.b * v + frame.transform.x) * side + cx));
                const int sy = static_cast<int>(std::lround((frame.transform.b * u + frame.transform.a * v + frame.transform.y) * side + cy));
                if (sx < 0 || sy < 0 || sx >= grayWidth || sy >= grayHeight) continue;
                mine.push_back(frame.gray[static_cast<std::size_t>(sy) * grayWidth + sx]);
                theirs.push_back(base.gray[static_cast<std::size_t>(y) * grayWidth + x]);
            }
        }
        if (mine.empty()) {
            frame.used = &frame == &base;
            continue;
        }
        std::sort(mine.begin(), mine.end());
        std::sort(theirs.begin(), theirs.end());
        for (int i = 0; i < TONES; ++i) {
            const float tone = static_cast<float>(i) / (TONES - 1);
            const auto low = std::lower_bound(theirs.begin(), theirs.end(), tone), high = std::upper_bound(low, theirs.end(), tone);
            const std::size_t rank = static_cast<std::size_t>((low - theirs.begin() + (high - theirs.begin())) / 2);
            frame.expected[i] = mine[std::min(rank, mine.size() - 1)];
        }
    }
}

std::vector<std::size_t> ExposureFusion::blendOrder(std::size_t count) const {
    std::vector<std::size_t> order = FrameMerger::blendOrder(count);
    std::rotate(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(reference), order.begin() + static_cast<std::ptrdiff_t>(reference) + 1);
    return order;
}

void ExposureFusion::prepare() {
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    source.resizeDiscard(pixels * 3);
    aligned.resizeDiscard(pixels * 3);
    base.resizeDiscard(pixels * 3);
    tones.resizeDiscard(TONES);
    blender.begin(width, height, true);
    blended = 0;
}

void ExposureFusion::blend(const std::vector<float>& rgb) {
    if (!blender.started() || blended >= frames.size()) throw std::runtime_error("fazla kare");
    if (rgb.size() != static_cast<std::size_t>(width) * height * 3) throw std::runtime_error("kare değişmiş");
    const std::size_t index = blendOrder(frames.size())[blended++];
    const Frame& frame = frames[index];
    if (!frame.used) return;
    source.copyFromHost(rgb.data(), rgb.size());
    PyramidBlender::warp(source, aligned, width, height, frame.transform, 1.0f);
    const FrameMap map{frame.transform.a, frame.transform.b, frame.transform.x, frame.transform.y, width, height};
    const bool isBase = index == reference;
    if (isBase) meanKernel<<<gridOf(width, height), TILE>>>(aligned.data(), base.data(), width, height);
    else tones.copyFromHost(frame.expected.data(), frame.expected.size());
    fusionWeightKernel<<<gridOf(width, height), TILE>>>(aligned.data(), base.data(), isBase ? nullptr : tones.data(), TONES, blender.mask().data(), width, height, map);
    check();
    blender.add(aligned);
}

void ExposureFusion::finish(MergedImage& result) {
    if (!blender.started() || blended != frames.size()) throw std::runtime_error("eksik kare");
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    std::vector<float> rgb(pixels * 3);
    blender.finish().copyToHost(rgb.data(), rgb.size());
    blender.release();
    result.width = width;
    result.height = height;
    result.rgba.resize(pixels * 4);
    for (std::size_t i = 0; i < pixels; ++i) {
        for (int c = 0; c < 3; ++c) result.rgba[i * 4 + c] = std::clamp(rgb[i * 3 + c], 0.0f, 1.0f);
        result.rgba[i * 4 + 3] = 1.0f;
    }
}

} // namespace Kutil
