#include "Merge/FocusStack.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace Kutil {

namespace {

constexpr int BLOCK = 16;
constexpr int SMALLEST_LEVEL = 24;
constexpr int VOTE_RADIUS = 4;
constexpr float CONFIDENT = 0.35f;      // bu güvenin altındaki yer çevresinden dolar

struct Map {        // hedef pikseli → kaynak pikseli
    float a, b, x, y;
    int width, height;
};

__device__ inline float2 sourceOf(const Map& map, float px, float py) {
    const float side = static_cast<float>(max(map.width, map.height));
    const float cx = map.width * 0.5f - 0.5f, cy = map.height * 0.5f - 0.5f;
    const float u = (px - cx) / side, v = (py - cy) / side;
    return make_float2((map.a * u - map.b * v + map.x) * side + cx, (map.b * u + map.a * v + map.y) * side + cy);
}

__device__ inline bool inside(const Map& map, const float2& p) {
    return p.x >= 0.0f && p.y >= 0.0f && p.x <= map.width - 1.0f && p.y <= map.height - 1.0f;
}

__device__ inline void cubicWeights(float t, float (&w)[4]) {
    const float t2 = t * t, t3 = t2 * t;
    w[0] = 0.5f * (-t + 2.0f * t2 - t3);
    w[1] = 0.5f * (2.0f - 5.0f * t2 + 3.0f * t3);
    w[2] = 0.5f * (t + 4.0f * t2 - 3.0f * t3);
    w[3] = 0.5f * (t3 - t2);
}

__global__ void warpKernel(const float* source, float* target, Map map, float gain) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= map.width || y >= map.height) return;
    const float2 p = sourceOf(map, static_cast<float>(x), static_cast<float>(y));
    const int ix = static_cast<int>(floorf(p.x)), iy = static_cast<int>(floorf(p.y));
    float wx[4], wy[4], sum[3] = {0.0f, 0.0f, 0.0f};
    cubicWeights(p.x - ix, wx);
    cubicWeights(p.y - iy, wy);
    for (int j = 0; j < 4; ++j) {
        const int sy = min(max(iy + j - 1, 0), map.height - 1);
        for (int i = 0; i < 4; ++i) {
            const int sx = min(max(ix + i - 1, 0), map.width - 1);
            const float* v = source + (static_cast<size_t>(sy) * map.width + sx) * 3;
            const float w = wx[i] * wy[j];
            for (int c = 0; c < 3; ++c) sum[c] += v[c] * w;
        }
    }
    float* out = target + (static_cast<size_t>(y) * map.width + x) * 3;
    for (int c = 0; c < 3; ++c) out[c] = fmaxf(sum[c] * gain, 0.0f);
}

// Yarı boyutta netlik: parlaklığın ikinci türevi. Kaynağın dışında -1 (o kare orada yok).
__global__ void sharpnessKernel(const float* rgb, float* out, int width, int height, Map map) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const auto luma = [&](int mx, int my) {
        mx = min(max(mx, 0), width - 1) * 2;
        my = min(max(my, 0), height - 1) * 2;
        float sum = 0.0f;
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 2; ++i) {
                const float* v = rgb + (static_cast<size_t>(min(my + j, map.height - 1)) * map.width + min(mx + i, map.width - 1)) * 3;
                sum += 0.299f * v[0] + 0.587f * v[1] + 0.114f * v[2];
            }
        }
        return sum * 0.25f;
    };
    const float center = 2.0f * luma(x, y);
    const float value = fabsf(center - luma(x - 1, y) - luma(x + 1, y)) + fabsf(center - luma(x, y - 1) - luma(x, y + 1));
    out[static_cast<size_t>(y) * width + x] = value;
}

__global__ void blurKernel(const float* source, float* target, int width, int height, int radius, float sigma, bool vertical) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float sum = 0.0f, total = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        const int sx = vertical ? x : min(max(x + i, 0), width - 1), sy = vertical ? min(max(y + i, 0), height - 1) : y;
        const float w = expf(-0.5f * i * i / (sigma * sigma));
        sum += source[static_cast<size_t>(sy) * width + sx] * w;
        total += w;
    }
    target[static_cast<size_t>(y) * width + x] = sum / total;
}

__global__ void chooseKernel(const float* sharpness, float* best, float* worst, unsigned char* chosen, int width, int height, Map map, int index) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    if (!inside(map, sourceOf(map, x * 2.0f + 0.5f, y * 2.0f + 0.5f))) return;
    const size_t i = static_cast<size_t>(y) * width + x;
    const float value = sharpness[i];
    if (index == 0 || value > best[i]) {
        best[i] = value;
        chosen[i] = static_cast<unsigned char>(index);
    }
    if (index == 0 || value < worst[i]) worst[i] = value;
}

__device__ inline float confidenceOf(float best, float worst) {
    const float ratio = best / (worst + 1e-4f);      // gürültü her karede aynıdır, gerçek ayrıntı bulanık karede kaybolur
    return fminf(fmaxf((ratio - 1.3f) / 0.9f, 0.0f), 1.0f);
}

// Çevrenin güvenle ağırlıklı oyu: tek tük yanlış seçimleri siler.
__global__ void voteKernel(const unsigned char* chosen, const float* best, const float* worst, unsigned char* labels, float* confidence,
                           int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    unsigned char kinds[(2 * VOTE_RADIUS + 1) * (2 * VOTE_RADIUS + 1)];
    float votes[(2 * VOTE_RADIUS + 1) * (2 * VOTE_RADIUS + 1)];
    int count = 0;
    float total = 0.0f;
    for (int j = -VOTE_RADIUS; j <= VOTE_RADIUS; ++j) {
        for (int i = -VOTE_RADIUS; i <= VOTE_RADIUS; ++i) {
            const int sx = x + i, sy = y + j;
            if (sx < 0 || sy < 0 || sx >= width || sy >= height) continue;
            const size_t k = static_cast<size_t>(sy) * width + sx;
            const float vote = confidenceOf(best[k], worst[k]) + 0.01f;
            total += 1.0f;
            int slot = 0;
            while (slot < count && kinds[slot] != chosen[k]) ++slot;
            if (slot == count) {
                kinds[count] = chosen[k];
                votes[count++] = 0.0f;
            }
            votes[slot] += vote;
        }
    }
    int winner = 0;
    for (int k = 1; k < count; ++k) {
        if (votes[k] > votes[winner]) winner = k;
    }
    const size_t index = static_cast<size_t>(y) * width + x;
    labels[index] = kinds[winner];
    confidence[index] = votes[winner] / total;
}

__global__ void maskKernel(const unsigned char* labels, int mapWidth, int mapHeight, int index, float* mask, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float fx = (x + 0.5f) * 0.5f - 0.5f, fy = (y + 0.5f) * 0.5f - 0.5f;
    const int ix = static_cast<int>(floorf(fx)), iy = static_cast<int>(floorf(fy));
    float sum = 0.0f;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const int sx = min(max(ix + i, 0), mapWidth - 1), sy = min(max(iy + j, 0), mapHeight - 1);
            if (labels[static_cast<size_t>(sy) * mapWidth + sx] == index) sum += (i ? fx - ix : 1.0f - fx + ix) * (j ? fy - iy : 1.0f - fy + iy);
        }
    }
    mask[static_cast<size_t>(y) * width + x] = sum;
}

__global__ void downKernel(const float* source, int width, int height, int channels, float* target, int targetWidth, int targetHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= targetWidth || y >= targetHeight) return;
    const float w[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    for (int c = 0; c < channels; ++c) {
        float sum = 0.0f;
        for (int j = 0; j < 5; ++j) {
            const int sy = min(max(y * 2 + j - 2, 0), height - 1);
            for (int i = 0; i < 5; ++i) {
                const int sx = min(max(x * 2 + i - 2, 0), width - 1);
                sum += source[(static_cast<size_t>(sy) * width + sx) * channels + c] * w[i] * w[j];
            }
        }
        target[(static_cast<size_t>(y) * targetWidth + x) * channels + c] = sum;
    }
}

__global__ void upKernel(const float* source, int width, int height, float* target, int targetWidth, int targetHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= targetWidth || y >= targetHeight) return;
    const int ix = x >> 1, iy = y >> 1;
    const float ex[3] = {0.125f, 0.75f, 0.125f}, ox[3] = {0.0f, 0.5f, 0.5f};
    const float* wx = (x & 1) ? ox : ex;
    const float* wy = (y & 1) ? ox : ex;
    for (int c = 0; c < 3; ++c) {
        float sum = 0.0f;
        for (int j = 0; j < 3; ++j) {
            const int sy = min(max(iy + j - 1, 0), height - 1);
            for (int i = 0; i < 3; ++i) {
                const int sx = min(max(ix + i - 1, 0), width - 1);
                sum += source[(static_cast<size_t>(sy) * width + sx) * 3 + c] * wx[i] * wy[j];
            }
        }
        target[(static_cast<size_t>(y) * targetWidth + x) * 3 + c] = sum;
    }
}

// sum += (image - below) * mask; below yoksa (en küçük kat) görüntünün kendisi.
__global__ void accumulateKernel(const float* image, const float* below, const float* mask, float* sum, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t i = static_cast<size_t>(y) * width + x;
    for (int c = 0; c < 3; ++c) sum[i * 3 + c] += (image[i * 3 + c] - (below != nullptr ? below[i * 3 + c] : 0.0f)) * mask[i];
}

__global__ void addKernel(float* target, const float* other, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t i = (static_cast<size_t>(y) * width + x) * 3;
    for (int c = 0; c < 3; ++c) target[i + c] += other[i + c];
}

dim3 gridOf(int width, int height) {
    return dim3((width + BLOCK - 1) / BLOCK, (height + BLOCK - 1) / BLOCK);
}

void check() {
    const cudaError_t launched = cudaGetLastError();
    const cudaError_t status = launched != cudaSuccess ? launched : cudaDeviceSynchronize();
    if (status != cudaSuccess) throw std::runtime_error(std::string("odak birleştirme: ") + cudaGetErrorString(status));
}

const dim3 TILE(BLOCK, BLOCK);

// Küçük gri kopya (alan ortalaması).
std::vector<float> grayCopy(const std::vector<float>& rgb, int width, int height, int targetWidth, int targetHeight) {
    std::vector<float> gray(static_cast<std::size_t>(targetWidth) * targetHeight);
    for (int y = 0; y < targetHeight; ++y) {
        const int top = static_cast<int>(static_cast<long long>(y) * height / targetHeight);
        const int bottom = std::max(top + 1, static_cast<int>(static_cast<long long>(y + 1) * height / targetHeight));
        for (int x = 0; x < targetWidth; ++x) {
            const int left = static_cast<int>(static_cast<long long>(x) * width / targetWidth);
            const int right = std::max(left + 1, static_cast<int>(static_cast<long long>(x + 1) * width / targetWidth));
            float sum = 0.0f;
            for (int j = top; j < bottom; ++j) {
                const float* row = rgb.data() + (static_cast<std::size_t>(j) * width + left) * 3;
                for (int i = left; i < right; ++i, row += 3) sum += 0.299f * row[0] + 0.587f * row[1] + 0.114f * row[2];
            }
            gray[static_cast<std::size_t>(y) * targetWidth + x] = sum / static_cast<float>((bottom - top) * (right - left));
        }
    }
    return gray;
}

} // namespace

std::size_t FocusStack::memoryNeeded(int width, int height) {
    // kaynak 3 + hizalı/piramit 3 + toplam 3 (piramitler 4/3) + maske 4/3 + ara 3 + haritalar 5/4
    return static_cast<std::size_t>(static_cast<double>(width) * height * sizeof(float) * (3.0 + 4.0 + 4.0 + 1.34 + 3.0 + 1.25));
}

void FocusStack::load(const std::vector<float>& rgb, const Frame& frame) {
    source.copyFromHost(rgb.data(), rgb.size());
    const Map map{frame.transform.a, frame.transform.b, frame.transform.x, frame.transform.y, width, height};
    warpKernel<<<gridOf(width, height), TILE>>>(source.data(), aligned.data(), map, frame.gain);
    check();
}

bool FocusStack::measure(const std::vector<float>& rgb, int frameWidth, int frameHeight) {
    if (frames.empty()) {
        if (frameWidth < 64 || frameHeight < 64) throw std::runtime_error("kare çok küçük");
        width = frameWidth;
        height = frameHeight;
        mapWidth = (width + 1) / 2;
        mapHeight = (height + 1) / 2;
        const std::size_t pixels = static_cast<std::size_t>(width) * height, cells = static_cast<std::size_t>(mapWidth) * mapHeight;
        source.resizeDiscard(pixels * 3);
        aligned.resizeDiscard(pixels * 3);
        for (Buffer* buffer : {&sharpness, &scratch, &best, &worst}) buffer->resizeDiscard(cells);
        best.zero();
        worst.zero();
        chosen.resizeDiscard(cells);
        chosen.zero();
        const float scale = std::min(1.0f, static_cast<float>(ImageAligner::WORKING_SIDE) / std::max(width, height));
        grayWidth = std::max(8, static_cast<int>(std::lround(width * scale)));
        grayHeight = std::max(8, static_cast<int>(std::lround(height * scale)));
    }
    if (frameWidth != width || frameHeight != height || rgb.size() != static_cast<std::size_t>(width) * height * 3) {
        throw std::runtime_error("kareler aynı boyutta değil");
    }
    if (frames.size() >= 255) throw std::runtime_error("en çok 255 kare birleştirilir");

    Frame frame;
    const int index = static_cast<int>(frames.size());
    if (aligning) {
        // Komşu kareye hizalanır: netlik farkı en azdır. Zincir ilk kareye bağlanır.
        std::vector<float> gray = grayCopy(rgb, width, height, grayWidth, grayHeight);
        if (lastUsed >= 0) {
            const ImageAligner::Result result = ImageAligner::align(lastGray, gray, grayWidth, grayHeight);
            frame.similarity = result.similarity;
            frame.used = result.reliable;
            if (frame.used) {
                frame.transform = frames[lastUsed].transform.then(result.transform);
                frame.gain = std::clamp(frames[lastUsed].gain * result.gain, 0.25f, 4.0f);
                if (std::fabs(frame.gain - 1.0f) < 0.005f) frame.gain = 1.0f;
            }
        }
        if (frame.used) lastGray = std::move(gray);
    }
    frames.push_back(frame);
    if (!frame.used) return false;
    lastUsed = index;

    load(rgb, frame);
    const Map map{frame.transform.a, frame.transform.b, frame.transform.x, frame.transform.y, width, height};
    const float sigma = std::max(2.0f, static_cast<float>(std::max(mapWidth, mapHeight)) / 700.0f);
    const int radius = static_cast<int>(std::ceil(sigma * 2.5f));
    const dim3 grid = gridOf(mapWidth, mapHeight);
    sharpnessKernel<<<grid, TILE>>>(aligned.data(), sharpness.data(), mapWidth, mapHeight, map);
    blurKernel<<<grid, TILE>>>(sharpness.data(), scratch.data(), mapWidth, mapHeight, radius, sigma, false);
    blurKernel<<<grid, TILE>>>(scratch.data(), sharpness.data(), mapWidth, mapHeight, radius, sigma, true);
    chooseKernel<<<grid, TILE>>>(sharpness.data(), best.data(), worst.data(), chosen.data(), mapWidth, mapHeight, map, index);
    check();
    return true;
}

void FocusStack::prepare() {
    if (frames.empty()) throw std::runtime_error("birleştirilecek kare yok");
    const std::size_t cells = static_cast<std::size_t>(mapWidth) * mapHeight;
    Kivilcim::Core::Cuda::CudaBuffer<unsigned char> voted(cells);
    voteKernel<<<gridOf(mapWidth, mapHeight), TILE>>>(chosen.data(), best.data(), worst.data(), voted.data(), scratch.data(), mapWidth, mapHeight);
    check();
    labels.resize(cells);
    std::vector<float> confidence(cells);
    voted.copyToHost(labels.data(), cells);
    scratch.copyToHost(confidence.data(), cells);

    // Düz yerler (güvensiz): çevredeki güvenli seçimlerin ortalaması, piramitte yukarı çıkarak aranır.
    struct Level {
        int width, height;
        std::vector<float> value, weight;
    };
    std::vector<Level> levels(1);
    levels[0] = {mapWidth, mapHeight, std::vector<float>(cells), std::vector<float>(cells)};
    for (std::size_t i = 0; i < cells; ++i) {
        const float weight = confidence[i] >= CONFIDENT ? confidence[i] : 0.0f;
        levels[0].weight[i] = weight;
        levels[0].value[i] = weight * labels[i];
    }
    while (levels.back().width > 1 || levels.back().height > 1) {
        const Level& fine = levels.back();
        Level coarse{(fine.width + 1) / 2, (fine.height + 1) / 2, {}, {}};
        coarse.value.assign(static_cast<std::size_t>(coarse.width) * coarse.height, 0.0f);
        coarse.weight = coarse.value;
        for (int y = 0; y < fine.height; ++y) {
            for (int x = 0; x < fine.width; ++x) {
                const std::size_t from = static_cast<std::size_t>(y) * fine.width + x, to = static_cast<std::size_t>(y / 2) * coarse.width + x / 2;
                coarse.value[to] += fine.value[from] * 0.25f;
                coarse.weight[to] += fine.weight[from] * 0.25f;
            }
        }
        levels.push_back(std::move(coarse));
    }
    // Kabadan inceye: boş hücre üstündekinin aradeğerini alır.
    Level filled = levels.back();
    filled.value[0] = filled.weight[0] > 0.0f ? filled.value[0] / filled.weight[0] : -1.0f;      // -1: hiç güvenli yer yok
    for (int l = static_cast<int>(levels.size()) - 2; l >= 0; --l) {
        Level& level = levels[l];
        for (int y = 0; y < level.height; ++y) {
            for (int x = 0; x < level.width; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * level.width + x;
                const float fx = std::clamp((x + 0.5f) * 0.5f - 0.5f, 0.0f, filled.width - 1.0f), fy = std::clamp((y + 0.5f) * 0.5f - 0.5f, 0.0f, filled.height - 1.0f);
                const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
                const int jx = std::min(ix + 1, filled.width - 1), jy = std::min(iy + 1, filled.height - 1);
                const auto at = [&](int px, int py) { return filled.value[static_cast<std::size_t>(py) * filled.width + px]; };
                const float around = (at(ix, iy) * (1 - fx + ix) + at(jx, iy) * (fx - ix)) * (1 - fy + iy) +
                                     (at(ix, jy) * (1 - fx + ix) + at(jx, jy) * (fx - ix)) * (fy - iy);
                const float trust = std::min(level.weight[i] / 0.25f, 1.0f);
                level.value[i] = level.weight[i] > 0.0f ? level.value[i] / level.weight[i] * trust + around * (1.0f - trust) : around;
            }
        }
        filled = std::move(level);
    }

    const float side = static_cast<float>(std::max(width, height)), cx = width * 0.5f - 0.5f, cy = height * 0.5f - 0.5f;
    std::vector<std::size_t> counts(frames.size(), 0);
    for (int y = 0; y < mapHeight; ++y) {
        for (int x = 0; x < mapWidth; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * mapWidth + x;
            int label = labels[i];
            if (confidence[i] < CONFIDENT && filled.value[i] >= 0.0f) {
                label = std::clamp(static_cast<int>(std::lround(filled.value[i])), 0, static_cast<int>(frames.size()) - 1);
                while (label > 0 && !frames[label].used) --label;
            }
            // Karenin görmediği kenar ilk kareden gelir.
            const Similarity& t = frames[label].transform;
            const float u = (x * 2 + 0.5f - cx) / side, v = (y * 2 + 0.5f - cy) / side;
            const float sx = (t.a * u - t.b * v + t.x) * side + cx, sy = (t.b * u + t.a * v + t.y) * side + cy;
            if (sx < 0.0f || sy < 0.0f || sx > width - 1.0f || sy > height - 1.0f) label = 0;
            labels[i] = static_cast<unsigned char>(label);
            ++counts[label];
        }
    }
    for (std::size_t k = 0; k < frames.size(); ++k) frames[k].share = static_cast<float>(counts[k]) / static_cast<float>(cells);

    for (Buffer* buffer : {&sharpness, &scratch, &best, &worst}) buffer->reset();
    chosen.copyFromHost(labels.data(), cells);

    // En ince katın görüntüsü aligned'dır.
    pyramid.clear();
    for (int w = width, h = height;; w = (w + 1) / 2, h = (h + 1) / 2) {
        Layer layer;
        layer.width = w;
        layer.height = h;
        const std::size_t count = static_cast<std::size_t>(w) * h;
        if (!pyramid.empty()) layer.image.resizeDiscard(count * 3);
        layer.mask.resizeDiscard(count);
        layer.sum.resizeDiscard(count * 3);
        layer.sum.zero();
        pyramid.push_back(std::move(layer));
        if (std::min(w, h) <= SMALLEST_LEVEL) break;
    }
    upsampled.resizeDiscard(static_cast<std::size_t>(width) * height * 3);
    blended = 0;
}

void FocusStack::blend(const std::vector<float>& rgb) {
    if (pyramid.empty() || blended >= static_cast<int>(frames.size())) throw std::runtime_error("fazla kare");
    const int index = blended++;
    const Frame& frame = frames[index];
    if (!frame.used || frame.share <= 0.0f) return;
    if (rgb.size() != static_cast<std::size_t>(width) * height * 3) throw std::runtime_error("kare değişmiş");
    load(rgb, frame);
    maskKernel<<<gridOf(width, height), TILE>>>(chosen.data(), mapWidth, mapHeight, index, pyramid[0].mask.data(), width, height);
    for (std::size_t l = 0; l < pyramid.size(); ++l) {
        Layer& layer = pyramid[l];
        const float* image = l == 0 ? aligned.data() : layer.image.data();
        const dim3 grid = gridOf(layer.width, layer.height);
        const float* below = nullptr;
        if (l + 1 < pyramid.size()) {
            Layer& next = pyramid[l + 1];
            const dim3 nextGrid = gridOf(next.width, next.height);
            downKernel<<<nextGrid, TILE>>>(image, layer.width, layer.height, 3, next.image.data(), next.width, next.height);
            downKernel<<<nextGrid, TILE>>>(layer.mask.data(), layer.width, layer.height, 1, next.mask.data(), next.width, next.height);
            upKernel<<<grid, TILE>>>(next.image.data(), next.width, next.height, upsampled.data(), layer.width, layer.height);
            below = upsampled.data();
        }
        accumulateKernel<<<grid, TILE>>>(image, below, layer.mask.data(), layer.sum.data(), layer.width, layer.height);
    }
    check();
}

void FocusStack::finish(std::vector<float>& rgba) {
    if (pyramid.empty() || blended != static_cast<int>(frames.size())) throw std::runtime_error("eksik kare");
    for (std::size_t l = pyramid.size() - 1; l > 0; --l) {
        Layer& target = pyramid[l - 1];
        const dim3 grid = gridOf(target.width, target.height);
        upKernel<<<grid, TILE>>>(pyramid[l].sum.data(), pyramid[l].width, pyramid[l].height, upsampled.data(), target.width, target.height);
        addKernel<<<grid, TILE>>>(target.sum.data(), upsampled.data(), target.width, target.height);
    }
    check();
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    std::vector<float> rgb(pixels * 3);
    pyramid[0].sum.copyToHost(rgb.data(), rgb.size());
    rgba.resize(pixels * 4);
    for (std::size_t i = 0; i < pixels; ++i) {
        for (int c = 0; c < 3; ++c) rgba[i * 4 + c] = std::clamp(rgb[i * 3 + c], 0.0f, 1.0f);
        rgba[i * 4 + 3] = 1.0f;
    }
}

} // namespace Kutil
