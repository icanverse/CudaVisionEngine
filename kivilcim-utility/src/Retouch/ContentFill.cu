#include "Retouch/ContentFill.h"

#include "../Paint/PaintMath.cuh"
#include "Cuda/CudaError.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace Kutil {

namespace {

using Kivilcim::Core::Cuda::CudaBuffer;
using Kivilcim::Core::Cuda::throwIfFailed;

constexpr int PATCH = 3;                        // yama yarıçapı (7×7)
constexpr int MIN_CONTEXT = 48;                 // alanın çevresinde en az bu kadar piksel örneklenir
constexpr int MIN_LEVEL_SIDE = 24;              // en kaba düzeyin kısa kenarı
constexpr int MIN_SOURCES = 64;                 // bir düzeyde en az bu kadar örnek yama olmalı
constexpr int WIDE_SEARCH_PIXELS = 1200 * 1200; // bundan büyük düzeylerde yalnızca yakın arama yapılır
constexpr long long MAX_REGION_PIXELS = 12'000'000;
constexpr int CONFIDENCE_STEPS = 32;
constexpr float CONFIDENCE_BASE = 1.1f;
constexpr float TEXTURE_WEIGHT = 20.0f;         // doku (ortalama gradyan) farkının renk farkına göre ağırlığı

// Bir çözünürlük düzeyi (satır 0 üst kenar).
struct LevelView {
    float4* color;              // rgb 0-1; w: 1 bilinen, 0 doldurulacak
    float2* texture;            // yatay / düşey gradyanın bu düzeydeki ortalaması: pürüzlü yere düz yama yakıştırılmaz
    float* confidence;          // doldurulacak piksellerde sınırdan uzaklaştıkça azalır
    unsigned char* source;      // 1: bu merkezli yama bütünüyle bilinen piksellerden oluşur
    unsigned char* wanted;      // 1: yaması doldurulacak alana değer (eşleme aranır)
    int width, height;
};

struct Level {
    CudaBuffer<float> color;
    CudaBuffer<float> texture;
    CudaBuffer<float> confidence;
    CudaBuffer<unsigned char> source;
    CudaBuffer<unsigned char> wanted;
    CudaBuffer<int> sources;    // geçerli yama merkezleri (indis)
    int sourceCount = 0;
    int width = 0;
    int height = 0;

    void resize(int newWidth, int newHeight) {
        width = newWidth;
        height = newHeight;
        const std::size_t count = static_cast<std::size_t>(width) * height;
        color.resizeDiscard(count * 4);
        texture.resizeDiscard(count * 2);
        confidence.resizeDiscard(count);
        source.resizeDiscard(count);
        wanted.resizeDiscard(count);
    }
    [[nodiscard]] LevelView view() {
        return {reinterpret_cast<float4*>(color.data()), reinterpret_cast<float2*>(texture.data()), confidence.data(), source.data(), wanted.data(), width, height};
    }
};

dim3 gridOf(int width, int height) { return dim3((width + 15) / 16, (height + 15) / 16); }
const dim3 BLOCK(16, 16);

__device__ size_t at(const LevelView& level, int x, int y) { return x + static_cast<size_t>(y) * level.width; }

__device__ unsigned hashOf(unsigned x, unsigned y, unsigned z) {
    unsigned h = x * 374761393u + y * 668265263u + z * 2246822519u;
    h = (h ^ (h >> 15)) * 2654435761u;
    h = (h ^ (h >> 13)) * 3266489917u;
    return h ^ (h >> 16);
}

// Bölgeyi okur; factor > 1 ise küçültür. Doldurulacak ya da saydam piksele değen hücre bilinmeyendir.
__global__ void loadKernel(const unsigned char* image, const unsigned char* hole, int width, int height, int left, int top,
                           int regionWidth, int regionHeight, int factor, LevelView level) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    float count = 0.0f;
    bool known = true;
    for (int j = 0; j < factor; ++j) {
        for (int i = 0; i < factor; ++i) {
            const int rx = x * factor + i, ry = y * factor + j;
            if (rx >= regionWidth || ry >= regionHeight) continue;
            const unsigned char* p = image + 4 * (left + rx + static_cast<size_t>(height - 1 - (top + ry)) * width);
            sum.x += p[0]; sum.y += p[1]; sum.z += p[2];
            count += 255.0f;
            if (hole[rx + static_cast<size_t>(ry) * regionWidth] > 0 || p[3] < 128) known = false;
        }
    }
    level.color[at(level, x, y)] = make_float4(sum.x / count, sum.y / count, sum.z / count, known ? 1.0f : 0.0f);
}

__device__ float lumaOf(const float4& c) { return 0.299f * c.x + 0.587f * c.y + 0.114f * c.z; }

__global__ void textureKernel(LevelView level) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    const float4 here = level.color[at(level, x, y)];
    float2 value = make_float2(0.0f, 0.0f);
    if (here.w > 0.5f) {
        const float4 right = level.color[at(level, min(x + 1, level.width - 1), y)];
        const float4 below = level.color[at(level, x, min(y + 1, level.height - 1))];
        if (right.w > 0.5f) value.x = fabsf(lumaOf(right) - lumaOf(here));
        if (below.w > 0.5f) value.y = fabsf(lumaOf(below) - lumaOf(here));
    }
    level.texture[at(level, x, y)] = value;
}

__global__ void reduceKernel(LevelView fine, LevelView coarse) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= coarse.width || y >= coarse.height) return;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    float2 texture = make_float2(0.0f, 0.0f);
    float count = 0.0f;
    bool known = true;
    for (int i = 0; i < 4; ++i) {
        const int fx = 2 * x + (i & 1), fy = 2 * y + (i >> 1);
        if (fx >= fine.width || fy >= fine.height) continue;
        const float4 c = fine.color[at(fine, fx, fy)];
        if (c.w < 0.5f) known = false;
        sum.x += c.x; sum.y += c.y; sum.z += c.z;
        const float2 t = fine.texture[at(fine, fx, fy)];
        texture.x += t.x; texture.y += t.y;
        count += 1.0f;
    }
    coarse.texture[at(coarse, x, y)] = make_float2(texture.x / count, texture.y / count);
    coarse.color[at(coarse, x, y)] = make_float4(sum.x / count, sum.y / count, sum.z / count, known ? 1.0f : 0.0f);
}

__global__ void classifyKernel(LevelView level) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    bool touchesHole = false, outside = false;
    for (int j = -PATCH; j <= PATCH; ++j) {
        for (int i = -PATCH; i <= PATCH; ++i) {
            const int px = x + i, py = y + j;
            if (px < 0 || py < 0 || px >= level.width || py >= level.height) { outside = true; continue; }
            if (level.color[at(level, px, py)].w < 0.5f) touchesHole = true;
        }
    }
    const size_t index = at(level, x, y);
    level.source[index] = !touchesHole && !outside ? 1 : 0;
    level.wanted[index] = touchesHole ? 1 : 0;
    level.confidence[index] = level.color[index].w > 0.5f ? 0.0f : 1.0e6f;    // şimdilik uzaklık
}

// Sınırdan uzaklık (dama sırasıyla yerinde gevşetme).
__global__ void distanceKernel(LevelView level, int parity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height || ((x + y) & 1) != parity) return;
    const size_t index = at(level, x, y);
    float best = level.confidence[index];
    if (best <= 0.0f) return;
    if (x > 0) best = fminf(best, level.confidence[index - 1] + 1.0f);
    if (x < level.width - 1) best = fminf(best, level.confidence[index + 1] + 1.0f);
    if (y > 0) best = fminf(best, level.confidence[index - level.width] + 1.0f);
    if (y < level.height - 1) best = fminf(best, level.confidence[index + level.width] + 1.0f);
    level.confidence[index] = best;
}

// Uzaklık → güven. reach'ten uzaktaki pikseller henüz örülmemiştir (güven 0); normal kullanımda reach sonsuzdur.
__global__ void confidenceKernel(LevelView level, const float* distance, float reach) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    const size_t index = at(level, x, y);
    const float value = distance[index];
    level.confidence[index] = value > reach ? 0.0f : powf(CONFIDENCE_BASE, -fminf(value, static_cast<float>(CONFIDENCE_STEPS)));
}

// Hedef yama (p) ile kaynak yama (q) arasındaki ağırlıklı ortalama kare fark; limit aşılınca bırakılır.
__device__ float patchDistance(const LevelView& level, int px, int py, int qx, int qy, float limit) {
    float sum = 0.0f, weight = 0.0f, total = 0.0f;
    for (int j = -PATCH; j <= PATCH; ++j) {
        const int ty = py + j;
        if (ty < 0 || ty >= level.height) continue;
        for (int i = -PATCH; i <= PATCH; ++i) {
            const int tx = px + i;
            if (tx < 0 || tx >= level.width) continue;
            total += level.confidence[at(level, tx, ty)];
        }
    }
    if (total <= 0.0f) return 1.0e9f;
    const float stop = limit * total;
    for (int j = -PATCH; j <= PATCH; ++j) {
        const int ty = py + j;
        if (ty < 0 || ty >= level.height) continue;
        for (int i = -PATCH; i <= PATCH; ++i) {
            const int tx = px + i;
            if (tx < 0 || tx >= level.width) continue;
            const size_t t = at(level, tx, ty);
            const float4 a = level.color[t], b = level.color[at(level, qx + i, qy + j)];
            const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
            const float2 s = level.texture[t], q = level.texture[at(level, qx + i, qy + j)];
            const float tu = s.x - q.x, tv = s.y - q.y;
            weight = level.confidence[t];
            if (weight <= 0.0f) continue;
            sum += weight * (dx * dx + dy * dy + dz * dz + TEXTURE_WEIGHT * (tu * tu + tv * tv));
        }
        if (sum >= stop) return 1.0e9f;
    }
    return sum / total;
}

__device__ bool isSource(const LevelView& level, int x, int y) {
    return x >= 0 && y >= 0 && x < level.width && y < level.height && level.source[at(level, x, y)] != 0;
}

// coarse == nullptr: rastgele başlangıç; değilse kaba düzeyin eşlemesi büyütülür.
__global__ void initializeKernel(LevelView level, short2* matches, const short2* coarse, int coarseWidth, const int* sources,
                                 int sourceCount, unsigned seed) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    const size_t index = at(level, x, y);
    if (level.wanted[index] == 0) return;
    if (coarse != nullptr) {
        const short2 parent = coarse[x / 2 + static_cast<size_t>(y / 2) * coarseWidth];
        const int qx = 2 * parent.x + (x & 1), qy = 2 * parent.y + (y & 1);
        if (parent.x >= 0 && isSource(level, qx, qy)) {
            matches[index] = make_short2(static_cast<short>(qx), static_cast<short>(qy));
            return;
        }
    }
    const int pick = sources[hashOf(x, y, seed) % static_cast<unsigned>(sourceCount)];
    matches[index] = make_short2(static_cast<short>(pick % level.width), static_cast<short>(pick / level.width));
}

__global__ void measureKernel(LevelView level, const short2* matches, float* distances) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    const size_t index = at(level, x, y);
    distances[index] = level.wanted[index] ? patchDistance(level, x, y, matches[index].x, matches[index].y, 1.0e9f) : 0.0f;
}

// Komşuların eşlemesi yayılır, sonra bulunan yerin çevresinde giderek daralan rastgele arama yapılır.
__global__ void searchKernel(LevelView level, const short2* in, const float* inDistance, short2* out, float* outDistance, int step,
                             float radius, const int* sources, int sourceCount, unsigned seed) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    const size_t index = at(level, x, y);
    if (level.wanted[index] == 0) return;
    int2 best = make_int2(in[index].x, in[index].y);
    float bestDistance = inDistance[index];
    const auto consider = [&](int qx, int qy) {
        if ((qx == best.x && qy == best.y) || !isSource(level, qx, qy)) return;
        const float distance = patchDistance(level, x, y, qx, qy, bestDistance);
        if (distance < bestDistance) {
            bestDistance = distance;
            best = make_int2(qx, qy);
        }
    };
    const int offsets[4][2] = {{-step, 0}, {step, 0}, {0, -step}, {0, step}};
    for (const auto& offset : offsets) {
        const int nx = x + offset[0], ny = y + offset[1];
        if (nx < 0 || ny < 0 || nx >= level.width || ny >= level.height || level.wanted[at(level, nx, ny)] == 0) continue;
        const short2 match = in[at(level, nx, ny)];
        consider(match.x - offset[0], match.y - offset[1]);
    }
    if (radius > 64.0f) {
        const int pick = sources[hashOf(x, y, seed ^ 0x9E3779B9u) % static_cast<unsigned>(sourceCount)];
        consider(pick % level.width, pick / level.width);
    }
    int trial = 0;
    for (float r = radius; r >= 1.0f && trial < 12; r *= 0.5f, ++trial) {
        const unsigned h = hashOf(x, y, seed + 7919u * trial);
        consider(best.x + static_cast<int>(roundf(((h & 0xFFFF) / 65535.0f * 2.0f - 1.0f) * r)),
                 best.y + static_cast<int>(roundf(((h >> 16) / 65535.0f * 2.0f - 1.0f) * r)));
    }
    out[index] = make_short2(static_cast<short>(best.x), static_cast<short>(best.y));
    outDistance[index] = bestDistance;
}

// Doldurulan pikselin yeni rengi: onu kapsayan bütün yamaların önerisi, benzerlikleriyle ağırlıklı.
__global__ void voteKernel(LevelView level, const short2* matches, const float* distances, float4* out, float2* outTexture, float inverseSigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    const size_t index = at(level, x, y);
    const float4 current = level.color[index];
    out[index] = current;
    outTexture[index] = level.texture[index];
    if (current.w > 0.5f) return;
    float nearest = 1.0e9f;
    for (int j = -PATCH; j <= PATCH; ++j) {
        for (int i = -PATCH; i <= PATCH; ++i) {
            const int nx = x + i, ny = y + j;
            if (nx < 0 || ny < 0 || nx >= level.width || ny >= level.height) continue;
            nearest = fminf(nearest, distances[at(level, nx, ny)]);
        }
    }
    float2 texture = make_float2(0.0f, 0.0f);
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    float total = 0.0f;
    for (int j = -PATCH; j <= PATCH; ++j) {
        for (int i = -PATCH; i <= PATCH; ++i) {
            const int nx = x + i, ny = y + j;
            if (nx < 0 || ny < 0 || nx >= level.width || ny >= level.height) continue;
            const size_t n = at(level, nx, ny);
            const float weight = expf(-(distances[n] - nearest) * inverseSigma) * level.confidence[n];
            if (weight <= 0.0f) continue;
            const size_t s = at(level, matches[n].x - i, matches[n].y - j);
            const float4 c = level.color[s];
            texture.x += level.texture[s].x * weight; texture.y += level.texture[s].y * weight;
            sum.x += c.x * weight; sum.y += c.y * weight; sum.z += c.z * weight;
            total += weight;
        }
    }
    if (total <= 0.0f) return;
    out[index] = make_float4(sum.x / total, sum.y / total, sum.z / total, 0.0f);
    outTexture[index] = make_float2(texture.x / total, texture.y / total);
}

__global__ void commitKernel(LevelView level, const float4* values, const float2* textures) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    const size_t index = at(level, x, y);
    if (level.color[index].w > 0.5f) return;
    level.color[index] = values[index];
    level.texture[index] = textures[index];
}

// Sınırın bilinen yanında dolgunun önerdiği renk ile gerçek renk arasındaki fark.
__global__ void seamKernel(LevelView level, const short2* matches, float4* field) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    const size_t index = at(level, x, y);
    const float4 c = level.color[index];
    float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (c.w > 0.5f && level.wanted[index]) {
        const float4 s = level.color[at(level, matches[index].x, matches[index].y)];
        value = make_float4(c.x - s.x, c.y - s.y, c.z - s.z, 1.0f);
    }
    field[index] = value;
}

__global__ void adaptKernel(LevelView level, const float4* field, float strength) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.width || y >= level.height) return;
    const size_t index = at(level, x, y);
    float4 c = level.color[index];
    if (c.w > 0.5f) return;
    const float4 f = field[index];
    c.x += f.x * strength; c.y += f.y * strength; c.z += f.z * strength;
    level.color[index] = c;
}

__global__ void writeKernel(LevelView level, int factor, const unsigned char* hole, const unsigned char* selection,
                            const unsigned char* base, unsigned char* target, int width, int height, int left, int top,
                            int regionWidth, int regionHeight, float opacity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= regionWidth || y >= regionHeight) return;
    float amount = hole[x + static_cast<size_t>(y) * regionWidth] / 255.0f * opacity;
    const size_t index = left + x + static_cast<size_t>(height - 1 - (top + y)) * width;
    if (selection != nullptr) amount *= selection[index] / 255.0f;
    if (amount <= 0.0f) return;
    float color[3];
    if (factor == 1) {
        const float4 c = level.color[at(level, x, y)];
        color[0] = c.x; color[1] = c.y; color[2] = c.z;
    } else {
        const float fx = (x + 0.5f) / factor - 0.5f, fy = (y + 0.5f) / factor - 0.5f;
        const int cx = static_cast<int>(floorf(fx)), cy = static_cast<int>(floorf(fy));
        float3 sum = make_float3(0.0f, 0.0f, 0.0f);
        for (int i = 0; i < 4; ++i) {
            const float weight = ((i & 1) ? fx - cx : 1.0f - fx + cx) * ((i >> 1) ? fy - cy : 1.0f - fy + cy);
            const float4 c = level.color[at(level, min(max(cx + (i & 1), 0), level.width - 1), min(max(cy + (i >> 1), 0), level.height - 1))];
            sum.x += c.x * weight; sum.y += c.y * weight; sum.z += c.z * weight;
        }
        color[0] = sum.x; color[1] = sum.y; color[2] = sum.z;
    }
    for (float& value : color) value = fminf(fmaxf(value, 0.0f), 1.0f);
    PaintMath::paintOver(base + 4 * index, target + 4 * index, color, amount);
}

// Alanı yatay ve düşey en büyük değerle genişletir (kare pencere).
void dilate(std::vector<unsigned char>& mask, int width, int height, int radius) {
    if (radius <= 0) return;
    std::vector<unsigned char> row(mask.size(), 0);
    for (int y = 0; y < height; ++y) {
        const unsigned char* in = mask.data() + static_cast<std::size_t>(y) * width;
        unsigned char* out = row.data() + static_cast<std::size_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            if (in[x] == 0) continue;
            for (int k = std::max(x - radius, 0); k <= std::min(x + radius, width - 1); ++k) out[k] = std::max(out[k], in[x]);
        }
    }
    std::fill(mask.begin(), mask.end(), static_cast<unsigned char>(0));
    for (int y = 0; y < height; ++y) {
        const unsigned char* in = row.data() + static_cast<std::size_t>(y) * width;
        for (int k = std::max(y - radius, 0); k <= std::min(y + radius, height - 1); ++k) {
            unsigned char* out = mask.data() + static_cast<std::size_t>(k) * width;
            for (int x = 0; x < width; ++x) out[x] = std::max(out[x], in[x]);
        }
    }
}

// Alanın sınırlayan kutusu, y aşağı.
RoiRect boundsOf(const std::vector<unsigned char>& mask, int width, int height) {
    int x0 = width, y0 = height, x1 = -1, y1 = -1;
    for (int row = 0; row < height; ++row) {
        const unsigned char* line = mask.data() + static_cast<std::size_t>(row) * width;
        int first = 0, last = width - 1;
        while (first < width && line[first] == 0) ++first;
        if (first == width) continue;
        while (line[last] == 0) --last;
        const int y = height - 1 - row;
        x0 = std::min(x0, first);
        x1 = std::max(x1, last);
        y0 = std::min(y0, y);
        y1 = std::max(y1, y);
    }
    return x1 < 0 ? RoiRect{} : RoiRect{x0, y0, x1 - x0 + 1, y1 - y0 + 1};
}

void classify(Level& level, CudaBuffer<float>& distance) {
    const LevelView view = level.view();
    classifyKernel<<<gridOf(level.width, level.height), BLOCK>>>(view);
    const int sweeps = std::min(level.width, level.height) <= 128 ? level.width + level.height : 2 * CONFIDENCE_STEPS;
    for (int i = 0; i < sweeps; ++i) distanceKernel<<<gridOf(level.width, level.height), BLOCK>>>(view, i & 1);
    distance.resizeDiscard(level.confidence.size());    // sınırdan uzaklık; dıştan içe örmede kullanılır
    distance.copyFromDevice(level.confidence);
    confidenceKernel<<<gridOf(level.width, level.height), BLOCK>>>(view, distance.data(), 1.0e9f);

    std::vector<unsigned char> valid(level.source.size());
    level.source.copyToHost(valid.data(), valid.size());
    std::vector<int> list;
    for (std::size_t i = 0; i < valid.size(); ++i) {
        if (valid[i]) list.push_back(static_cast<int>(i));
    }
    level.sourceCount = static_cast<int>(list.size());
    if (!list.empty()) {
        level.sources.resizeDiscard(list.size());
        level.sources.copyFromHost(list.data(), list.size());
    }
}

// Benzerlik ölçeği: eşleme uzaklıklarının 75. yüzdeliği.
float distanceScale(const CudaBuffer<float>& distances, const CudaBuffer<unsigned char>& wanted) {
    std::vector<float> values(distances.size());
    std::vector<unsigned char> used(wanted.size());
    distances.copyToHost(values.data(), values.size());
    wanted.copyToHost(used.data(), used.size());
    std::size_t count = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (used[i] && values[i] < 1.0e8f) values[count++] = values[i];    // henüz örülmemiş yerin uzaklığı yoktur
    }
    if (count == 0) return 1.0e-4f;
    const std::size_t rank = count * 3 / 4;
    std::nth_element(values.begin(), values.begin() + rank, values.begin() + count);
    return std::max(values[rank], 1.0e-5f);
}

} // namespace

bool ContentFill::apply(const unsigned char* image, const unsigned char* hole, const unsigned char* selection, const unsigned char* base,
                        unsigned char* target, int width, int height, float opacity, const ContentFillSettings& settings) {
    written = {};
    if (image == nullptr || hole == nullptr || base == nullptr || target == nullptr || width <= 0 || height <= 0) return false;

    std::vector<unsigned char> mask(static_cast<std::size_t>(width) * height);
    throwIfFailed(cudaMemcpy(mask.data(), hole, mask.size(), cudaMemcpyDeviceToHost), "ContentFill maske");
    const RoiRect area = boundsOf(mask, width, height);
    if (area.empty()) return false;
    const int expand = std::clamp(settings.expand, 0, 64);
    const int context = std::max(MIN_CONTEXT, static_cast<int>(std::max(area.width, area.height) * std::clamp(settings.reach, 0.25f, 8.0f))) + expand;
    const RoiRect region = RoiRect{area.x - context, area.y - context, area.width + 2 * context, area.height + 2 * context}.clampTo(width, height);

    std::vector<unsigned char> local(static_cast<std::size_t>(region.width) * region.height);
    for (int y = 0; y < region.height; ++y) {
        const unsigned char* line = mask.data() + static_cast<std::size_t>(height - 1 - (region.y + y)) * width + region.x;
        std::copy(line, line + region.width, local.begin() + static_cast<std::size_t>(y) * region.width);
    }
    dilate(local, region.width, region.height, expand);
    CudaBuffer<unsigned char> localHole(local.size());
    localHole.copyFromHost(local.data(), local.size());

    int factor = 1;
    while (region.area() / (static_cast<long long>(factor) * factor) > MAX_REGION_PIXELS) ++factor;

    // Çözünürlük piramidi: 0 en ince.
    std::vector<Level> levels(1);
    levels[0].resize((region.width + factor - 1) / factor, (region.height + factor - 1) / factor);
    loadKernel<<<gridOf(levels[0].width, levels[0].height), BLOCK>>>(image, localHole.data(), width, height, region.x, region.y,
                                                                    region.width, region.height, factor, levels[0].view());
    textureKernel<<<gridOf(levels[0].width, levels[0].height), BLOCK>>>(levels[0].view());
    CudaBuffer<float> holeDistance;
    classify(levels[0], holeDistance);
    if (levels[0].sourceCount == 0) return false;
    while (std::min(levels.back().width, levels.back().height) / 2 >= MIN_LEVEL_SIDE) {
        Level next;
        next.resize((levels.back().width + 1) / 2, (levels.back().height + 1) / 2);
        reduceKernel<<<gridOf(next.width, next.height), BLOCK>>>(levels.back().view(), next.view());
        CudaBuffer<float> nextDistance;
        classify(next, nextDistance);
        if (next.sourceCount < MIN_SOURCES) break;
        holeDistance = std::move(nextDistance);
        levels.push_back(std::move(next));
    }

    CudaBuffer<short2> matches, coarseMatches;
    CudaBuffer<float> distances;
    int coarseWidth = 0;
    std::uint32_t random = settings.seed * 2654435761u + 1u;
    for (int index = static_cast<int>(levels.size()) - 1; index >= 0; --index) {
        Level& level = levels[index];
        const LevelView view = level.view();
        const dim3 grid = gridOf(level.width, level.height);
        const std::size_t count = static_cast<std::size_t>(level.width) * level.height;
        matches.resizeDiscard(count);
        CudaBuffer<short2> nextMatches(count);
        distances.resizeDiscard(count);
        CudaBuffer<float> nextDistances(count);
        CudaBuffer<float> votes(count * 4), textureVotes(count * 2);
        float4* voted = reinterpret_cast<float4*>(votes.data());
        float2* votedTexture = reinterpret_cast<float2*>(textureVotes.data());
        cudaMemset(matches.data(), 0xFF, matches.sizeBytes());
        distances.zero();
        nextDistances.zero();

        const bool coarsest = index == static_cast<int>(levels.size()) - 1;
        const bool wide = count <= static_cast<std::size_t>(WIDE_SEARCH_PIXELS);
        initializeKernel<<<grid, BLOCK>>>(view, matches.data(), coarsest ? nullptr : coarseMatches.data(), coarseWidth, level.sources.data(),
                                          level.sourceCount, random++);
        if (!coarsest) {    // ilk renk: büyütülmüş eşlemenin oyu
            voteKernel<<<grid, BLOCK>>>(view, matches.data(), distances.data(), voted, votedTexture, 0.0f);
            commitKernel<<<grid, BLOCK>>>(view, voted, votedTexture);
        }

        const int rounds = coarsest ? 16 : wide ? 6 : 2;
        const int searches = wide ? 4 : 2;
        const float radius = wide ? static_cast<float>(std::max(level.width, level.height)) : 4.0f;

        // En kaba düzey dıştan içe, halka halka örülür: her halka yalnızca bilinen ve örülmüş piksellere bakar.
        // Alanı düz bir renkle başlatmak eşlemeyi görüntünün düz yerlerine çekerdi.
        int rings = 0;
        if (coarsest) {
            std::vector<float> distance(holeDistance.size());
            holeDistance.copyToHost(distance.data(), distance.size());
            for (const float value : distance) rings = std::max(rings, static_cast<int>(value));
            rings = std::min(rings, 4 * MIN_LEVEL_SIDE);
        }
        for (int round = -rings; round < rounds; ++round) {
            if (coarsest && round <= 0) {
                confidenceKernel<<<grid, BLOCK>>>(view, holeDistance.data(), round < 0 ? static_cast<float>(round + rings) : 1.0e9f);
            }
            cudaMemcpy(nextMatches.data(), matches.data(), matches.sizeBytes(), cudaMemcpyDeviceToDevice);
            measureKernel<<<grid, BLOCK>>>(view, matches.data(), distances.data());
            for (int search = 0; search < searches; ++search) {
                const int step = wide ? 8 >> search : 2 >> search;
                searchKernel<<<grid, BLOCK>>>(view, matches.data(), distances.data(), nextMatches.data(), nextDistances.data(), step, radius,
                                              level.sources.data(), level.sourceCount, random++);
                std::swap(matches, nextMatches);
                std::swap(distances, nextDistances);
            }
            // İnce düzeyin son oyu dardır: dokular ortalanıp bulanıklaşmasın.
            const bool last = index == 0 && round == rounds - 1;
            const float scale = distanceScale(distances, level.wanted);
            voteKernel<<<grid, BLOCK>>>(view, matches.data(), distances.data(), voted, votedTexture, (last ? 8.0f : 0.5f) / scale);
            commitKernel<<<grid, BLOCK>>>(view, voted, votedTexture);
        }
        throwIfFailed(cudaDeviceSynchronize(), "ContentFill");
        if (index > 0) {
            std::swap(coarseMatches, matches);
            coarseWidth = level.width;
        }
    }

    Level& finest = levels[0];
    const float adaptation = std::clamp(settings.colorAdaptation, 0.0f, 1.0f);
    if (adaptation > 0.0f) {
        CudaBuffer<float> field(finest.color.size());
        float4* values = reinterpret_cast<float4*>(field.data());
        seamKernel<<<gridOf(finest.width, finest.height), BLOCK>>>(finest.view(), matches.data(), values);
        solver.solve(field.data(), finest.width, finest.height);
        adaptKernel<<<gridOf(finest.width, finest.height), BLOCK>>>(finest.view(), values, adaptation);
        throwIfFailed(cudaDeviceSynchronize(), "ContentFill renk");
    }
    writeKernel<<<gridOf(region.width, region.height), BLOCK>>>(finest.view(), factor, localHole.data(), selection, base, target, width, height,
                                                               region.x, region.y, region.width, region.height, std::clamp(opacity, 0.0f, 1.0f));
    throwIfFailed(cudaDeviceSynchronize(), "ContentFill yazma");
    solver.release();
    written = RoiRect{area.x - expand, area.y - expand, area.width + 2 * expand, area.height + 2 * expand}.clampTo(width, height);
    return true;
}

} // namespace Kutil
