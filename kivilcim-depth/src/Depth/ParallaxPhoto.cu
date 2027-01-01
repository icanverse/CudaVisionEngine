#include "Depth/ParallaxPhoto.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <string>

namespace Kdepth {

namespace {

constexpr int BLOCK = 16;
constexpr int MAP_SIDE = 1024;          // derinlik ve levhanın uzun kenarı
constexpr int STEPS = 48;
constexpr float PIVOT = 0.35f;          // kayarken yerinde duran derinlik
constexpr float FAR_SHARE = 0.25f;      // en uzağın büyümesi, yakınınkine göre
constexpr float EDGE = 0.07f;           // komşu hücreler arasında bu kadar derinlik farkı nesne kenarıdır
constexpr float SMOOTH = 0.06f;         // bu kadar derinlik farkı aynı yüzey sayılır
constexpr int REACH = 56;               // nesnenin kenarından içeri doldurulan hücre (en büyük kaymadan geniş)
constexpr int SKIP = 3;                 // kenardaki karışık renkli hücreler örnek alınmaz

struct Scene {
    const float* color;
    const float* over;
    const float* front;
    const float* plate;
    const float* plateDepth;
    int width, height, mapWidth, mapHeight;
};

struct View {
    float x, y, zoom, base;
};

__device__ inline float sampleMap(const float* map, int width, int height, float u, float v) {
    const float x = fminf(fmaxf(u * width - 0.5f, 0.0f), width - 1.0f), y = fminf(fmaxf(v * height - 0.5f, 0.0f), height - 1.0f);
    const int ix = min(static_cast<int>(x), width - 2), iy = min(static_cast<int>(y), height - 2);
    const float fx = x - ix, fy = y - iy;
    const float* p = map + static_cast<size_t>(iy) * width + ix;
    return (p[0] * (1.0f - fx) + p[1] * fx) * (1.0f - fy) + (p[width] * (1.0f - fx) + p[width + 1] * fx) * fy;
}

__device__ inline float4 sampleColor(const float* image, int width, int height, float u, float v) {
    const float x = fminf(fmaxf(u * width - 0.5f, 0.0f), width - 1.0f), y = fminf(fmaxf(v * height - 0.5f, 0.0f), height - 1.0f);
    const int ix = min(static_cast<int>(x), width - 2), iy = min(static_cast<int>(y), height - 2);
    const float fx = x - ix, fy = y - iy;
    const float* p = image + (static_cast<size_t>(iy) * width + ix) * 4;
    const float* q = p + static_cast<size_t>(width) * 4;
    float r[4];
    for (int c = 0; c < 4; ++c) r[c] = (p[c] * (1.0f - fx) + p[c + 4] * fx) * (1.0f - fy) + (q[c] * (1.0f - fx) + q[c + 4] * fx) * fy;
    return make_float4(r[0], r[1], r[2], r[3]);
}

// Ekran noktası, d derinliğindeki düzlemde görüntünün neresine düşer (normalize).
__device__ inline float2 sourceAt(const Scene& scene, const View& view, float px, float py, float d) {
    const float scale = view.base * (1.0f + view.zoom * (FAR_SHARE + (1.0f - FAR_SHARE) * d));
    const float side = static_cast<float>(max(scene.width, scene.height));
    return make_float2((px - view.x * (d - PIVOT)) / scale * side / scene.width + 0.5f, (py - view.y * (d - PIVOT)) / scale * side / scene.height + 0.5f);
}

// Yakından uzağa ilk yüzey. gap: bulunan yerde yüzey kopuyorsa kopmanın derinliği (ışın nesnenin arkasına geçer).
__device__ inline float march(const Scene& scene, const View& view, const float* map, float px, float py, float from, float& gap) {
    const float step = 1.0f / STEPS;
    float above = from;
    for (float d = from; d > -step; d -= step) {
        const float level = fmaxf(d, 0.0f);
        const float2 p = sourceAt(scene, view, px, py, level);
        if (sampleMap(map, scene.mapWidth, scene.mapHeight, p.x, p.y) >= level) {
            float high = above, low = level;        // yüzey low ile high arasında
            for (int i = 0; i < 6; ++i) {
                const float middle = 0.5f * (high + low);
                const float2 m = sourceAt(scene, view, px, py, middle);
                (sampleMap(map, scene.mapWidth, scene.mapHeight, m.x, m.y) >= middle ? low : high) = middle;
            }
            const float2 q = sourceAt(scene, view, px, py, low);
            gap = sampleMap(map, scene.mapWidth, scene.mapHeight, q.x, q.y) - low;
            return low;
        }
        above = level;
    }
    gap = 0.0f;
    return 0.0f;
}

__global__ void parallaxKernel(Scene scene, View view, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= scene.width || y >= scene.height) return;
    const float side = static_cast<float>(max(scene.width, scene.height));
    const float px = (x + 0.5f - scene.width * 0.5f) / side, py = (y + 0.5f - scene.height * 0.5f) / side;
    float gap = 0.0f;
    const float d = march(scene, view, scene.front, px, py, 1.0f, gap);
    const float2 p = sourceAt(scene, view, px, py, d);
    float4 value = sampleColor(scene.color, scene.width, scene.height, p.x, p.y);
    if (gap > EDGE * 0.5f) {        // nesnenin arkası: levha
        float ignored = 0.0f;
        const float behind = march(scene, view, scene.plateDepth, px, py, d, ignored);
        const float2 q = sourceAt(scene, view, px, py, behind);
        const float4 filled = sampleColor(scene.plate, scene.mapWidth, scene.mapHeight, q.x, q.y);
        const float share = fminf((gap - EDGE * 0.5f) / (EDGE * 0.5f), 1.0f);
        value = make_float4(value.x + (filled.x - value.x) * share, value.y + (filled.y - value.y) * share,
                            value.z + (filled.z - value.z) * share, value.w + (filled.w - value.w) * share);
    }
    const size_t i = (static_cast<size_t>(y) * scene.width + x) * 4;
    if (scene.over != nullptr) {
        const float* o = scene.over + i;
        const float a = o[3], alpha = a + value.w * (1.0f - a);
        const float scale = alpha > 1e-5f ? 1.0f / alpha : 0.0f;
        value.x = (o[0] * a + value.x * value.w * (1.0f - a)) * scale;
        value.y = (o[1] * a + value.y * value.w * (1.0f - a)) * scale;
        value.z = (o[2] * a + value.z * value.w * (1.0f - a)) * scale;
        value.w = alpha;
    }
    out[i] = value.x;
    out[i + 1] = value.y;
    out[i + 2] = value.z;
    out[i + 3] = value.w;
}

float bilinear(const std::vector<float>& values, int width, int height, float x, float y) {
    x = std::clamp(x, 0.0f, width - 1.0f);
    y = std::clamp(y, 0.0f, height - 1.0f);
    const int ix = std::min(static_cast<int>(x), std::max(width - 2, 0)), iy = std::min(static_cast<int>(y), std::max(height - 2, 0));
    const int jx = std::min(ix + 1, width - 1), jy = std::min(iy + 1, height - 1);
    const float fx = x - ix, fy = y - iy;
    const auto at = [&](int cx, int cy) { return values[static_cast<std::size_t>(cy) * width + cx]; };
    return (at(ix, iy) * (1 - fx) + at(jx, iy) * fx) * (1 - fy) + (at(ix, jy) * (1 - fx) + at(jx, jy) * fx) * fy;
}

} // namespace

void ParallaxPhoto::release() {
    width = height = 0;
    for (auto* buffer : {&color, &over, &frame, &front, &plate, &plateDepth}) buffer->reset();
}

void ParallaxPhoto::prepare(const std::vector<float>& rgba, int imageWidth, int imageHeight, const DepthMap& depth, const std::vector<float>& overlay) {
    release();
    const std::size_t pixels = static_cast<std::size_t>(std::max(imageWidth, 0)) * std::max(imageHeight, 0);
    if (imageWidth < 8 || imageHeight < 8 || rgba.size() != pixels * 4 || depth.empty()) throw std::runtime_error("hareketli fotoğraf: görüntü ya da derinlik yok");

    const float scale = std::min(1.0f, static_cast<float>(MAP_SIDE) / std::max(imageWidth, imageHeight));
    mapWidth = std::max(4, static_cast<int>(std::lround(imageWidth * scale)));
    mapHeight = std::max(4, static_cast<int>(std::lround(imageHeight * scale)));
    const std::size_t cells = static_cast<std::size_t>(mapWidth) * mapHeight;

    std::vector<float> source, map(cells);
    depth.download(source);
    for (int y = 0; y < mapHeight; ++y) {
        for (int x = 0; x < mapWidth; ++x) {
            map[static_cast<std::size_t>(y) * mapWidth + x] = std::clamp(bilinear(source, depth.getWidth(), depth.getHeight(),
                (x + 0.5f) * depth.getWidth() / mapWidth - 0.5f, (y + 0.5f) * depth.getHeight() / mapHeight - 0.5f), 0.0f, 1.0f);
        }
    }
    // Yumuşak geçen nesne kenarı basamağa çevrilir: her hücre çevresindeki en yakın ve en uzak değerden kendine yakın olanı alır.
    std::vector<float> next(cells);
    for (int pass = 0; pass < 3; ++pass) {
        for (int y = 0; y < mapHeight; ++y) {
            for (int x = 0; x < mapWidth; ++x) {
                float low = 1.0f, high = 0.0f;
                for (int j = std::max(y - 2, 0); j <= std::min(y + 2, mapHeight - 1); ++j) {
                    const float* row = map.data() + static_cast<std::size_t>(j) * mapWidth;
                    for (int i = std::max(x - 2, 0); i <= std::min(x + 2, mapWidth - 1); ++i) {
                        low = std::min(low, row[i]);
                        high = std::max(high, row[i]);
                    }
                }
                const std::size_t c = static_cast<std::size_t>(y) * mapWidth + x;
                next[c] = high - low < EDGE ? map[c] : map[c] - low < high - map[c] ? low : high;
            }
        }
        map.swap(next);
    }
    // Nesnenin içindeki pürüz düz çizgileri dalgalandırır: kenarları aşmadan yumuşatılır.
    for (int spacing = 1; spacing <= 32; spacing *= 2) {
        for (int y = 0; y < mapHeight; ++y) {
            for (int x = 0; x < mapWidth; ++x) {
                const float center = map[static_cast<std::size_t>(y) * mapWidth + x];
                float sum = 0.0f, total = 0.0f;
                for (int j = -2; j <= 2; ++j) {
                    const float* row = map.data() + static_cast<std::size_t>(std::clamp(y + j * spacing, 0, mapHeight - 1)) * mapWidth;
                    for (int i = -2; i <= 2; ++i) {
                        const float value = row[std::clamp(x + i * spacing, 0, mapWidth - 1)];
                        const float off = (value - center) / SMOOTH;
                        const float weight = 1.0f / (1.0f + off * off * off * off);
                        sum += value * weight;
                        total += weight;
                    }
                }
                next[static_cast<std::size_t>(y) * mapWidth + x] = sum / total;
            }
        }
        map.swap(next);
    }
    // Nesnenin yumuşak kenar pikselleri nesneyle birlikte gider.
    for (int y = 0; y < mapHeight; ++y) {
        for (int x = 0; x < mapWidth; ++x) {
            float high = 0.0f;
            for (int j = std::max(y - 1, 0); j <= std::min(y + 1, mapHeight - 1); ++j) {
                for (int i = std::max(x - 1, 0); i <= std::min(x + 1, mapWidth - 1); ++i) high = std::max(high, map[static_cast<std::size_t>(j) * mapWidth + i]);
            }
            next[static_cast<std::size_t>(y) * mapWidth + x] = high;
        }
    }
    map.swap(next);

    // Levha: kenarın yakın tarafından içeri REACH hücre, en yakın arka plan hücresinin aynasıyla dolar.
    struct Origin {
        int x = -1, y = -1;     // kenarın uzak tarafındaki hücre
        float limit = 0.0f;     // bu derinliğin altı arka plandır
    };
    std::vector<Origin> origins(cells);
    std::queue<int> open;
    constexpr int DX[4] = {1, -1, 0, 0}, DY[4] = {0, 0, 1, -1};
    for (int y = 0; y < mapHeight; ++y) {
        for (int x = 0; x < mapWidth; ++x) {
            const int c = y * mapWidth + x;
            float gap = EDGE;
            for (int k = 0; k < 4; ++k) {
                const int nx = x + DX[k], ny = y + DY[k];
                if (nx < 0 || ny < 0 || nx >= mapWidth || ny >= mapHeight) continue;
                const float difference = map[c] - map[static_cast<std::size_t>(ny) * mapWidth + nx];
                if (difference <= gap) continue;
                gap = difference;
                origins[c] = {nx, ny, map[c] - difference * 0.5f};
            }
            if (origins[c].x >= 0) open.push(c);
        }
    }
    while (!open.empty()) {
        const int c = open.front();
        open.pop();
        const int x = c % mapWidth, y = c / mapWidth;
        const Origin origin = origins[c];
        for (int k = 0; k < 4; ++k) {
            const int nx = x + DX[k], ny = y + DY[k];
            if (nx < 0 || ny < 0 || nx >= mapWidth || ny >= mapHeight) continue;
            const int n = ny * mapWidth + nx;
            if (origins[n].x >= 0 || map[n] <= origin.limit) continue;
            if ((nx - origin.x) * (nx - origin.x) + (ny - origin.y) * (ny - origin.y) > REACH * REACH) continue;
            origins[n] = origin;
            open.push(n);
        }
    }

    std::vector<float> small(cells * 4), behind = map;
    for (int y = 0; y < mapHeight; ++y) {       // görüntünün küçük kopyası (alan ortalaması)
        const int top = static_cast<int>(static_cast<long long>(y) * imageHeight / mapHeight), bottom = std::max(top + 1, static_cast<int>(static_cast<long long>(y + 1) * imageHeight / mapHeight));
        for (int x = 0; x < mapWidth; ++x) {
            const int left = static_cast<int>(static_cast<long long>(x) * imageWidth / mapWidth), right = std::max(left + 1, static_cast<int>(static_cast<long long>(x + 1) * imageWidth / mapWidth));
            float sum[4] = {};
            for (int j = top; j < bottom; ++j) {
                const float* p = rgba.data() + (static_cast<std::size_t>(j) * imageWidth + left) * 4;
                for (int i = left; i < right; ++i, p += 4) {
                    for (int k = 0; k < 4; ++k) sum[k] += p[k];
                }
            }
            for (int k = 0; k < 4; ++k) small[(static_cast<std::size_t>(y) * mapWidth + x) * 4 + k] = sum[k] / static_cast<float>((bottom - top) * (right - left));
        }
    }
    std::vector<float> filled = small;
    for (int y = 0; y < mapHeight; ++y) {
        for (int x = 0; x < mapWidth; ++x) {
            const std::size_t c = static_cast<std::size_t>(y) * mapWidth + x;
            const Origin& origin = origins[c];
            if (origin.x < 0) continue;
            const float dx = static_cast<float>(origin.x - x), dy = static_cast<float>(origin.y - y);
            const float length = std::max(std::hypot(dx, dy), 1.0f);
            const auto usable = [&](int px, int py) {
                if (px < 0 || py < 0 || px >= mapWidth || py >= mapHeight) return false;
                const std::size_t k = static_cast<std::size_t>(py) * mapWidth + px;
                return origins[k].x < 0 && map[k] <= origin.limit;
            };
            // Ayna; orası başka nesneyse kenara doğru yaklaşılır.
            int sx = origin.x, sy = origin.y;
            for (float reach = 1.0f; reach >= 0.0f; reach -= 0.25f) {
                const int px = static_cast<int>(std::lround(origin.x + dx * reach + dx / length * SKIP));
                const int py = static_cast<int>(std::lround(origin.y + dy * reach + dy / length * SKIP));
                if (!usable(px, py)) continue;
                sx = px;
                sy = py;
                break;
            }
            const std::size_t from = static_cast<std::size_t>(sy) * mapWidth + sx;
            for (int k = 0; k < 4; ++k) filled[c * 4 + k] = small[from * 4 + k];
            behind[c] = std::min(map[from], origin.limit);
        }
    }
    // Aynanın dikişleri yumuşar (yalnız doldurulan yerde).
    for (int pass = 0; pass < 6; ++pass) {
        const std::vector<float> before = filled, depthBefore = behind;
        for (int y = 1; y + 1 < mapHeight; ++y) {
            for (int x = 1; x + 1 < mapWidth; ++x) {
                const std::size_t c = static_cast<std::size_t>(y) * mapWidth + x;
                if (origins[c].x < 0) continue;
                float sum[4] = {}, level = 0.0f, total = 0.0f;
                for (int j = -1; j <= 1; ++j) {
                    for (int i = -1; i <= 1; ++i) {
                        const std::size_t n = c + j * mapWidth + i;
                        if (depthBefore[n] > origins[c].limit) continue;       // nesnenin kendisi karışmaz
                        for (int k = 0; k < 4; ++k) sum[k] += before[n * 4 + k];
                        level += depthBefore[n];
                        total += 1.0f;
                    }
                }
                if (total <= 0.0f) continue;
                for (int k = 0; k < 4; ++k) filled[c * 4 + k] = sum[k] / total;
                behind[c] = level / total;
            }
        }
    }

    const auto upload = [](Kivilcim::Core::Cuda::CudaBuffer<float>& buffer, const std::vector<float>& values) {
        buffer.resizeDiscard(values.size());
        buffer.copyFromHost(values.data(), values.size());
    };
    upload(color, rgba);
    upload(front, map);
    upload(plate, filled);
    upload(plateDepth, behind);
    if (overlay.size() == rgba.size()) upload(over, overlay);
    frame.resizeDiscard(pixels * 4);
    width = imageWidth;
    height = imageHeight;
}

const float* ParallaxPhoto::render(const ParallaxCamera& camera) {
    if (!isReady()) throw std::runtime_error("hareketli fotoğraf hazır değil");
    const float half = 0.5f * std::min(width, height) / static_cast<float>(std::max(width, height));
    const float hidden = std::min(std::max({std::fabs(camera.margin), std::fabs(camera.x), std::fabs(camera.y)}) * (1.0f - PIVOT), half * 0.5f);
    const View view{camera.x, camera.y, std::max(camera.zoom, 0.0f), half / (half - hidden)};
    const Scene scene{color.data(), over.empty() ? nullptr : over.data(), front.data(), plate.data(), plateDepth.data(), width, height, mapWidth, mapHeight};
    parallaxKernel<<<dim3((width + BLOCK - 1) / BLOCK, (height + BLOCK - 1) / BLOCK), dim3(BLOCK, BLOCK)>>>(scene, view, frame.data());
    const cudaError_t launched = cudaGetLastError();
    const cudaError_t status = launched != cudaSuccess ? launched : cudaDeviceSynchronize();
    if (status != cudaSuccess) throw std::runtime_error(std::string("hareketli fotoğraf: ") + cudaGetErrorString(status));
    return frame.data();
}

} // namespace Kdepth
