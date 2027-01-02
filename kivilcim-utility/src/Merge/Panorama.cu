#include "Merge/Panorama.h"

#include "Cuda/GpuMemory.h"
#include "Merge/FrameMap.cuh"

#include <algorithm>
#include <cmath>
#include <future>
#include <stdexcept>
#include <string>

namespace Kutil {

namespace {

constexpr int BLOCK = 16;
constexpr int COARSE_SIDE = 96;
constexpr int FOCAL_SIDE = 320;
constexpr int CANDIDATES = 5;
constexpr float OVERLAP = 0.14f;            // karelerin en az bu kadarı ortak olmalı
constexpr float RELIABLE = 0.35f;           // çevreye göre parlaklıkta benzerlik eşiği
constexpr float FOCALS[] = {0.55f, 0.65f, 0.75f, 0.85f, 1.0f, 1.2f, 1.5f, 2.0f, 3.0f, 0.0f};     // uzun kenarın katı
constexpr float MAX_TURN = 1.35f;           // silindirde bir karenin yarı açısı (radyan)
constexpr int MAX_SIDE = 16000;
constexpr double MAX_PIXELS = 120e6;
constexpr double MEMORY_SHARE = 0.8;
constexpr double FLOATS_PER_PIXEL = 3.0 + 1.0;      // açılmış kare + kaplama; piramit ayrıca

struct Place {
    float a, b, x, y;
    float gain;
    int used;
};

struct Projection {
    int width, height;          // kare
    float focal;                // 0: düz
    int vertical;
};

// Silindir düzlemi (uzun kenarın oranı, ortaya göre) → karenin düzlemi. Arkada kalan nokta çok uzağa gider.
__host__ __device__ inline float2 unroll(const Projection& projection, float x, float y) {
    if (projection.focal <= 0.0f) return make_float2(x, y);
    const float along = projection.vertical ? y : x, across = projection.vertical ? x : y;
    const float angle = along / projection.focal;
    if (fabsf(angle) > MAX_TURN) return make_float2(angle > 0.0f ? 1e3f : -1e3f, 0.0f);
    const float u = projection.focal * tanf(angle), v = across / cosf(angle);
    return projection.vertical ? make_float2(v, u) : make_float2(u, v);
}

// Karenin kenarına uzaklık (0 kenar, 1 kısa kenarın ortası); dışarıda eksi.
__host__ __device__ inline float insideness(const Projection& projection, const Place& place, float x, float y) {
    const float2 p = unroll(projection, place.a * x - place.b * y + place.x, place.b * x + place.a * y + place.y);
    const float side = static_cast<float>(projection.width > projection.height ? projection.width : projection.height);
    const float halfWidth = 0.5f * projection.width / side, halfHeight = 0.5f * projection.height / side;
    return fminf(halfWidth - fabsf(p.x), halfHeight - fabsf(p.y)) / fminf(halfWidth, halfHeight);
}

__global__ void projectKernel(const float* source, Projection projection, const Place* places, int count, int index, float* target, float* mask,
                              float* coverage, int width, int height, float left, float top, float scale, int samples) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float side = static_cast<float>(max(projection.width, projection.height));
    const float unit = 1.0f / (side * scale);
    const float cx = projection.width * 0.5f - 0.5f, cy = projection.height * 0.5f - 0.5f;
    const Place place = places[index];
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (int j = 0; j < samples; ++j) {
        for (int i = 0; i < samples; ++i) {
            const float px = left + (x + (i + 0.5f) / samples) * unit, py = top + (y + (j + 0.5f) / samples) * unit;
            const float2 p = unroll(projection, place.a * px - place.b * py + place.x, place.b * px + place.a * py + place.y);
            const float3 color = sampleCubic(source, projection.width, projection.height,
                                             make_float2(fminf(fmaxf(p.x * side + cx, -2.0f), projection.width + 1.0f),
                                                         fminf(fmaxf(p.y * side + cy, -2.0f), projection.height + 1.0f)));
            sum = make_float3(sum.x + color.x, sum.y + color.y, sum.z + color.z);
        }
    }
    const size_t at = static_cast<size_t>(y) * width + x;
    // Patlamış yer her karede beyazdır: orada kısılırsa grileşir.
    const float average = 1.0f / (samples * samples);
    const float t = fminf(fmaxf((fmaxf(fmaxf(sum.x, sum.y), sum.z) * average - 0.88f) / 0.11f, 0.0f), 1.0f);
    const float gain = average * (place.gain < 1.0f ? place.gain + (1.0f - place.gain) * t * t * (3.0f - 2.0f * t) : place.gain);
    target[at * 3] = fmaxf(sum.x * gain, 0.0f);
    target[at * 3 + 1] = fmaxf(sum.y * gain, 0.0f);
    target[at * 3 + 2] = fmaxf(sum.z * gain, 0.0f);

    // Ek yeri: nokta, kenarına en uzak olduğu kareden alınır.
    const float px = left + (x + 0.5f) * unit, py = top + (y + 0.5f) * unit;
    const float mine = insideness(projection, place, px, py);
    bool best = mine > 0.0f;
    for (int k = 0; k < count && best; ++k) {
        if (k == index || !places[k].used) continue;
        const float other = insideness(projection, places[k], px, py);
        if (other > mine || (other == mine && k < index)) best = false;
    }
    mask[at] = best ? 1.0f : 0.0f;
    if (best) coverage[at] = 1.0f;
}

dim3 gridOf(int width, int height) { return dim3((width + BLOCK - 1) / BLOCK, (height + BLOCK - 1) / BLOCK); }

const dim3 TILE(BLOCK, BLOCK);

void check() {
    const cudaError_t launched = cudaGetLastError();
    const cudaError_t status = launched != cudaSuccess ? launched : cudaDeviceSynchronize();
    if (status != cudaSuccess) throw std::runtime_error(std::string("panorama: ") + cudaGetErrorString(status));
}

struct Gray {
    int width = 0, height = 0;
    std::vector<float> pixels;
    [[nodiscard]] float side() const { return static_cast<float>(std::max(width, height)); }
};

float sampleLinear(const Gray& image, float x, float y) {
    x = std::clamp(x, 0.0f, image.width - 1.001f);
    y = std::clamp(y, 0.0f, image.height - 1.001f);
    const int ix = static_cast<int>(x), iy = static_cast<int>(y);
    const float fx = x - ix, fy = y - iy;
    const float* p = image.pixels.data() + static_cast<std::size_t>(iy) * image.width + ix;
    return (p[0] * (1 - fx) + p[1] * fx) * (1 - fy) + (p[image.width] * (1 - fx) + p[image.width + 1] * fx) * fy;
}

Gray shrink(const std::vector<float>& gray, int width, int height, int side) {
    const float factor = std::min(1.0f, static_cast<float>(side) / std::max(width, height));
    Gray result;
    result.width = std::max(8, static_cast<int>(std::lround(width * factor)));
    result.height = std::max(8, static_cast<int>(std::lround(height * factor)));
    result.pixels.resize(static_cast<std::size_t>(result.width) * result.height);
    for (int y = 0; y < result.height; ++y) {
        const int y0 = y * height / result.height, y1 = std::max(y0 + 1, (y + 1) * height / result.height);
        for (int x = 0; x < result.width; ++x) {
            const int x0 = x * width / result.width, x1 = std::max(x0 + 1, (x + 1) * width / result.width);
            float sum = 0.0f;
            for (int j = y0; j < y1; ++j) {
                for (int i = x0; i < x1; ++i) sum += gray[static_cast<std::size_t>(j) * width + i];
            }
            result.pixels[static_cast<std::size_t>(y) * result.width + x] = sum / static_cast<float>((x1 - x0) * (y1 - y0));
        }
    }
    return result;
}

// Kareyi silindire açar ve her yeri dolu olan iç dikdörtgeni alır.
Gray toCylinder(const Gray& image, float focal, bool vertical) {
    if (focal <= 0.0f) return image;
    const float side = image.side();
    const float halfAlong = 0.5f * (vertical ? image.height : image.width) / side, halfAcross = 0.5f * (vertical ? image.width : image.height) / side;
    const float angle = std::atan(halfAlong / focal);
    const int along = std::max(8, static_cast<int>(2.0f * focal * angle * side)), across = std::max(8, static_cast<int>(2.0f * halfAcross * std::cos(angle) * side));
    Gray result;
    result.width = vertical ? across : along;
    result.height = vertical ? along : across;
    result.pixels.resize(static_cast<std::size_t>(result.width) * result.height);
    const Projection projection{image.width, image.height, focal, vertical ? 1 : 0};
    for (int y = 0; y < result.height; ++y) {
        for (int x = 0; x < result.width; ++x) {
            const float2 p = unroll(projection, (x - result.width * 0.5f + 0.5f) / side, (y - result.height * 0.5f + 0.5f) / side);
            result.pixels[static_cast<std::size_t>(y) * result.width + x] = sampleLinear(image, p.x * side + image.width * 0.5f - 0.5f, p.y * side + image.height * 0.5f - 0.5f);
        }
    }
    return result;
}

// Bütün kaymaları dener; en iyi, birbirinden ayrı birkaç aday.
std::vector<Similarity> coarse(const Gray& a, const Gray& b) {
    struct Peak {
        int x, y;
        float score;
    };
    const int rangeX = static_cast<int>(a.width * 0.9f), rangeY = static_cast<int>(a.height * 0.9f);
    std::vector<Peak> peaks;
    for (int dy = -rangeY; dy <= rangeY; ++dy) {
        for (int dx = -rangeX; dx <= rangeX; ++dx) {
            const int x0 = std::max(0, -dx), x1 = std::min(a.width, b.width - dx), y0 = std::max(0, -dy), y1 = std::min(a.height, b.height - dy);
            if (x1 <= x0 || y1 <= y0) continue;
            const double n = static_cast<double>(x1 - x0) * (y1 - y0);
            const double share = n / (static_cast<double>(a.width) * a.height);
            if (share < OVERLAP) continue;
            double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
            for (int y = y0; y < y1; ++y) {
                const float* u = a.pixels.data() + static_cast<std::size_t>(y) * a.width;
                const float* v = b.pixels.data() + static_cast<std::size_t>(y + dy) * b.width + dx;
                float ra = 0, rb = 0, raa = 0, rbb = 0, rab = 0;
                for (int x = x0; x < x1; ++x) {
                    ra += u[x]; rb += v[x]; raa += u[x] * u[x]; rbb += v[x] * v[x]; rab += u[x] * v[x];
                }
                sa += ra; sb += rb; saa += raa; sbb += rbb; sab += rab;
            }
            const double va = saa - sa * sa / n, vb = sbb - sb * sb / n;
            if (va < 1e-6 || vb < 1e-6) continue;
            const float score = static_cast<float>((sab - sa * sb / n) / std::sqrt(va * vb) * std::pow(share, 0.25));
            peaks.push_back({dx, dy, score});
        }
    }
    std::sort(peaks.begin(), peaks.end(), [](const Peak& p, const Peak& q) { return p.score > q.score; });
    std::vector<Peak> kept;
    for (const Peak& peak : peaks) {
        if (static_cast<int>(kept.size()) >= CANDIDATES) break;
        if (std::none_of(kept.begin(), kept.end(), [&](const Peak& other) { return std::abs(other.x - peak.x) <= 4 && std::abs(other.y - peak.y) <= 4; })) kept.push_back(peak);
    }
    std::vector<Similarity> result;
    for (const Peak& peak : kept) result.push_back({1.0f, 0.0f, peak.x / a.side(), peak.y / a.side()});
    return result;
}

Similarity inverse(const Similarity& t) {
    const float d = t.a * t.a + t.b * t.b;
    Similarity r{t.a / d, -t.b / d, 0.0f, 0.0f};
    r.x = -(r.a * t.x - r.b * t.y);
    r.y = -(r.b * t.x + r.a * t.y);
    return r;
}

float2 mapped(const Similarity& t, float x, float y) { return make_float2(t.a * x - t.b * y + t.x, t.b * x + t.a * y + t.y); }

} // namespace

std::size_t Panorama::memoryNeeded(int w, int h, std::size_t count) const {
    // Karelerin yarı yarıya bindiği varsayılır; gerçek boyut prepare'da belleğe göre seçilir.
    const double pixels = std::min(static_cast<double>(w) * h * (1.0 + 0.5 * static_cast<double>(count > 0 ? count - 1 : 0)), MAX_PIXELS);
    return static_cast<std::size_t>(pixels * FLOATS_PER_PIXEL * sizeof(float) + static_cast<double>(w) * h * 3.0 * sizeof(float)) +
           PyramidBlender::memoryNeeded(static_cast<int>(pixels / h), h, true);
}

bool Panorama::measure(const std::vector<float>& rgb, int frameWidth, int frameHeight) {
    if (frames.empty()) {
        if (frameWidth < 64 || frameHeight < 64) throw std::runtime_error("kare çok küçük");
        width = frameWidth;
        height = frameHeight;
        const float factor = std::min(1.0f, static_cast<float>(ImageAligner::WORKING_SIDE) / std::max(width, height));
        grayWidth = std::max(8, static_cast<int>(std::lround(width * factor)));
        grayHeight = std::max(8, static_cast<int>(std::lround(height * factor)));
    }
    if (frameWidth != width || frameHeight != height || rgb.size() != static_cast<std::size_t>(width) * height * 3) {
        throw std::runtime_error("kareler aynı boyutta değil");
    }
    Frame frame;
    frame.gray = ImageAligner::grayCopy(rgb, width, height, grayWidth, grayHeight);
    frames.push_back(std::move(frame));
    return true;
}

Panorama::Pair Panorama::refine(const Frame& reference, const Frame& moved, const Similarity& start, float focalLength, bool upright, int side) const {
    const Gray a = toCylinder(shrink(reference.gray, grayWidth, grayHeight, side), focalLength, upright);
    const Gray b = toCylinder(shrink(moved.gray, grayWidth, grayHeight, side), focalLength, upright);
    const float ratio = shrink(reference.gray, grayWidth, grayHeight, side).side() / a.side();      // kırpılmış görüntünün birimi
    Similarity first = start;
    first.x *= ratio;
    first.y *= ratio;
    ImageAligner::Options options;
    options.start = &first;
    options.overlap = OVERLAP * 0.8f;
    options.reliable = RELIABLE;
    const ImageAligner::Result result = ImageAligner::align(ImageAligner::localContrast(a.pixels, a.width, a.height),
                                                            ImageAligner::localContrast(b.pixels, b.width, b.height), a.width, a.height, options);
    Pair pair;
    const float size = std::hypot(result.transform.a, result.transform.b);
    if (!result.reliable || size < 0.8f || size > 1.25f || std::fabs(result.transform.b) > 0.35f) return pair;
    pair.transform = result.transform;
    pair.transform.x /= ratio;
    pair.transform.y /= ratio;
    pair.similarity = result.similarity;
    return pair;
}

Panorama::Pair Panorama::match(const Frame& reference, const Frame& moved) const {
    Gray a = toCylinder(shrink(reference.gray, grayWidth, grayHeight, COARSE_SIDE), focal, vertical);
    Gray b = toCylinder(shrink(moved.gray, grayWidth, grayHeight, COARSE_SIDE), focal, vertical);
    const float ratio = a.side() / shrink(reference.gray, grayWidth, grayHeight, COARSE_SIDE).side();
    a.pixels = ImageAligner::localContrast(a.pixels, a.width, a.height);
    b.pixels = ImageAligner::localContrast(b.pixels, b.width, b.height);
    Pair best;
    for (Similarity start : coarse(a, b)) {
        start.x *= ratio;
        start.y *= ratio;
        const Pair pair = refine(reference, moved, start, focal, vertical, FOCAL_SIDE);
        if (pair.similarity > best.similarity) best = pair;
    }
    if (best.similarity <= 0.0f) return best;
    const Pair fine = refine(reference, moved, best.transform, focal, vertical, ImageAligner::WORKING_SIDE);
    return fine.similarity > 0.0f ? fine : best;
}

// Art arda gelen ilk birkaç çiftte hangi silindir en iyi örtüşmeyi veriyor?
void Panorama::findFocal() {
    std::vector<std::pair<std::size_t, Similarity>> pairs;
    focal = 0.0f;
    vertical = false;
    for (std::size_t i = 0; i + 1 < frames.size() && pairs.size() < 3; ++i) {
        const Pair pair = match(frames[i], frames[i + 1]);
        if (pair.similarity > 0.0f) pairs.emplace_back(i, pair.transform);
    }
    if (pairs.empty()) {
        // Geniş açıda düz eşleşme tutmayabilir: orta bir odakla yeniden denenir.
        for (const bool upright : {false, true}) {
            focal = 0.85f;
            vertical = upright;
            for (std::size_t i = 0; i + 1 < frames.size() && pairs.size() < 3; ++i) {
                const Pair pair = match(frames[i], frames[i + 1]);
                if (pair.similarity > 0.0f) pairs.emplace_back(i, pair.transform);
            }
            if (!pairs.empty()) break;
        }
        if (pairs.empty()) return;
    }
    float sumX = 0.0f, sumY = 0.0f;
    for (const auto& [index, transform] : pairs) {
        sumX += std::fabs(transform.x);
        sumY += std::fabs(transform.y);
    }
    vertical = sumY > sumX;
    std::vector<std::future<float>> trials;
    for (const float candidate : FOCALS) {
        trials.push_back(std::async(std::launch::async, [this, &pairs, candidate] {
            float total = 0.0f;
            for (const auto& [index, transform] : pairs) {
                const Pair pair = refine(frames[index], frames[index + 1], transform, candidate, vertical, FOCAL_SIDE);
                // Doğru silindirde çevirme saf kaymadır: büyüme ve dönme olmaz.
                total += pair.similarity - 0.5f * (std::fabs(std::hypot(pair.transform.a, pair.transform.b) - 1.0f));
            }
            return total;
        }));
    }
    float best = -1e9f;
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const float score = trials[i].get();
        if (score > best) {
            best = score;
            focal = FOCALS[i];
        }
    }
}

void Panorama::analyze() {
    if (frames.size() < 2) throw std::runtime_error("birleştirilecek kare yok");
    findFocal();
    frames[0].used = true;
    // Parlaklık çarpanı: örtüşen yerin ortalama parlaklık oranı
    const Gray firstGray = shrink(frames[0].gray, grayWidth, grayHeight, FOCAL_SIDE);
    const Projection projection{firstGray.width, firstGray.height, focal, vertical ? 1 : 0};
    const auto gainBetween = [&](const Frame& reference, const Frame& moved, const Similarity& transform) {
        const Gray a = shrink(reference.gray, grayWidth, grayHeight, FOCAL_SIDE), b = shrink(moved.gray, grayWidth, grayHeight, FOCAL_SIDE);
        const float side = a.side();
        double sumA = 0.0, sumB = 0.0;
        for (float y = -0.5f; y < 0.5f; y += 0.01f) {
            for (float x = -0.5f; x < 0.5f; x += 0.01f) {
                const float2 p = unroll(projection, x, y), q2 = mapped(transform, x, y), q = unroll(projection, q2.x, q2.y);
                const float ax = p.x * side + a.width * 0.5f, ay = p.y * side + a.height * 0.5f, bx = q.x * side + b.width * 0.5f, by = q.y * side + b.height * 0.5f;
                if (ax < 1 || ay < 1 || ax > a.width - 2 || ay > a.height - 2 || bx < 1 || by < 1 || bx > b.width - 2 || by > b.height - 2) continue;
                const float u = sampleLinear(a, ax, ay), v = sampleLinear(b, bx, by);
                if (u > 0.95f || v > 0.95f) continue;
                sumA += u;
                sumB += v;
            }
        }
        return sumA > 1e-3 && sumB > 1e-3 ? static_cast<float>(std::clamp(sumA / sumB, 0.5, 2.0)) : 1.0f;
    };
    std::vector<std::size_t> placed = {0};
    std::vector<std::size_t> waiting;
    for (std::size_t i = 1; i < frames.size(); ++i) waiting.push_back(i);
    for (bool progressed = true; progressed && !waiting.empty();) {     // yerleşemeyen kare, sonra gelenlere bitişik olabilir
        progressed = false;
        for (std::size_t w = 0; w < waiting.size();) {
            const std::size_t index = waiting[w];
            bool found = false;
            for (auto other = placed.rbegin(); other != placed.rend() && !found; ++other) {
                const Pair pair = match(frames[*other], frames[index]);
                if (pair.similarity <= 0.0f) continue;
                frames[index].transform = frames[*other].transform.then(pair.transform);
                frames[index].gain = std::clamp(frames[*other].gain * gainBetween(frames[*other], frames[index], pair.transform), 0.25f, 4.0f);
                frames[index].used = true;
                found = true;
            }
            if (found) {
                placed.push_back(index);
                waiting.erase(waiting.begin() + static_cast<std::ptrdiff_t>(w));
                progressed = true;
            } else ++w;
        }
    }
    double logarithm = 0.0;
    for (const std::size_t i : placed) logarithm += std::log(frames[i].gain);
    const float common = static_cast<float>(std::exp(-logarithm / static_cast<double>(placed.size())));
    for (const std::size_t i : placed) frames[i].gain *= common;
    if (placed.size() < 2) return;
    straighten();
    findBounds();
}

// Karelerin ortalarından geçen doğru yatay (dikey çevirmede dikey) olacak biçimde panoramayı döndürür.
void Panorama::straighten() {
    std::vector<float2> centers;
    for (const Frame& frame : frames) {
        if (!frame.used) continue;
        const Similarity back = inverse(frame.transform);
        centers.push_back(make_float2(back.x, back.y));
    }
    float meanX = 0.0f, meanY = 0.0f;
    for (const float2& c : centers) {
        meanX += c.x / centers.size();
        meanY += c.y / centers.size();
    }
    float along = 0.0f, mixed = 0.0f;
    for (const float2& c : centers) {
        const float u = vertical ? c.y - meanY : c.x - meanX, v = vertical ? c.x - meanX : c.y - meanY;
        along += u * u;
        mixed += u * v;
    }
    if (along < 0.02f) return;
    const float slope = mixed / along;
    if (std::fabs(slope) > 0.25f) return;       // birden çok sıra ya da bilerek eğik çekim
    const float angle = vertical ? -std::atan(slope) : std::atan(slope);
    const Similarity turn{std::cos(angle), std::sin(angle), 0.0f, 0.0f};
    for (Frame& frame : frames) {
        if (frame.used) frame.transform = turn.then(frame.transform);
    }
}

float Panorama::edgeDistance(const Frame& frame, float x, float y) const {
    return insideness({width, height, focal, vertical ? 1 : 0}, {frame.transform.a, frame.transform.b, frame.transform.x, frame.transform.y, 1.0f, 1}, x, y);
}

void Panorama::findBounds() {
    const float side = static_cast<float>(std::max(width, height));
    const float halfAlong = 0.5f * (vertical ? height : width) / side, halfAcross = 0.5f * (vertical ? width : height) / side;
    const float reach = focal > 0.0f ? focal * std::atan(halfAlong / focal) : halfAlong;
    left = top = 1e9f;
    right = bottom = -1e9f;
    for (const Frame& frame : frames) {
        if (!frame.used) continue;
        const Similarity back = inverse(frame.transform);
        for (const float u : {-reach, 0.0f, reach}) {
            for (const float v : {-halfAcross, halfAcross}) {
                const float2 p = vertical ? mapped(back, v, u) : mapped(back, u, v);
                left = std::min(left, p.x);
                right = std::max(right, p.x);
                top = std::min(top, p.y);
                bottom = std::max(bottom, p.y);
            }
        }
    }
    if (!cropping) return;
    // Tamamı dolu en büyük dikdörtgen (kaba ızgarada, her sütunun dolu yüksekliğiyle).
    constexpr int CELLS = 900;
    const float step = std::max(right - left, bottom - top) / CELLS;
    const int columns = std::max(1, static_cast<int>((right - left) / step)), rows = std::max(1, static_cast<int>((bottom - top) / step));
    std::vector<int> heights(static_cast<std::size_t>(columns) + 1, 0);
    double bestArea = 0.0;
    int bestLeft = 0, bestRight = columns, bestTop = 0, bestBottom = rows;
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < columns; ++x) {
            const float px = left + (x + 0.5f) * step, py = top + (y + 0.5f) * step;
            const bool full = std::any_of(frames.begin(), frames.end(), [&](const Frame& frame) { return frame.used && edgeDistance(frame, px, py) > step * 1.5f; });
            heights[x] = full ? heights[x] + 1 : 0;
        }
        std::vector<int> stack;
        for (int x = 0; x <= columns; ++x) {
            while (!stack.empty() && heights[stack.back()] >= heights[x]) {
                const int tall = heights[stack.back()];
                stack.pop_back();
                const int from = stack.empty() ? 0 : stack.back() + 1;
                const double area = static_cast<double>(tall) * (x - from);
                if (area > bestArea) {
                    bestArea = area;
                    bestLeft = from;
                    bestRight = x;
                    bestTop = y - tall + 1;
                    bestBottom = y + 1;
                }
            }
            stack.push_back(x);
        }
    }
    if (bestArea <= 0.0) return;
    right = left + bestRight * step;
    left += bestLeft * step;
    bottom = top + bestBottom * step;
    top += bestTop * step;
}

void Panorama::prepare() {
    const float side = static_cast<float>(std::max(width, height));
    const double fullWidth = (right - left) * side, fullHeight = (bottom - top) * side;
    if (fullWidth < 16.0 || fullHeight < 16.0) throw std::runtime_error("kareler yerleştirilemedi");
    source.resizeDiscard(static_cast<std::size_t>(width) * height * 3);
    double limit = MAX_PIXELS;
    if (const std::size_t available = Kcore::GpuMemory::usage().deviceFree; available > 0) {
        const double perPixel = FLOATS_PER_PIXEL * sizeof(float) + static_cast<double>(PyramidBlender::memoryNeeded(1000, 1000, true)) / 1e6;
        limit = std::min(limit, std::max(static_cast<double>(available) * MEMORY_SHARE / perPixel, 2e6));
    }
    scale = static_cast<float>(std::min({1.0, MAX_SIDE / std::max(fullWidth, fullHeight), std::sqrt(limit / (fullWidth * fullHeight))}));
    canvasWidth = std::max(16, static_cast<int>(fullWidth * scale));
    canvasHeight = std::max(16, static_cast<int>(fullHeight * scale));
    const std::size_t pixels = static_cast<std::size_t>(canvasWidth) * canvasHeight;
    warped.resizeDiscard(pixels * 3);
    coverage.resizeDiscard(pixels);
    coverage.zero();
    std::vector<Place> list;
    for (const Frame& frame : frames) list.push_back({frame.transform.a, frame.transform.b, frame.transform.x, frame.transform.y, frame.gain, frame.used ? 1 : 0});
    places.resizeDiscard(list.size() * sizeof(Place));
    places.copyFromHost(reinterpret_cast<const unsigned char*>(list.data()), list.size() * sizeof(Place));
    blender.begin(canvasWidth, canvasHeight, true);
    blended = 0;
}

void Panorama::blend(const std::vector<float>& rgb) {
    if (!blender.started() || blended >= frames.size()) throw std::runtime_error("fazla kare");
    if (rgb.size() != static_cast<std::size_t>(width) * height * 3) throw std::runtime_error("kare değişmiş");
    const int index = static_cast<int>(blended++);
    if (!frames[index].used) return;
    source.copyFromHost(rgb.data(), rgb.size());
    const Projection projection{width, height, focal, vertical ? 1 : 0};
    const int samples = std::clamp(static_cast<int>(std::ceil(0.8f / scale)), 1, 3);
    projectKernel<<<gridOf(canvasWidth, canvasHeight), TILE>>>(source.data(), projection, reinterpret_cast<const Place*>(places.data()), static_cast<int>(frames.size()), index,
                                                               warped.data(), blender.mask().data(), coverage.data(), canvasWidth, canvasHeight, left, top, scale, samples);
    check();
    blender.add(warped);
}

void Panorama::finish(MergedImage& result) {
    if (!blender.started() || blended != frames.size()) throw std::runtime_error("eksik kare");
    const std::size_t pixels = static_cast<std::size_t>(canvasWidth) * canvasHeight;
    std::vector<float> rgb(pixels * 3), covered(pixels);
    blender.finish().copyToHost(rgb.data(), rgb.size());
    coverage.copyToHost(covered.data(), pixels);
    blender.release();
    result.width = canvasWidth;
    result.height = canvasHeight;
    result.reduced = scale < 0.999f;
    result.rgba.assign(pixels * 4, 0.0f);
    for (std::size_t i = 0; i < pixels; ++i) {
        if (!cropping && covered[i] <= 0.0f) continue;
        for (int c = 0; c < 3; ++c) result.rgba[i * 4 + c] = std::clamp(rgb[i * 3 + c], 0.0f, 1.0f);
        result.rgba[i * 4 + 3] = 1.0f;
    }
}

} // namespace Kutil
