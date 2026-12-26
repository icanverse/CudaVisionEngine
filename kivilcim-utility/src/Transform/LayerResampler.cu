#include "Transform/LayerResampler.h"

#include "TransformMath.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace Kutil {

namespace {

constexpr int TILE = 64;               // bir iş en çok TILE² piksel tarar: büyük üçgen tek iş parçacığında kalmaz
constexpr int UNIFORM_CELLS = 48;
constexpr int WARP_CELLS = 64;
constexpr int DENSE_CELLS = 128;       // bükme kutusu kaynak eksenlerine oturmuyorsa ya da birden çok bükme varsa
constexpr int MAX_SAMPLES = 16;        // eksen başına (küçültme)

void check(const char* step) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("LayerResampler ") + step + ": " + cudaGetErrorString(error));
}

// Başka bir işlemden kalan hata bizimki sanılmasın.
void clearPrevious() { cudaGetLastError(); }

dim3 grid2D(int width, int height) { return dim3((width + 15) / 16, (height + 15) / 16); }

// ------------------------------------------------------------------ okuma
template <typename Pixel> __device__ inline float toUnit(Pixel value);
template <> __device__ inline float toUnit<unsigned char>(unsigned char value) { return value * (1.0f / 255.0f); }
template <> __device__ inline float toUnit<float>(float value) { return value; }
template <typename Pixel> __device__ inline Pixel fromUnit(float value);
template <> __device__ inline unsigned char fromUnit<unsigned char>(float value) {
    return static_cast<unsigned char>(fminf(fmaxf(value, 0.0f), 1.0f) * 255.0f + 0.5f);
}
template <> __device__ inline float fromUnit<float>(float value) { return value; }

// Tek piksel: RGBA'da alfa ağırlıklı renk, dışarısı saydam; maskede kenar uzar.
template <typename Pixel, int CHANNELS>
__device__ inline float4 fetch(const Pixel* source, int width, int height, int x, int y, bool bottomUp) {
    if (CHANNELS == 1) {
        x = min(max(x, 0), width - 1);
        y = min(max(y, 0), height - 1);
    } else if (x < 0 || y < 0 || x >= width || y >= height) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const size_t index = static_cast<size_t>(bottomUp ? height - 1 - y : y) * width + x;
    if (CHANNELS == 1) return make_float4(0.0f, 0.0f, 0.0f, toUnit<Pixel>(source[index]));
    const Pixel* p = source + index * 4;
    const float alpha = toUnit<Pixel>(p[3]);
    return make_float4(toUnit<Pixel>(p[0]) * alpha, toUnit<Pixel>(p[1]) * alpha, toUnit<Pixel>(p[2]) * alpha, alpha);
}

__device__ inline void accumulate(float4& sum, const float4& value, float weight) {
    sum.x += value.x * weight;
    sum.y += value.y * weight;
    sum.z += value.z * weight;
    sum.w += value.w * weight;
}

// (x, y) sürekli kaynak konumu: piksel merkezi + 0.5.
template <typename Pixel, int CHANNELS>
__device__ inline float4 bilinear(const Pixel* source, int width, int height, float x, float y, bool bottomUp) {
    const float fx = x - 0.5f, fy = y - 0.5f;
    const float bx = floorf(fx), by = floorf(fy);
    const float tx = fx - bx, ty = fy - by;
    const int ix = static_cast<int>(bx), iy = static_cast<int>(by);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    accumulate(sum, fetch<Pixel, CHANNELS>(source, width, height, ix, iy, bottomUp), (1.0f - tx) * (1.0f - ty));
    accumulate(sum, fetch<Pixel, CHANNELS>(source, width, height, ix + 1, iy, bottomUp), tx * (1.0f - ty));
    accumulate(sum, fetch<Pixel, CHANNELS>(source, width, height, ix, iy + 1, bottomUp), (1.0f - tx) * ty);
    accumulate(sum, fetch<Pixel, CHANNELS>(source, width, height, ix + 1, iy + 1, bottomUp), tx * ty);
    return sum;
}

__device__ inline void catmullRom(float t, float w[4]) {
    const float t2 = t * t, t3 = t2 * t;
    w[0] = -0.5f * t3 + t2 - 0.5f * t;
    w[1] = 1.5f * t3 - 2.5f * t2 + 1.0f;
    w[2] = -1.5f * t3 + 2.0f * t2 + 0.5f * t;
    w[3] = 0.5f * t3 - 0.5f * t2;
}

template <typename Pixel, int CHANNELS>
__device__ inline float4 bicubic(const Pixel* source, int width, int height, float x, float y, bool bottomUp) {
    const float fx = x - 0.5f, fy = y - 0.5f;
    const float bx = floorf(fx), by = floorf(fy);
    float wx[4], wy[4];
    catmullRom(fx - bx, wx);
    catmullRom(fy - by, wy);
    const int ix = static_cast<int>(bx), iy = static_cast<int>(by);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            accumulate(sum, fetch<Pixel, CHANNELS>(source, width, height, ix + column - 1, iy + row - 1, bottomUp), wx[column] * wy[row]);
        }
    }
    // Süzgecin taşması: alfa 0-1, alfa ağırlıklı renk 0-alfa.
    sum.w = fminf(fmaxf(sum.w, 0.0f), 1.0f);
    sum.x = fminf(fmaxf(sum.x, 0.0f), sum.w);
    sum.y = fminf(fmaxf(sum.y, 0.0f), sum.w);
    sum.z = fminf(fmaxf(sum.z, 0.0f), sum.w);
    return sum;
}

// ------------------------------------------------------------------ üçgen ağı
__device__ inline float edge(float ax, float ay, float bx, float by, float px, float py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

// Her iş bir üçgenin bir döşemesini tarar; pikselde en büyük üçgen numarası kalır.
__global__ void rasterizeKernel(const float* corners, const int* jobs, int jobCount, int* owner, int width, int height) {
    const int job = blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= jobCount) return;
    const int triangle = jobs[job * 3];
    const float* c = corners + triangle * 6;
    const float area = edge(c[0], c[1], c[2], c[3], c[4], c[5]);
    const float sign = area >= 0.0f ? 1.0f : -1.0f;
    // Kenar toleransı ~0.02 piksel: komşu üçgenler arasında boşluk kalmaz.
    const float slack[3] = {0.02f * hypotf(c[2] - c[0], c[3] - c[1]), 0.02f * hypotf(c[4] - c[2], c[5] - c[3]),
                            0.02f * hypotf(c[0] - c[4], c[1] - c[5])};
    const int startX = max(jobs[job * 3 + 1] * TILE, static_cast<int>(floorf(fminf(c[0], fminf(c[2], c[4])) - 0.5f)));
    const int startY = max(jobs[job * 3 + 2] * TILE, static_cast<int>(floorf(fminf(c[1], fminf(c[3], c[5])) - 0.5f)));
    const int endX = min(min(jobs[job * 3 + 1] * TILE + TILE, width), static_cast<int>(ceilf(fmaxf(c[0], fmaxf(c[2], c[4])) + 0.5f)));
    const int endY = min(min(jobs[job * 3 + 2] * TILE + TILE, height), static_cast<int>(ceilf(fmaxf(c[1], fmaxf(c[3], c[5])) + 0.5f)));
    for (int y = max(startY, 0); y < endY; ++y) {
        for (int x = max(startX, 0); x < endX; ++x) {
            const float px = x + 0.5f, py = y + 0.5f;
            if (edge(c[0], c[1], c[2], c[3], px, py) * sign < -slack[0]) continue;
            if (edge(c[2], c[3], c[4], c[5], px, py) * sign < -slack[1]) continue;
            if (edge(c[4], c[5], c[0], c[1], px, py) * sign < -slack[2]) continue;
            atomicMax(owner + static_cast<size_t>(y) * width + x, triangle);
        }
    }
}

struct Affine { float m[6]; };

template <typename Pixel, int CHANNELS>
__global__ void resampleKernel(const Pixel* source, int sourceWidth, int sourceHeight, Pixel* target, int width, int height,
                               const int* owner, const float* matrices, Affine affine, bool bottomUp) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t index = static_cast<size_t>(bottomUp ? height - 1 - y : y) * width + x;

    const float* m = affine.m;
    float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool covered = true;
    if (owner != nullptr) {
        const int triangle = owner[static_cast<size_t>(y) * width + x];
        covered = triangle >= 0;
        if (covered) m = matrices + triangle * 6;
    }
    if (covered) {
        const float px = x + 0.5f, py = y + 0.5f;
        const float sx = m[0] * px + m[1] * py + m[2];
        const float sy = m[3] * px + m[4] * py + m[5];
        const float footprint = fmaxf(hypotf(m[0], m[3]), hypotf(m[1], m[4]));   // hedef pikselin kaynakta tuttuğu yer
        const float reach = footprint + 2.0f;
        if (CHANNELS == 1 || (sx > -reach && sy > -reach && sx < sourceWidth + reach && sy < sourceHeight + reach)) {
            const int samples = min(MAX_SAMPLES, max(1, static_cast<int>(ceilf(footprint - 0.01f))));
            if (samples == 1) {
                value = bicubic<Pixel, CHANNELS>(source, sourceWidth, sourceHeight, sx, sy, bottomUp);
            } else {
                const float weight = 1.0f / (samples * samples);
                for (int row = 0; row < samples; ++row) {
                    for (int column = 0; column < samples; ++column) {
                        const float ox = (column + 0.5f) / samples - 0.5f, oy = (row + 0.5f) / samples - 0.5f;
                        accumulate(value, bilinear<Pixel, CHANNELS>(source, sourceWidth, sourceHeight, sx + m[0] * ox + m[1] * oy,
                                                                    sy + m[3] * ox + m[4] * oy, bottomUp), weight);
                    }
                }
            }
        }
    }
    if (CHANNELS == 1) {
        target[index] = fromUnit<Pixel>(value.w);
        return;
    }
    Pixel* out = target + index * 4;
    const float inverse = value.w > 1.0e-6f ? 1.0f / value.w : 0.0f;
    out[0] = fromUnit<Pixel>(value.x * inverse);
    out[1] = fromUnit<Pixel>(value.y * inverse);
    out[2] = fromUnit<Pixel>(value.z * inverse);
    out[3] = fromUnit<Pixel>(value.w);
}

__global__ void canvasMaskKernel(const unsigned char* canvasMask, int canvasWidth, int canvasHeight, unsigned char* layerMask,
                                 int width, int height, const TransformMath::Step* steps, int stepCount) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float cx = (x + 0.5f) / width, cy = (y + 0.5f) / height;
    TransformMath::applySteps(steps, stepCount, cx, cy);
    float value = 0.0f;
    if (cx >= 0.0f && cy >= 0.0f && cx <= 1.0f && cy <= 1.0f) {
        value = bilinear<unsigned char, 1>(canvasMask, canvasWidth, canvasHeight, cx * canvasWidth, cy * canvasHeight, true).w;
    }
    layerMask[static_cast<size_t>(height - 1 - y) * width + x] = fromUnit<unsigned char>(value);
}

__global__ void contentBoundsKernel(const unsigned char* rgba, int width, int height, int* bounds) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    if (rgba[(static_cast<size_t>(height - 1 - y) * width + x) * 4 + 3] == 0) return;
    // Atom işlemi yalnızca kutu büyüyecekse yapılır.
    if (x < bounds[0]) atomicMin(bounds, x);
    if (y < bounds[1]) atomicMin(bounds + 1, y);
    if (x > bounds[2]) atomicMax(bounds + 2, x);
    if (y > bounds[3]) atomicMax(bounds + 3, y);
}

// Hedef piksel köşeleri (a, b, c) → kaynak piksel köşeleri eşleminin matrisi. Alansız üçgende false.
bool solveTriangle(const double target[6], const double source[6], float m[6]) {
    const double ux = target[2] - target[0], uy = target[3] - target[1];
    const double vx = target[4] - target[0], vy = target[5] - target[1];
    const double determinant = ux * vy - uy * vx;
    if (std::fabs(determinant) < 1.0e-9 || !std::isfinite(determinant)) return false;
    for (int axis = 0; axis < 2; ++axis) {
        const double du = source[2 + axis] - source[axis], dv = source[4 + axis] - source[axis];
        const double a = (du * vy - dv * uy) / determinant;
        const double b = (dv * ux - du * vx) / determinant;
        m[axis * 3] = static_cast<float>(a);
        m[axis * 3 + 1] = static_cast<float>(b);
        m[axis * 3 + 2] = static_cast<float>(source[axis] - a * target[0] - b * target[1]);
    }
    return true;
}

} // namespace

bool LayerResampler::prepare(int sourceWidth, int sourceHeight, int width, int height, const TransformChain& chain, bool extend,
                             float affine[6]) {
    const auto target = [&](double x, double y, double* out) {
        const RoiPoint p = chain.map({static_cast<float>(x), static_cast<float>(y)});
        out[0] = static_cast<double>(p.x) * width;
        out[1] = static_cast<double>(p.y) * height;
    };
    if (chain.isAffine()) {
        double from[6], to[6] = {0.0, 0.0, static_cast<double>(sourceWidth), 0.0, 0.0, static_cast<double>(sourceHeight)};
        target(0.0, 0.0, from);
        target(1.0, 0.0, from + 2);
        target(0.0, 1.0, from + 4);
        if (!solveTriangle(from, to, affine)) throw std::runtime_error("LayerResampler: donusum tersinir degil");
        // Tam piksel kaydırmada yuvarlama hatası süzgece girmesin.
        for (int i = 0; i < 6; ++i) {
            const float nearest = std::round(affine[i]);
            if (std::fabs(affine[i] - nearest) < (i % 3 == 2 ? 2.0e-3f : 2.0e-6f)) affine[i] = nearest;
        }
        return true;
    }

    // Izgara çizgileri: düzenli aralık + ilk bükme kutusunun kendi bölmeleri. Kaynağın kenarından biraz taşar ki
    // saydam kenar yumuşasın; maskede daha çok taşar (dışarı uzayan değer).
    // Küçültmede hedef pikselin kaynakta tuttuğu yer kadar pay eklenir.
    double smallest = 1.0;
    for (const LayerTransform& step : chain.getSteps()) {
        smallest *= std::clamp<double>(std::min(std::fabs(step.scaleX), std::fabs(step.scaleY)), 0.01, 1.0);
    }
    const auto margin = [&](int sourceSide, int side) { return extend ? 1.0 : std::min(1.0, 3.0 / sourceSide + 2.0 / (side * smallest)); };
    const double marginX = margin(sourceWidth, width), marginY = margin(sourceHeight, height);
    const auto warpedCount = std::count_if(chain.getSteps().begin(), chain.getSteps().end(), [](const LayerTransform& step) { return step.isWarped(); });
    const auto lines = [&](double margin, bool horizontal) {
        std::vector<double> values;
        bool aligned = true;
        double scale = 1.0, offset = 0.0;      // kaynak → ilk bükmenin uzayı (öncesinde yalnızca ölçek ve kaydırma varsa)
        for (const LayerTransform& step : chain.getSteps()) {
            if (step.isWarped()) {
                if (!aligned) break;
                const double begin = ((horizontal ? step.warp.left : step.warp.top) - offset) / scale;
                const double end = ((horizontal ? step.warp.right : step.warp.bottom) - offset) / scale;
                for (int i = 0; i <= WARP_CELLS; ++i) values.push_back(begin + (end - begin) * i / WARP_CELLS);
                break;
            }
            aligned = aligned && step.rotation == 0.0f;
            const double factor = horizontal ? step.scaleX : step.scaleY;
            const double pivot = horizontal ? step.pivotX : step.pivotY;
            offset = pivot + (horizontal ? step.posX : step.posY) + factor * (offset - pivot);
            scale *= factor;
            if (std::fabs(scale) < 1.0e-6) aligned = false;
        }
        const int cells = aligned && warpedCount == 1 ? UNIFORM_CELLS : DENSE_CELLS;
        for (int i = 0; i <= cells; ++i) values.push_back(-margin + (1.0 + 2.0 * margin) * i / cells);
        std::sort(values.begin(), values.end());
        std::vector<double> unique;
        for (const double value : values) {
            if (value < -margin || value > 1.0 + margin) continue;
            if (unique.empty() || value - unique.back() > 1.0e-4) unique.push_back(value);
        }
        return unique;
    };
    const std::vector<double> xs = lines(marginX, true), ys = lines(marginY, false);
    const int columns = static_cast<int>(xs.size()), rows = static_cast<int>(ys.size());

    const std::vector<float> packedSteps = chain.packed();
    const auto* steps = reinterpret_cast<const TransformMath::Step*>(packedSteps.data());
    std::vector<double> vertices(static_cast<std::size_t>(columns) * rows * 2);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            float x = static_cast<float>(xs[column]), y = static_cast<float>(ys[row]);
            TransformMath::applySteps(steps, chain.stepCount(), x, y);
            vertices[(static_cast<std::size_t>(row) * columns + column) * 2] = static_cast<double>(x) * width;
            vertices[(static_cast<std::size_t>(row) * columns + column) * 2 + 1] = static_cast<double>(y) * height;
        }
    }

    std::vector<float> triangleMatrices, triangleCorners;
    std::vector<int> triangleJobs;
    for (int row = 0; row + 1 < rows; ++row) {
        for (int column = 0; column + 1 < columns; ++column) {
            const int quad[4][2] = {{column, row}, {column + 1, row}, {column + 1, row + 1}, {column, row + 1}};
            for (int half = 0; half < 2; ++half) {
                const int* v[3] = {quad[0], quad[1 + half], quad[2 + half]};
                double to[6], from[6];
                double minX = 1e30, minY = 1e30, maxX = -1e30, maxY = -1e30;
                for (int k = 0; k < 3; ++k) {
                    const std::size_t vertex = (static_cast<std::size_t>(v[k][1]) * columns + v[k][0]) * 2;
                    from[k * 2] = vertices[vertex];
                    from[k * 2 + 1] = vertices[vertex + 1];
                    to[k * 2] = xs[v[k][0]] * sourceWidth;
                    to[k * 2 + 1] = ys[v[k][1]] * sourceHeight;
                    minX = std::min(minX, from[k * 2]);
                    maxX = std::max(maxX, from[k * 2]);
                    minY = std::min(minY, from[k * 2 + 1]);
                    maxY = std::max(maxY, from[k * 2 + 1]);
                }
                if (!(maxX >= 0.0) || !(maxY >= 0.0) || !(minX <= width) || !(minY <= height)) continue;
                float matrix[6];
                if (!solveTriangle(from, to, matrix)) continue;
                const int triangle = static_cast<int>(triangleMatrices.size() / 6);
                triangleMatrices.insert(triangleMatrices.end(), std::begin(matrix), std::end(matrix));
                for (const double value : from) triangleCorners.push_back(static_cast<float>(value));
                const int tileLeft = static_cast<int>(std::max(minX - 1.0, 0.0)) / TILE;
                const int tileTop = static_cast<int>(std::max(minY - 1.0, 0.0)) / TILE;
                const int tileRight = static_cast<int>(std::min(maxX + 1.0, width - 1.0)) / TILE;
                const int tileBottom = static_cast<int>(std::min(maxY + 1.0, height - 1.0)) / TILE;
                for (int ty = tileTop; ty <= tileBottom; ++ty) {
                    for (int tx = tileLeft; tx <= tileRight; ++tx) triangleJobs.insert(triangleJobs.end(), {triangle, tx, ty});
                }
            }
        }
    }

    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    if (owner.size() != pixels) owner.resizeDiscard(pixels);
    cudaMemset(owner.data(), 0xFF, pixels * sizeof(int));      // -1
    if (triangleJobs.empty()) return false;
    const auto upload = [](auto& buffer, const auto& values) {
        if (buffer.size() < values.size()) buffer.resizeDiscard(values.size());
        buffer.copyFromHost(values.data(), values.size());
    };
    upload(matrices, triangleMatrices);
    upload(corners, triangleCorners);
    upload(jobs, triangleJobs);
    const int jobCount = static_cast<int>(triangleJobs.size() / 3);
    rasterizeKernel<<<(jobCount + 255) / 256, 256>>>(corners.data(), jobs.data(), jobCount, owner.data(), width, height);
    check("rasterize");
    return false;
}

template <typename Pixel, int CHANNELS>
void LayerResampler::resample(const Pixel* source, int sourceWidth, int sourceHeight, Pixel* target, int width, int height,
                              const TransformChain& chain, bool bottomUp) {
    if (source == nullptr || target == nullptr || sourceWidth <= 0 || sourceHeight <= 0 || width <= 0 || height <= 0) return;
    clearPrevious();
    Affine affine{};
    const bool single = prepare(sourceWidth, sourceHeight, width, height, chain, CHANNELS == 1, affine.m);
    resampleKernel<Pixel, CHANNELS><<<grid2D(width, height), dim3(16, 16)>>>(
        source, sourceWidth, sourceHeight, target, width, height, single ? nullptr : owner.data(), single ? nullptr : matrices.data(),
        affine, bottomUp);
    check("resample");
}

void LayerResampler::rgba8(const unsigned char* source, int sourceWidth, int sourceHeight, unsigned char* target, int width,
                           int height, const TransformChain& chain, bool bottomUp) {
    resample<unsigned char, 4>(source, sourceWidth, sourceHeight, target, width, height, chain, bottomUp);
}

void LayerResampler::rgbaFloat(const float* source, int sourceWidth, int sourceHeight, float* target, int width, int height,
                               const TransformChain& chain, bool bottomUp) {
    resample<float, 4>(source, sourceWidth, sourceHeight, target, width, height, chain, bottomUp);
}

void LayerResampler::mask8(const unsigned char* source, int sourceWidth, int sourceHeight, unsigned char* target, int width,
                           int height, const TransformChain& chain, bool bottomUp) {
    resample<unsigned char, 1>(source, sourceWidth, sourceHeight, target, width, height, chain, bottomUp);
}

void LayerResampler::maskFloat(const float* source, int sourceWidth, int sourceHeight, float* target, int width, int height,
                               const TransformChain& chain, bool bottomUp) {
    resample<float, 1>(source, sourceWidth, sourceHeight, target, width, height, chain, bottomUp);
}

void LayerResampler::canvasMaskToLayer(const unsigned char* canvasMask, int canvasWidth, int canvasHeight, unsigned char* layerMask,
                                       int width, int height, const TransformChain& chain) {
    if (canvasMask == nullptr || layerMask == nullptr || width <= 0 || height <= 0) return;
    clearPrevious();
    Kivilcim::Core::Cuda::CudaBuffer<float> steps;
    const std::vector<float> packedSteps = chain.packed();
    if (!packedSteps.empty()) {
        steps.resizeDiscard(packedSteps.size());
        steps.copyFromHost(packedSteps.data(), packedSteps.size());
    }
    canvasMaskKernel<<<grid2D(width, height), dim3(16, 16)>>>(
        canvasMask, canvasWidth, canvasHeight, layerMask, width, height,
        packedSteps.empty() ? nullptr : reinterpret_cast<const TransformMath::Step*>(steps.data()), chain.stepCount());
    check("canvasMask");
}

bool LayerResampler::contentBounds(const unsigned char* rgba, int width, int height, float& left, float& top, float& right, float& bottom) {
    if (rgba == nullptr || width <= 0 || height <= 0) return false;
    clearPrevious();
    int bounds[4] = {width, height, -1, -1};
    Kivilcim::Core::Cuda::CudaBuffer<int> device;
    device.resizeDiscard(4);
    device.copyFromHost(bounds, 4);
    contentBoundsKernel<<<grid2D(width, height), dim3(16, 16)>>>(rgba, width, height, device.data());
    check("bounds");
    device.copyToHost(bounds, 4);
    if (bounds[2] < bounds[0] || bounds[3] < bounds[1]) return false;
    left = static_cast<float>(bounds[0]) / width;
    top = static_cast<float>(bounds[1]) / height;
    right = static_cast<float>(bounds[2] + 1) / width;
    bottom = static_cast<float>(bounds[3] + 1) / height;
    return true;
}

void LayerResampler::release() {
    matrices.reset();
    corners.reset();
    jobs.reset();
    owner.reset();
}

} // namespace Kutil
