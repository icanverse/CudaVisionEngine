#ifndef KIVILCIM_UTILITY_MERGE_FRAMEMAP_CUH
#define KIVILCIM_UTILITY_MERGE_FRAMEMAP_CUH

#include <cuda_runtime.h>

// Kare birleştirme çekirdeklerinin ortak parçaları (yalnızca .cu dosyalarından).
namespace Kutil {

struct FrameMap {        // hedef pikseli → kaynak pikseli
    float a, b, x, y;
    int width, height;
};

__device__ inline float2 sourceOf(const FrameMap& map, float px, float py) {
    const float side = static_cast<float>(max(map.width, map.height));
    const float cx = map.width * 0.5f - 0.5f, cy = map.height * 0.5f - 0.5f;
    const float u = (px - cx) / side, v = (py - cy) / side;
    return make_float2((map.a * u - map.b * v + map.x) * side + cx, (map.b * u + map.a * v + map.y) * side + cy);
}

__device__ inline bool inside(const FrameMap& map, const float2& p) {
    return p.x >= 0.0f && p.y >= 0.0f && p.x <= map.width - 1.0f && p.y <= map.height - 1.0f;
}

__device__ inline void cubicWeights(float t, float (&w)[4]) {
    const float t2 = t * t, t3 = t2 * t;
    w[0] = 0.5f * (-t + 2.0f * t2 - t3);
    w[1] = 0.5f * (2.0f - 5.0f * t2 + 3.0f * t3);
    w[2] = 0.5f * (t + 4.0f * t2 - 3.0f * t3);
    w[3] = 0.5f * (t3 - t2);
}

// Catmull-Rom; kenarın dışı kenar pikseliyle sürer.
__device__ inline float3 sampleCubic(const float* source, int width, int height, float2 p) {
    const int ix = static_cast<int>(floorf(p.x)), iy = static_cast<int>(floorf(p.y));
    float wx[4], wy[4], sum[3] = {0.0f, 0.0f, 0.0f};
    cubicWeights(p.x - ix, wx);
    cubicWeights(p.y - iy, wy);
    for (int j = 0; j < 4; ++j) {
        const int sy = min(max(iy + j - 1, 0), height - 1);
        for (int i = 0; i < 4; ++i) {
            const int sx = min(max(ix + i - 1, 0), width - 1);
            const float* v = source + (static_cast<size_t>(sy) * width + sx) * 3;
            const float w = wx[i] * wy[j];
            for (int c = 0; c < 3; ++c) sum[c] += v[c] * w;
        }
    }
    return make_float3(sum[0], sum[1], sum[2]);
}

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MERGE_FRAMEMAP_CUH
