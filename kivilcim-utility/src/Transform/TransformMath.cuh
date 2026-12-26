#ifndef KIVILCIM_UTILITY_TRANSFORM_TRANSFORMMATH_CUH
#define KIVILCIM_UTILITY_TRANSFORM_TRANSFORMMATH_CUH

// Katman dönüşümünün ileri eşlemi (host + device).

#if defined(__CUDACC__)
#define KUTIL_TRANSFORM_HD __host__ __device__
#else
#define KUTIL_TRANSFORM_HD
#endif

namespace Kutil {
namespace TransformMath {

    // Tek adım: bükme (warped ise), sonra x' = m0·x + m1·y + m2, y' = m3·x + m4·y + m5 (normalize).
    struct Step {
        float m[6];
        float warped;
        float left, top, right, bottom;
        float points[32];
    };
    inline constexpr int STEP_FLOATS = sizeof(Step) / sizeof(float);

    // Kübik Bernstein ağırlıkları ve türevleri.
    KUTIL_TRANSFORM_HD inline void bernstein(float t, float w[4], float d[4]) {
        const float s = 1.0f - t;
        w[0] = s * s * s;
        w[1] = 3.0f * s * s * t;
        w[2] = 3.0f * s * t * t;
        w[3] = t * t * t;
        d[0] = -3.0f * s * s;
        d[1] = 3.0f * s * s - 6.0f * s * t;
        d[2] = 6.0f * s * t - 3.0f * t * t;
        d[3] = 3.0f * t * t;
    }

    KUTIL_TRANSFORM_HD inline float clampUnit(float value) { return value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value); }

    KUTIL_TRANSFORM_HD inline void applyStep(const Step& step, float& x, float& y) {
        if (step.warped > 0.5f) {
            const float u = (x - step.left) / (step.right - step.left);
            const float v = (y - step.top) / (step.bottom - step.top);
            const float cu = clampUnit(u), cv = clampUnit(v);
            float wu[4], du[4], wv[4], dv[4];
            bernstein(cu, wu, du);
            bernstein(cv, wv, dv);
            float position[2] = {0.0f, 0.0f}, alongU[2] = {0.0f, 0.0f}, alongV[2] = {0.0f, 0.0f};
            for (int row = 0; row < 4; ++row) {
                for (int column = 0; column < 4; ++column) {
                    for (int axis = 0; axis < 2; ++axis) {
                        const float point = step.points[(row * 4 + column) * 2 + axis];
                        position[axis] += point * wu[column] * wv[row];
                        alongU[axis] += point * du[column] * wv[row];
                        alongV[axis] += point * wu[column] * dv[row];
                    }
                }
            }
            // Kutunun dışında teğet doğrultusunda uzar (kenarda süreklidir).
            x = position[0] + alongU[0] * (u - cu) + alongV[0] * (v - cv);
            y = position[1] + alongU[1] * (u - cu) + alongV[1] * (v - cv);
        }
        const float px = x, py = y;
        x = step.m[0] * px + step.m[1] * py + step.m[2];
        y = step.m[3] * px + step.m[4] * py + step.m[5];
    }

    KUTIL_TRANSFORM_HD inline void applySteps(const Step* steps, int count, float& x, float& y) {
        for (int i = 0; i < count; ++i) applyStep(steps[i], x, y);
    }

} // namespace TransformMath
} // namespace Kutil

#endif // KIVILCIM_UTILITY_TRANSFORM_TRANSFORMMATH_CUH
