#ifndef KIVILCIM_NODEGRAPH_KERNELS_KNODELIBRARY_CUH
#define KIVILCIM_NODEGRAPH_KERNELS_KNODELIBRARY_CUH

// =========================================================================
// Knode düğüm kütüphanesi (cihaz tarafı)
//   Materyal grafiğinin düğümleri bu saf fonksiyonlara çevrilir. Dosya hem
//   NVRTC (çalışırken derlenen materyaller) hem nvcc tarafından derlenir:
//   sistem başlığı yalnızca nvcc'de eklenir. Fonksiyonlar girdiyi değiştirmez,
//   sonuç döndürür (Shaders.cuh'taki s… efektlerinin zincirlenebilir hali).
//   Kural: kn_ öneki; renkler ve vektörler float3, maskeler float.
// =========================================================================

#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#endif

#define KN_DEVICE __device__ __forceinline__

// ------------------------------------------------------------------ yüzey ve sonuç

// Bir pikselin / yüzey noktasının bilgileri. Her bağlam (önizleme, görsel, 3D)
// bütün alanları doldurur; olmayan bilgi makul bir varsayılandır.
struct KnodeSurface {
    float3 position;        // nesne / sahne uzayında nokta (görselde: u, v, derinlik)
    float3 normal;          // birim normal
    float3 view;            // noktadan kameraya birim yön
    float3 objectPosition;  // nesnenin merkezi
    float3 inputColor;      // altındaki renk (görsel: birleşim, 3D: nesnenin temel rengi)
    float2 uv;              // 0-1
    float depth;            // kameraya uzaklık (görsel: fiziksel katman, 0 uzak 1 yakın)
    float light;            // dağınık ışık şiddeti (0-1)
};

struct KnodeResult {
    float3 color;           // temel renk (ışıkla çarpılır)
    float3 emission;        // ışıma (eklenir)
    float opacity;          // 0-1
    bool raw;               // prob: değer olduğu gibi gösterilir (ışık uygulanmaz)
};

// ------------------------------------------------------------------ yardımcılar

KN_DEVICE float3 kn_f3(float x, float y, float z) { return make_float3(x, y, z); }
KN_DEVICE float3 kn_splat(float v) { return make_float3(v, v, v); }
KN_DEVICE float kn_clamp01(float v) { return fmaxf(0.0f, fminf(v, 1.0f)); }
KN_DEVICE float kn_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
KN_DEVICE float3 kn_sub3(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
KN_DEVICE float kn_length(float3 v) { return sqrtf(kn_dot(v, v)); }
KN_DEVICE float3 kn_normalize(float3 v) {
    const float length = kn_length(v);
    return length > 1e-8f ? make_float3(v.x / length, v.y / length, v.z / length) : make_float3(0.0f, 0.0f, 1.0f);
}

// ------------------------------------------------------------------ matematik

KN_DEVICE float3 kn_add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
KN_DEVICE float3 kn_subtract(float3 a, float3 b) { return kn_sub3(a, b); }
KN_DEVICE float3 kn_multiply(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
KN_DEVICE float3 kn_divide(float3 a, float3 b) {
    const auto safe = [](float x, float y) { return fabsf(y) > 1e-8f ? x / y : 0.0f; };
    return make_float3(safe(a.x, b.x), safe(a.y, b.y), safe(a.z, b.z));
}
KN_DEVICE float3 kn_lerp(float3 a, float3 b, float t) {
    t = kn_clamp01(t);
    return make_float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}
KN_DEVICE float kn_smoothstep(float edge0, float edge1, float x) {
    const float range = edge1 - edge0;
    const float t = kn_clamp01(fabsf(range) > 1e-8f ? (x - edge0) / range : (x >= edge1 ? 1.0f : 0.0f));
    return t * t * (3.0f - 2.0f * t);
}
KN_DEVICE float kn_fract(float x) { return x - floorf(x); }
KN_DEVICE float kn_sine(float x, float frequency, float phase) { return sinf(x * frequency + phase); }
KN_DEVICE float kn_power(float base, float exponent) { return powf(fmaxf(base, 0.0f), exponent); }
KN_DEVICE float kn_remap01(float x) { return (x + 1.0f) * 0.5f; }   // -1..1 → 0..1

KN_DEVICE float3 kn_hsvToRgb(float h, float s, float v) {
    h = kn_fract(h);
    s = kn_clamp01(s);
    const float c = v * s;
    const float hp = h * 6.0f;
    const float x = c * (1.0f - fabsf(fmodf(hp, 2.0f) - 1.0f));
    float3 rgb = make_float3(0.0f, 0.0f, 0.0f);
    if (hp < 1.0f) rgb = make_float3(c, x, 0.0f);
    else if (hp < 2.0f) rgb = make_float3(x, c, 0.0f);
    else if (hp < 3.0f) rgb = make_float3(0.0f, c, x);
    else if (hp < 4.0f) rgb = make_float3(0.0f, x, c);
    else if (hp < 5.0f) rgb = make_float3(x, 0.0f, c);
    else rgb = make_float3(c, 0.0f, x);
    const float m = v - c;
    return make_float3(rgb.x + m, rgb.y + m, rgb.z + m);
}

// ------------------------------------------------------------------ gürültü

KN_DEVICE float kn_hash1(float value) {
    const float s = sinf(value * 12.9898f) * 43758.5453f;
    return s - floorf(s);
}
KN_DEVICE float kn_hash3(float3 p) {
    const float s = sinf(p.x * 12.9898f + p.y * 78.233f + p.z * 37.719f) * 43758.5453f;
    return s - floorf(s);
}
KN_DEVICE float kn_whiteNoise(float3 p, float scale, float time) {
    const float h = kn_hash3(p);
    return kn_hash3(make_float3(p.x * scale + time * h, p.y * scale + time * h, p.z * scale + time * h));
}

// Yumuşak gürültü: 8 komşu kafes noktasının karışımı; detail kadar oktav üst üste biner. Sonuç 0-1.
KN_DEVICE float kn_latticeNoise(float3 p) {
    const float3 cell = make_float3(floorf(p.x), floorf(p.y), floorf(p.z));
    const float fx = p.x - cell.x, fy = p.y - cell.y, fz = p.z - cell.z;
    const float ux = fx * fx * (3.0f - 2.0f * fx), uy = fy * fy * (3.0f - 2.0f * fy), uz = fz * fz * (3.0f - 2.0f * fz);
    float value = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const float ox = (float)(i & 1), oy = (float)((i >> 1) & 1), oz = (float)((i >> 2) & 1);
        const float weight = (ox > 0.5f ? ux : 1.0f - ux) * (oy > 0.5f ? uy : 1.0f - uy) * (oz > 0.5f ? uz : 1.0f - uz);
        value += weight * kn_hash3(make_float3(cell.x + ox, cell.y + oy, cell.z + oz));
    }
    return value;
}
KN_DEVICE float kn_softNoise(float3 p, float scale, float detail, float time) {
    float3 q = make_float3(p.x * scale, p.y * scale, p.z * scale + time);
    const int octaves = (int)fmaxf(1.0f, fminf(detail, 8.0f));
    float sum = 0.0f, total = 0.0f, amplitude = 1.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += kn_latticeNoise(q) * amplitude;
        total += amplitude;
        amplitude *= 0.5f;
        q = make_float3(q.x * 2.03f + 17.1f, q.y * 2.03f + 9.7f, q.z * 2.03f + 3.3f);
    }
    return sum / total;
}
// Aynı gürültü yükseklik sayılır, soldan üstten ışıkla aydınlatılır. 1 düz yüzey; altı gölge, üstü parlak.
KN_DEVICE float kn_noiseRelief(float3 p, float scale, float detail, float strength) {
    const float step = 0.35f / fmaxf(fabsf(scale), 1e-4f);
    const float here = kn_softNoise(p, scale, detail, 0.0f);
    const float right = kn_softNoise(make_float3(p.x + step, p.y, p.z), scale, detail, 0.0f);
    const float up = kn_softNoise(make_float3(p.x, p.y + step, p.z), scale, detail, 0.0f);
    return fmaxf(0.0f, 1.0f + ((right - here) - (up - here)) * strength);
}
// Hücreler (Voronoi, xy düzleminde): x = merkeze uzaklık, y = kenara yakınlık (0 kenar), z = hücrenin rastgele değeri.
KN_DEVICE float3 kn_cells(float3 p, float scale) {
    const float px = p.x * scale, py = p.y * scale;
    const float cx = floorf(px), cy = floorf(py);
    float nearest = 1e9f, second = 1e9f, id = 0.0f;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const float gx = cx + i, gy = cy + j;
            const float dx = gx + kn_hash3(make_float3(gx, gy, 1.7f)) - px;
            const float dy = gy + kn_hash3(make_float3(gx, gy, 8.3f)) - py;
            const float distance = sqrtf(dx * dx + dy * dy);
            if (distance < nearest) {
                second = nearest;
                nearest = distance;
                id = kn_hash3(make_float3(gx, gy, 4.1f));
            } else if (distance < second) {
                second = distance;
            }
        }
    }
    return make_float3(nearest, second - nearest, id);
}

// ------------------------------------------------------------------ desenler (0-1 maske döndürür)

KN_DEVICE float kn_scanline(float y, float time, float frequency, float speed) {
    const float wave = kn_remap01(sinf(y * frequency + time * speed));
    return powf(wave, 8.0f);
}
KN_DEVICE float kn_tronGrid(float3 p, float size, float thickness) {
    size = fmaxf(size, 1e-4f);
    const float mx = fmodf(fabsf(p.x), size), my = fmodf(fabsf(p.y), size), mz = fmodf(fabsf(p.z), size);
    return (mx < thickness || my < thickness || mz < thickness) ? 1.0f : 0.0f;
}
KN_DEVICE float kn_radarPing(float3 p, float3 center, float time, float frequency, float speed) {
    const float wave = kn_remap01(sinf(kn_length(kn_sub3(p, center)) * frequency - time * speed));
    return powf(wave, 20.0f);
}
KN_DEVICE float kn_voxel(float3 p, float grid) {
    grid = fmaxf(grid, 1e-4f);
    const float3 cell = make_float3(floorf(p.x * grid) / grid, floorf(p.y * grid) / grid, floorf(p.z * grid) / grid);
    return kn_hash3(cell) * 0.3f + 0.6f;
}
KN_DEVICE float kn_liquidFlow(float3 p, float time, float speed, float frequency) {
    const float move = time * speed;
    const float sum = sinf(p.x * frequency + move * 0.8f) + sinf(p.y * frequency + move * 0.4f) + sinf(p.z * frequency + move * 0.5f);
    return powf((sum + 3.0f) / 6.0f, 3.0f);
}
KN_DEVICE float kn_lidar(float3 p, float3 sensor, float time, float frequency, float speed, float sharpness) {
    const float wave = kn_remap01(sinf(kn_length(kn_sub3(p, sensor)) * frequency - time * speed));
    return powf(wave, sharpness);
}

// ------------------------------------------------------------------ ışık

KN_DEVICE float kn_fresnel(float3 normal, float3 view, float power) {
    return powf(1.0f - kn_clamp01(kn_dot(normal, view)), power);
}
KN_DEVICE float kn_celShade(float light, float bands) {
    bands = fmaxf(bands, 1.0f);
    return fmaxf(0.2f, floorf(kn_clamp01(light) * bands) / bands);
}

// ------------------------------------------------------------------ efektler (renk → renk)

KN_DEVICE float3 kn_glow(float3 c, float time, float speed) {
    const float emissive = kn_remap01(sinf(time * speed)) * 0.4f;
    return kn_add(c, kn_splat(emissive));
}
KN_DEVICE float3 kn_negative(float3 c) { return make_float3(1.0f - c.x, 1.0f - c.y, 1.0f - c.z); }
KN_DEVICE float3 kn_disco(float3 c, float time) {
    return make_float3(c.x * kn_remap01(sinf(time)), c.y * kn_remap01(sinf(time * 2.0f)), c.z * kn_remap01(sinf(time * 4.0f)));
}
KN_DEVICE float3 kn_dissolve(float3 c, float3 p, float time, float speed, float3 edgeColor) {
    const float noise = kn_hash3(make_float3(p.x * 3.0f, p.y * 3.0f, p.z * 3.0f));
    const float progress = fmodf(time * speed, 1.2f);
    if (noise < progress) return make_float3(0.0f, 0.0f, 0.0f);
    if (noise < progress + 0.05f) return edgeColor;
    return c;
}
KN_DEVICE float3 kn_glitch(float3 c, float3 p, float time, float scale) {
    const float noise = kn_whiteNoise(p, scale, time);
    if (noise > 0.85f) return make_float3(0.2f, 2.0f, 2.5f);
    if (noise < 0.15f) return make_float3(c.x * 0.1f, c.y * 0.1f, c.z * 0.1f);
    return c;
}
KN_DEVICE float3 kn_staticTv(float3 c, float3 p, float time, float scale) {
    const float noise = kn_whiteNoise(p, scale, time);
    return make_float3(c.x * noise, c.y * noise, c.z * noise);
}
KN_DEVICE float3 kn_matrixJitter(float3 c, float3 p, float time, float intensity) {
    const float noise = kn_hash1(floorf(p.y * 10.0f) + time * intensity);
    return noise > 0.95f ? make_float3(1.0f, 0.0f, kn_hash1(time * p.x)) : c;
}
KN_DEVICE float3 kn_linearFog(float3 c, float depth, float start, float end, float3 fog) {
    const float range = end - start;
    const float t = kn_clamp01(fabsf(range) > 1e-8f ? (depth - start) / range : 1.0f);
    return kn_lerp(c, fog, t);
}
KN_DEVICE float3 kn_exponentialFog(float3 c, float depth, float density, float3 fog, float exponent) {
    const float d = fmaxf(depth * density, 0.0f);
    return kn_lerp(c, fog, kn_clamp01(1.0f - expf(-powf(d, fmaxf(exponent, 1.0f)))));
}

// ------------------------------------------------------------------ sayfa geçişi

// Geçiş çekirdeği bunları kütüphaneden önce tanımlar (TransitionCodegen). Materyalde anlamsızdır, zararsız değer verir.
#ifndef KN_TRANSITION
#define KN_PAGE_FROM(uv) ((void)(uv), s.inputColor)
#define KN_PAGE_TO(uv) ((void)(uv), s.inputColor)
#define KN_PROGRESS 0.5f
#define KN_DIRECTION kn_f3(1.0f, 0.0f, 0.0f)
#define KN_ASPECT 1.0f
#endif

// Uçlarda hem değeri hem eğimi 0: bükülme yumuşak başlar ve biter.
KN_DEVICE float kn_peak(float p) {
    if (p <= 0.0f || p >= 1.0f) return 0.0f;
    const float wave = sinf(3.14159265f * p);
    return wave * wave;
}
KN_DEVICE float kn_along(float3 d, float2 uv) { return (uv.x - 0.5f) * d.x + (uv.y - 0.5f) * d.y + 0.5f; }
KN_DEVICE float kn_across(float3 d, float2 uv) { return (uv.y - 0.5f) * d.x - (uv.x - 0.5f) * d.y + 0.5f; }
KN_DEVICE float kn_revealMask(float pattern, float softness, float progress) {
    softness = fmaxf(softness, 0.001f);
    const float edge = kn_clamp01(pattern);
    return kn_smoothstep(edge, edge + softness, progress * (1.0f + softness));
}
KN_DEVICE float3 kn_transformUv(float3 uv, float3 shift, float zoom, float degrees, float aspect) {
    const float angle = degrees * 0.01745329252f;
    const float c = cosf(angle), k = sinf(angle);
    const float scale = 1.0f / (fabsf(zoom) > 1e-4f ? zoom : 1e-4f);
    const float x = (uv.x - 0.5f) * aspect * scale, y = (uv.y - 0.5f) * scale;
    return make_float3((x * c - y * k) / aspect + 0.5f - shift.x, x * k + y * c + 0.5f - shift.y, 0.0f);
}
KN_DEVICE float3 kn_blockUv(float3 uv, float count, float aspect) {
    const float columns = fmaxf(floorf(count), 1.0f);
    const float rows = fmaxf(floorf(columns / aspect + 0.5f), 1.0f);
    return make_float3((fminf(floorf(uv.x * columns), columns - 1.0f) + 0.5f) / columns,
                       (fminf(floorf(uv.y * rows), rows - 1.0f) + 0.5f) / rows, 0.0f);
}

// ------------------------------------------------------------------ sonuç

KN_DEVICE KnodeResult kn_output(float3 color, float3 emission, float opacity) {
    KnodeResult result;
    result.color = color;
    result.emission = emission;
    result.opacity = kn_clamp01(opacity);
    result.raw = false;
    return result;
}
KN_DEVICE KnodeResult kn_probe(float3 value) {
    KnodeResult result = kn_output(value, make_float3(0.0f, 0.0f, 0.0f), 1.0f);
    result.raw = true;
    return result;
}
KN_DEVICE KnodeResult kn_probe(float value) { return kn_probe(kn_splat(value)); }

#endif // KIVILCIM_NODEGRAPH_KERNELS_KNODELIBRARY_CUH
