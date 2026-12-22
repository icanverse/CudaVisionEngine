// kivilcim.gecisler: sayfa geçişleri.
// Sözleşme (kivilcim_eklenti.cuh, derleyici otomatik ekler): KvTransition, KvParams, kvPixel, kvFrom, kvTo, kvStore,
// kvDirection, kvMix, kvSmooth, kvClamp01, kvLuma, kvHash. progress 0'da eski, 1'de yeni sayfa aynen görünür.

constexpr float PI = 3.14159265f;

__device__ inline float ease(float p) { return p * p * (3.0f - 2.0f * p); }
// Ortada 1, uçlarda 0.
__device__ inline float bell(float p) { return p <= 0.0f || p >= 1.0f ? 0.0f : sinf(PI * p); }
__device__ inline float3 scale(float3 c, float s) { return make_float3(c.x * s, c.y * s, c.z * s); }
__device__ inline float3 plus(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ inline bool inside(float u, float v) { return u >= 0.0f && u < 1.0f && v >= 0.0f && v < 1.0f; }

// Değer gürültüsü (0-1) ve üç kat toplamı.
__device__ inline float noise(float x, float y, unsigned seed) {
    const float fx = floorf(x), fy = floorf(y);
    const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
    const float tx = ease(x - fx), ty = ease(y - fy);
    const float a = kvHash(ix, iy, seed) * (1.0f - tx) + kvHash(ix + 1, iy, seed) * tx;
    const float b = kvHash(ix, iy + 1, seed) * (1.0f - tx) + kvHash(ix + 1, iy + 1, seed) * tx;
    return a * (1.0f - ty) + b * ty;
}
__device__ inline float fractal(float x, float y, unsigned seed) {
    return (noise(x, y, seed) * 4.0f + noise(x * 2.0f, y * 2.0f, seed + 1u) * 2.0f + noise(x * 4.0f, y * 4.0f, seed + 2u)) / 7.0f;
}

// ---------------------------------------------------------------- temel
extern "C" __global__ void solma(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    kvStore(t, x, y, kvMix(kvFrom(t, u, v), kvTo(t, u, v), ease(t.progress)));
}

extern "C" __global__ void siyahtanSolma(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float p = t.progress;
    kvStore(t, x, y, p < 0.5f ? scale(kvFrom(t, u, v), ease(1.0f - 2.0f * p)) : scale(kvTo(t, u, v), ease(2.0f * p - 1.0f)));
}

// Yeni sayfa eskisini iter: ikisi birlikte kayar.
extern "C" __global__ void itme(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float2 d = kvDirection(t);
    const float e = ease(t.progress);
    const float fu = u - d.x * e, fv = v - d.y * e;
    kvStore(t, x, y, inside(fu, fv) ? kvFrom(t, fu, fv) : kvTo(t, u + d.x * (1.0f - e), v + d.y * (1.0f - e)));
}

// Kenar yön boyunca ilerler. values[0] kenar yumuşaklığı.
extern "C" __global__ void silme(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float2 d = kvDirection(t);
    const float soft = fmaxf(params.values[0], 0.001f);
    const float along = (u - 0.5f) * d.x + (v - 0.5f) * d.y + 0.5f;
    const float edge = ease(t.progress) * (1.0f + soft) - soft;
    kvStore(t, x, y, kvMix(kvTo(t, u, v), kvFrom(t, u, v), kvSmooth(edge, edge + soft, along)));
}

// Yeni sayfa eskisinin üstüne kayar; önünde yumuşak gölge.
extern "C" __global__ void ortme(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float2 d = kvDirection(t);
    const float rest = 1.0f - ease(t.progress);
    const float nu = u + d.x * rest, nv = v + d.y * rest;
    if (inside(nu, nv)) {
        kvStore(t, x, y, kvTo(t, nu, nv));
        return;
    }
    const float ahead = d.x * nu + d.y * nv - fmaxf(d.x + d.y, 0.0f);   // yeni sayfanın ön kenarına uzaklık
    const float shadow = 0.55f * expf(-fmaxf(ahead, 0.0f) * 18.0f) * bell(t.progress);
    kvStore(t, x, y, scale(kvFrom(t, u, v), 1.0f - shadow));
}

// ---------------------------------------------------------------- özel
// Merkeze doğru hareket bulanıklığıyla yakınlaşma. values[0] güç.
extern "C" __global__ void yakinlasma(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float e = ease(t.progress);
    const float power = params.values[0];
    const float blur = 0.28f * power * bell(t.progress);
    const float fromZoom = 1.0f / (1.0f + 0.9f * power * e);
    const float toZoom = 1.0f / (1.0f + 0.5f * power * (1.0f - e));
    const float blend = kvSmooth(0.35f, 0.65f, t.progress);
    const float jitter = blur > 0.0f ? kvHash(x, y, 5u) : 0.0f;   // bantlaşma yerine ince gren
    constexpr int TAPS = 20;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (int i = 0; i < TAPS; ++i) {
        const float k = 1.0f - blur * (i + jitter) / TAPS;
        const float du = (u - 0.5f) * k, dv = (v - 0.5f) * k;
        if (blend < 1.0f) sum = plus(sum, scale(kvFrom(t, 0.5f + du * fromZoom, 0.5f + dv * fromZoom), 1.0f - blend));
        if (blend > 0.0f) sum = plus(sum, scale(kvTo(t, 0.5f + du * toZoom, 0.5f + dv * toZoom), blend));
    }
    kvStore(t, x, y, scale(sum, 1.0f / TAPS));
}

// Pikseller büyür, sayfa değişir, yeniden küçülür (Shaders.cuh s3DRetroVoxel). values[0] en büyük blok (kare genişliğinin %'si).
extern "C" __global__ void piksellesme(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float largest = fmaxf(params.values[0] * 0.01f * t.width, 1.0f);
    const float size = floorf(1.0f + (largest - 1.0f) * bell(t.progress));
    // Kenardaki yarım blokların ortası karenin dışına düşebilir.
    const float cu = fminf((floorf(x / size) * size + size * 0.5f) / t.width, 1.0f - 0.5f / t.width);
    const float cv = fminf((floorf(y / size) * size + size * 0.5f) / t.height, 1.0f - 0.5f / t.height);
    kvStore(t, x, y, kvMix(kvFrom(t, cu, cv), kvTo(t, cu, cv), kvSmooth(0.42f, 0.58f, t.progress)));
}

// Eski sayfa kıvılcımlar saçarak yanar (Shaders.cuh sThanosSnapDissolve). values[0] desen boyutu, values[1] kor parlaklığı.
extern "C" __global__ void yanma(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float aspect = static_cast<float>(t.width) / t.height;
    const float frequency = 14.0f / fmaxf(params.values[0], 0.1f);
    const float n = kvClamp01((fractal(u * aspect * frequency, v * frequency, 31u) - 0.15f) / 0.7f);
    constexpr float BAND = 0.16f;
    const float front = -BAND + t.progress * (1.0f + 1.02f * BAND);
    if (n < front) {
        kvStore(t, x, y, kvTo(t, u, v));
        return;
    }
    const float heat = 1.0f - kvClamp01((n - front) / BAND);          // yanan kenarda 1
    float3 color = scale(kvFrom(t, u, v), 1.0f - 0.9f * kvSmooth(0.0f, 0.7f, heat));
    const float glow = params.values[1] * powf(heat, 3.0f);
    const float spark = kvHash(x / 2, y / 2, 77u + static_cast<unsigned>(t.progress * 40.0f)) > 0.985f ? heat * 1.5f * params.values[1] : 0.0f;
    color = plus(color, make_float3(1.5f * glow + spark, 0.55f * glow + spark * 0.6f, 0.10f * glow + spark * 0.15f));
    kvStore(t, x, y, color);
}

// Likit cam bükülmesi (LiquidShader.cu). values[0] güç, values[1] sıklık.
extern "C" __global__ void siviCam(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float aspect = static_cast<float>(t.width) / t.height;
    const float strength = bell(t.progress);
    float px = u * aspect * params.values[1], py = v * params.values[1];
    const float sx = px, sy = py;
    const float time = t.progress * 4.0f;
    for (int i = 1; i <= 4; ++i) {
        const float nx = px + sinf(i * py + time) / i;
        const float ny = py + cosf(i * px + time) / i;
        px = nx;
        py = ny;
    }
    const float amount = 0.09f * params.values[0] * strength;
    const float du = (px - sx) * amount / aspect, dv = (py - sy) * amount;
    const float intensity = cosf(px + py + 1.0f) * 0.5f + 0.5f;
    const float highlight = 0.35f * params.values[0] * strength * powf(intensity, 6.0f);
    const float mu = kvClamp01(u + du), mv = kvClamp01(v + dv);
    // Yeni sayfa sıvının tepelerinden görünmeye başlar.
    const float blend = kvSmooth(0.0f, 0.35f, t.progress * 1.35f - (1.0f - intensity));
    const float3 color = kvMix(kvFrom(t, mu, mv), kvTo(t, mu, mv), blend);
    kvStore(t, x, y, plus(color, make_float3(highlight, highlight, highlight)));
}

// Ortadan yayılan halka; geçtiği yeri mercek gibi kırar (Shaders.cuh sRadarPing). values[0] halka genişliği, values[1] kırılma.
extern "C" __global__ void halka(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float aspect = static_cast<float>(t.width) / t.height;
    const float dx = (u - 0.5f) * aspect, dy = v - 0.5f;
    const float radius = sqrtf(dx * dx + dy * dy);
    const float corner = 0.5f * sqrtf(aspect * aspect + 1.0f);
    const float width = fmaxf(params.values[0], 0.01f);
    const float front = -width + t.progress * (corner + 2.0f * width);
    const float s = (radius - front) / width;                         // halkada -1..1
    float bend = 0.0f, shine = 0.0f;
    if (s > -1.0f && s < 1.0f) {
        const float wave = 0.5f + 0.5f * cosf(PI * s);
        bend = params.values[1] * 0.12f * wave * sinf(PI * s);
        shine = 0.22f * powf(wave, 4.0f);
    }
    const float k = radius > 1e-4f ? bend / radius : 0.0f;
    const float mu = kvClamp01(u + dx * k / aspect), mv = kvClamp01(v + dy * k);
    const float3 color = radius < front ? kvTo(t, mu, mv) : kvFrom(t, mu, mv);
    kvStore(t, x, y, plus(color, make_float3(shine, shine, shine)));
}

__device__ inline float edges(const KvTransition& t, bool to, float u, float v) {
    const float h = 1.5f / t.height, w = h * t.height / t.width;
    float l[9];
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            const float su = u + (i - 1) * w, sv = v + (j - 1) * h;
            l[j * 3 + i] = kvLuma(to ? kvTo(t, su, sv) : kvFrom(t, su, sv));
        }
    }
    const float gx = l[2] + 2.0f * l[5] + l[8] - l[0] - 2.0f * l[3] - l[6];
    const float gy = l[6] + 2.0f * l[7] + l[8] - l[0] - 2.0f * l[1] - l[2];
    return kvClamp01(sqrtf(gx * gx + gy * gy) * 1.4f);
}

// Sayfa ışıklı çizgilere iner, çizgiler yeni sayfaya dönüşür (Vision kenar algılamanın hareketli hali). values[0..2] çizgi rengi.
extern "C" __global__ void cizgiler(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float p = t.progress;
    const float3 ink = make_float3(params.values[0], params.values[1], params.values[2]);
    const float oldPage = 1.0f - kvSmooth(0.0f, 0.38f, p), newPage = kvSmooth(0.62f, 1.0f, p);
    const float blend = kvSmooth(0.38f, 0.62f, p);
    const float lines = kvSmooth(0.0f, 0.25f, p) * (1.0f - kvSmooth(0.75f, 1.0f, p));
    float3 color = plus(scale(kvFrom(t, u, v), oldPage), scale(kvTo(t, u, v), newPage));
    if (lines > 0.0f) {
        const float edge = (1.0f - blend) * edges(t, false, u, v) + blend * edges(t, true, u, v);
        color = plus(color, scale(ink, edge * lines));
    }
    kvStore(t, x, y, color);
}

// Yayın paraziti: kayan şeritler ve ayrışan renkler (Shaders.cuh sMatrixJitter). values[0] güç.
extern "C" __global__ void parazit(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float strength = params.values[0] * bell(t.progress);
    const unsigned step = static_cast<unsigned>(t.progress * 18.0f);   // titreme adımları
    const int band = static_cast<int>(v * 28.0f), fine = static_cast<int>(v * 90.0f);
    float shift = 0.0f;
    if (kvHash(band, 0, 100u + step) < 0.55f * strength) shift += (kvHash(band, 1, 200u + step) - 0.5f) * 0.35f * strength;
    if (kvHash(fine, 2, 300u + step) < 0.25f * strength) shift += (kvHash(fine, 3, 400u + step) - 0.5f) * 0.12f * strength;
    const float split = 0.018f * strength;
    // Bloklar rastgele sırayla yeni sayfaya geçer.
    const bool to = kvHash(static_cast<int>(u * 12.0f), band, 7u) * 0.6f + 0.2f < t.progress;
    // Kayan şerit karenin öbür kenarından devam eder.
    const auto sample = [&](float at) {
        at -= floorf(at);
        return to ? kvTo(t, at, v) : kvFrom(t, at, v);
    };
    const float su = u + shift;
    float3 color = sample(su);
    if (strength > 0.0f) {
        color.x = sample(su + split).x;
        color.z = sample(su - split).z;
        const float scan = 1.0f - 0.22f * strength * (0.5f + 0.5f * sinf(y * 1.6f));
        const float grain = (kvHash(x, y, 500u + step) - 0.5f) * 0.18f * strength;
        color = plus(scale(color, scan), make_float3(grain, grain, grain));
    }
    kvStore(t, x, y, color);
}

// Işık patlaması: yatay mercek parlaması beyaza çıkar, yeni sayfaya iner (Vision Flare). values[0] güç.
extern "C" __global__ void isikPatlamasi(KvTransition t, KvParams params) {
    int x, y; float u, v;
    if (!kvPixel(t, x, y, u, v)) return;
    const float strength = params.values[0] * powf(bell(t.progress), 2.5f);   // patlama ortada toplanır
    const float blend = kvSmooth(0.42f, 0.58f, t.progress);
    float3 color = kvMix(kvFrom(t, u, v), kvTo(t, u, v), blend);
    if (strength > 0.0f) {
        constexpr int TAPS = 14;
        const float jitter = kvHash(x, y, 11u);
        float3 streak = make_float3(0.0f, 0.0f, 0.0f);
        float total = 0.0f;
        for (int i = -TAPS; i <= TAPS; ++i) {
            const float at = kvClamp01(u + (i + jitter - 0.5f) * 0.022f * strength);
            const float weight = 1.0f - fabsf(static_cast<float>(i)) / (TAPS + 1);
            const float3 c = kvMix(kvFrom(t, at, v), kvTo(t, at, v), blend);
            streak = plus(streak, scale(c, weight * kvSmooth(0.25f, 1.0f, kvLuma(c))));
            total += weight;
        }
        streak = scale(streak, 1.6f * strength / total);
        const float dx = u - 0.5f, dy = v - 0.5f;
        const float core = strength * strength * expf(-(dx * dx * 3.0f + dy * dy * 14.0f)) * 1.1f;
        color = plus(scale(color, 1.0f + 0.5f * strength), plus(streak, make_float3(core, core * 0.92f, core * 0.78f)));
    }
    kvStore(t, x, y, color);
}
