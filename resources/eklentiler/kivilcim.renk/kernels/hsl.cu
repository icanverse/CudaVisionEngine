// kivilcim.renk: renk aralıkları (HSL).

// Parlaklığı koruyarak rengi 0-1 içine çeker (aralık dışı kanal kırpılmaz, doygunluk azalır).
__device__ inline float3 clipColor(float3 c) {
    const float luma = fminf(fmaxf(kvLuma(c), 0.0f), 1.0f);
    const float low = fminf(c.x, fminf(c.y, c.z));
    const float high = fmaxf(c.x, fmaxf(c.y, c.z));
    float amount = 1.0f;
    if (low < 0.0f) amount = fminf(amount, luma / fmaxf(luma - low, 1e-6f));
    if (high > 1.0f) amount = fminf(amount, (1.0f - luma) / fmaxf(high - luma, 1e-6f));
    return make_float3(luma + (c.x - luma) * amount, luma + (c.y - luma) * amount, luma + (c.z - luma) * amount);
}

// Ton: derece (gri renkte 0).
__device__ inline float hueOf(float3 c, float high, float chroma) {
    if (chroma < 1e-6f) return 0.0f;
    float hue;
    if (high == c.x) hue = (c.y - c.z) / chroma;
    else if (high == c.y) hue = 2.0f + (c.z - c.x) / chroma;
    else hue = 4.0f + (c.x - c.y) / chroma;
    if (hue < 0.0f) hue += 6.0f;
    return hue * 60.0f;
}

// Tonu verilen açıya getirir; en büyük ve en küçük kanal değişmez.
__device__ inline float3 withHue(float hue, float high, float chroma) {
    hue -= 360.0f * floorf(hue / 360.0f);
    const float h = hue / 60.0f;
    const float mid = chroma * (1.0f - fabsf(h - 2.0f * floorf(h * 0.5f) - 1.0f));
    const float low = high - chroma;
    const int sector = min(static_cast<int>(h), 5);
    const float a = chroma + low, b = mid + low;
    if (sector == 0) return make_float3(a, b, low);
    if (sector == 1) return make_float3(b, a, low);
    if (sector == 2) return make_float3(low, a, b);
    if (sector == 3) return make_float3(low, b, a);
    if (sector == 4) return make_float3(b, low, a);
    return make_float3(a, low, b);
}

// Rengi ton kayması (derece), doygunluk çarpanı ve parlaklık (-1..1) ile değiştirir. Parlaklık, tonu
// belirsiz grilere uygulanmaz.
__device__ inline float3 shiftColor(float3 c, float hue, float high, float chroma, float turn, float saturation, float light) {
    if (chroma < 1e-6f) return c;
    if (turn != 0.0f) c = withHue(hue + turn, high, chroma);
    if (saturation != 1.0f) {
        const float luma = kvLuma(c);
        c = make_float3(luma + (c.x - luma) * saturation, luma + (c.y - luma) * saturation, luma + (c.z - luma) * saturation);
        c = clipColor(c);
    }
    if (light != 0.0f) {
        const float certainty = fminf(chroma / fmaxf(high, 1e-4f) * 4.0f, 1.0f);
        const float luma = kvLuma(c);
        const float amount = light * certainty * certainty * (3.0f - 2.0f * certainty);
        const float target = amount > 0.0f ? luma + (1.0f - luma) * 0.6f * amount : luma * (1.0f + 0.8f * amount);
        const float gain = target / fmaxf(luma, 1e-4f);
        c = clipColor(make_float3(c.x * gain, c.y * gain, c.z * gain));
    }
    return c;
}

// Aralık merkezleri (derece). Krender::ColorRanges ile aynı olmalı.
__constant__ float CENTERS[9] = {0.0f, 30.0f, 60.0f, 120.0f, 180.0f, 240.0f, 275.0f, 315.0f, 360.0f};

// Parametreler: 0-7 ton (derece), 8-15 doygunluk (±100), 16-23 parlaklık (±100). Her renk en yakın iki
// aralığın ayarını yumuşak geçişle paylaşır.
extern "C" __global__ void renkAraliklari(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float3 c = kvLoad(image, x, y);
    const float high = fmaxf(c.x, fmaxf(c.y, c.z));
    const float chroma = high - fminf(c.x, fminf(c.y, c.z));
    const float hue = hueOf(c, high, chroma);
    int from = 0;
    while (from < 7 && hue >= CENTERS[from + 1]) ++from;
    const int to = (from + 1) % 8;
    const float t = fminf((hue - CENTERS[from]) / (CENTERS[from + 1] - CENTERS[from]), 1.0f);
    const float amount = t * t * (3.0f - 2.0f * t);
    float values[3];
    for (int i = 0; i < 3; ++i) {
        const float* row = params.values + i * 8;
        values[i] = row[from] + (row[to] - row[from]) * amount;
    }
    kvStore(image, x, y, shiftColor(c, hue, high, chroma, values[0], 1.0f + values[1] / 100.0f, values[2] / 100.0f));
}
