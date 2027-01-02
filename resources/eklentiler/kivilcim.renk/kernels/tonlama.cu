// kivilcim.renk: gölge ve ışıkları ayrı renklere boyar, parlaklık değişmez.

__device__ inline float tonlamaGecis(float edge0, float edge1, float x) {
    const float t = fminf(fmaxf((x - edge0) / fmaxf(edge1 - edge0, 1e-5f), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Parlaklığı koruyarak rengi 0-1 içine çeker.
__device__ inline float3 tonlamaSigdir(float3 c) {
    const float luma = fminf(fmaxf(kvLuma(c), 0.0f), 1.0f);
    const float low = fminf(c.x, fminf(c.y, c.z)), high = fmaxf(c.x, fmaxf(c.y, c.z));
    float amount = 1.0f;
    if (low < 0.0f) amount = fminf(amount, luma / fmaxf(luma - low, 1e-6f));
    if (high > 1.0f) amount = fminf(amount, (1.0f - luma) / fmaxf(high - luma, 1e-6f));
    return make_float3(luma + (c.x - luma) * amount, luma + (c.y - luma) * amount, luma + (c.z - luma) * amount);
}

// Ten olasılığı (0-1): turuncuya yakın ton, orta doygunluk.
__device__ inline float tonlamaTen(float3 c) {
    const float high = fmaxf(c.x, fmaxf(c.y, c.z)), chroma = high - fminf(c.x, fminf(c.y, c.z));
    if (high != c.x || chroma < 1e-4f) return 0.0f;
    const float hue = (c.y - c.z) / chroma * 60.0f, saturation = chroma / high;
    return tonlamaGecis(2.0f, 12.0f, hue) * (1.0f - tonlamaGecis(36.0f, 50.0f, hue)) * tonlamaGecis(0.08f, 0.2f, saturation) *
           (1.0f - tonlamaGecis(0.68f, 0.85f, saturation)) * tonlamaGecis(0.12f, 0.3f, high);
}

// 0 güç, 1 gölge rengi, 2 ışık rengi, 3 denge (-1..1; artı: ışık rengi yayılır), 4 geçiş, 5 ten koruma
extern "C" __global__ void renkliTonlama(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float3 c = kvLoad(image, x, y);
    const float luma = fminf(fmaxf(kvLuma(c), 0.0f), 1.0f);
    const float pivot = 0.45f - 0.4f * params.values[3];
    const float width = 0.03f + 0.5f * params.values[4];
    const float t = tonlamaGecis(pivot - width, pivot + width, luma);
    const float3 dark = kvColor(params, 1), bright = kvColor(params, 2);
    float3 tone = make_float3(dark.x + (bright.x - dark.x) * t, dark.y + (bright.y - dark.y) * t, dark.z + (bright.z - dark.z) * t);
    const float gain = luma / fmaxf(kvLuma(tone), 0.02f);
    tone = tonlamaSigdir(make_float3(tone.x * gain, tone.y * gain, tone.z * gain));
    const float amount = params.values[0] * (1.0f - params.values[5] * tonlamaTen(c));
    kvStore(image, x, y, make_float3(c.x + (tone.x - c.x) * amount, c.y + (tone.y - c.y) * amount, c.z + (tone.z - c.z) * amount));
}
