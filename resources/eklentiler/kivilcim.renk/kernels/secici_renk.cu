// kivilcim.renk: seçilen renk kalır, gerisi siyah beyaz olur.

__device__ inline float seciciGecis(float edge0, float edge1, float x) {
    const float t = fminf(fmaxf((x - edge0) / fmaxf(edge1 - edge0, 1e-5f), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// x: ton (derece), y: doygunluk
__device__ inline float2 seciciTon(float3 c) {
    const float high = fmaxf(c.x, fmaxf(c.y, c.z)), chroma = high - fminf(c.x, fminf(c.y, c.z));
    if (chroma < 1e-6f || high < 1e-6f) return make_float2(0.0f, 0.0f);
    float hue = high == c.x ? (c.y - c.z) / chroma : high == c.y ? 2.0f + (c.z - c.x) / chroma : 4.0f + (c.x - c.y) / chroma;
    if (hue < 0.0f) hue += 6.0f;
    return make_float2(hue * 60.0f, chroma / high);
}

// 0 güç, 1 kalan renk, 2 tolerans (derece), 3 geçiş
extern "C" __global__ void seciciRenk(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float3 c = kvLoad(image, x, y);
    const float2 pixel = seciciTon(c), kept = seciciTon(kvColor(params, 1));
    float turn = fabsf(pixel.x - kept.x);               // ton çemberdir: 350° ile 10° yakındır
    if (turn > 180.0f) turn = 360.0f - turn;
    const float reach = fmaxf(params.values[2], 1.0f);
    const float inner = reach * (1.0f - fminf(fmaxf(params.values[3], 0.02f), 1.0f));
    // Soluk renklerin tonu güvenilmez ve ten çoğu zaman kırmızıya yakındır: doygunluk azaldıkça tolerans daralır.
    const float trust = seciciGecis(0.12f, 0.55f * fminf(kept.y + 0.25f, 1.0f), pixel.y);
    const float weight = (1.0f - seciciGecis(inner, reach, turn)) * trust;
    const float luma = kvLuma(c), amount = params.values[0] * (1.0f - weight);
    kvStore(image, x, y, make_float3(c.x + (luma - c.x) * amount, c.y + (luma - c.y) * amount, c.z + (luma - c.z) * amount));
}
