// kivilcim.renk: seviyeler.
// Parametreler 4 grup (RGB, kırmızı, yeşil, mavi) × 5: siyah, orta ton (gama), beyaz, çıkış siyahı, çıkış
// beyazı; 0-255 ölçeğinde. Önce kanalın kendi seviyesi, sonra RGB uygulanır.

__device__ inline float levelsOf(const float* p, float value) {
    if (p[0] == 0.0f && p[1] == 1.0f && p[2] == 255.0f && p[3] == 0.0f && p[4] == 255.0f) return value;
    const float black = p[0] / 255.0f;
    const float white = fmaxf(p[2] / 255.0f, black + 1.0f / 255.0f);
    const float t = fminf(fmaxf((value - black) / (white - black), 0.0f), 1.0f);
    const float mid = p[1] == 1.0f ? t : powf(t, 1.0f / fmaxf(p[1], 0.01f));
    return p[3] / 255.0f + mid * (p[4] - p[3]) / 255.0f;
}

extern "C" __global__ void seviyeler(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float3 color = kvLoad(image, x, y);
    kvStore(image, x, y, make_float3(levelsOf(params.values, levelsOf(params.values + 5, color.x)),
                                     levelsOf(params.values, levelsOf(params.values + 10, color.y)),
                                     levelsOf(params.values, levelsOf(params.values + 15, color.z))));
}
