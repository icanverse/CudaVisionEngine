// kivilcim.renk: karartma ve renk azaltma (öznenin dışına maskeyle uygulanır).

// 0 karartma, 1 renk azaltma
extern "C" __global__ void odakVurgusu(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float3 c = kvLoad(image, x, y);
    const float luma = kvLuma(c), fade = params.values[1];
    const float gain = 1.0f - 0.92f * params.values[0];
    // Açık yerler biraz daha çok kısılır: parlak arka plan özneyle yarışmasın.
    const float scale = gain * (1.0f - 0.25f * params.values[0] * luma * luma);
    kvStore(image, x, y, make_float3((c.x + (luma - c.x) * fade) * scale, (c.y + (luma - c.y) * fade) * scale, (c.z + (luma - c.z) * fade) * scale));
}
