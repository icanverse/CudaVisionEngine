// kivilcim.renk: LUT. Parametreler: 0 LUT, 1 yoğunluk (0-1).

extern "C" __global__ void lutUygula(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y) || !kvHas(params, 0)) return;
    const float3 c = kvLoad(image, x, y);
    const float3 look = kvLut(params, 0, c);
    const float strength = params.values[1];
    kvStore(image, x, y, make_float3(c.x + (look.x - c.x) * strength, c.y + (look.y - c.y) * strength,
                                     c.z + (look.z - c.z) * strength));
}
