// kivilcim.renk: bir rengi başka bir renge çevirir (HSV; piksel ile seçilen renk arasındaki fark korunur).

__device__ inline float gecis(float edge0, float edge1, float x) {
    const float t = fminf(fmaxf((x - edge0) / fmaxf(edge1 - edge0, 1e-5f), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// x: ton (derece), y: doygunluk, z: değer
__device__ inline float3 toHsv(float3 c) {
    const float high = fmaxf(c.x, fmaxf(c.y, c.z));
    const float chroma = high - fminf(c.x, fminf(c.y, c.z));
    if (chroma < 1e-6f || high < 1e-6f) return make_float3(0.0f, 0.0f, high);
    float hue;
    if (high == c.x) hue = (c.y - c.z) / chroma;
    else if (high == c.y) hue = 2.0f + (c.z - c.x) / chroma;
    else hue = 4.0f + (c.x - c.y) / chroma;
    if (hue < 0.0f) hue += 6.0f;
    return make_float3(hue * 60.0f, chroma / high, high);
}

__device__ inline float hsvChannel(float shift, float hue, float s, float v) {
    float k = shift + hue / 60.0f;
    k -= 6.0f * floorf(k / 6.0f);
    return v - v * s * fmaxf(fminf(fminf(k, 4.0f - k), 1.0f), 0.0f);
}

// 0 kaynak renk, 1 hedef renk, 2 tolerans (derece), 3 yumuşaklık (0-1), 4 güç (0-1)
extern "C" __global__ void renkDegistir(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float3 c = kvLoad(image, x, y);
    const float3 p = toHsv(c);
    const float3 from = toHsv(kvColor(params, 0));
    const float3 to = toHsv(kvColor(params, 1));
    const float reach = fmaxf(params.values[2], 1.0f);
    const float inner = reach * (1.0f - fminf(fmaxf(params.values[3], 0.02f), 1.0f));

    // Kaynak ne kadar renkliyse ton, ne kadar griyse doygunluk ve parlaklık yakınlığı belirler.
    const float colored = gecis(0.08f, 0.2f, from.y);
    float turn = fabsf(p.x - from.x);
    if (turn > 180.0f) turn = 360.0f - turn;
    const float byHue = (1.0f - gecis(inner, reach, turn)) * gecis(0.06f, 0.22f, p.y) * gecis(0.02f, 0.1f, p.z);
    const float away = sqrtf((p.y - from.y) * (p.y - from.y) + (p.z - from.z) * (p.z - from.z)) * 100.0f;
    const float byGray = 1.0f - gecis(inner, reach, away);
    const float weight = (byGray + (byHue - byGray) * colored) * fminf(fmaxf(params.values[4], 0.0f), 1.0f);
    if (weight <= 0.0f) {
        kvStore(image, x, y, c);
        return;
    }

    // Gölge ve kıvrımlar kalır: ton farkı, doygunluk oranı ve parlaklık oranı taşınır.
    float difference = p.x - from.x;
    if (difference > 180.0f) difference -= 360.0f;
    if (difference < -180.0f) difference += 360.0f;
    // Geniş toleransta uçtaki tonlar hedeften uzaklaşmasın (yeşil → kırmızı, turuncuya kaçmaz).
    const float hue = to.x + difference * fminf(12.0f / reach, 1.0f) * colored + 360.0f;
    const float scaled = p.y * to.y / fmaxf(from.y, 0.08f);
    const float s = fminf(to.y + (scaled - to.y) * colored, 1.0f);
    const float v = p.z * fminf(to.z / fmaxf(from.z, 0.05f), 4.0f);
    float3 r = make_float3(hsvChannel(5.0f, hue, s, v), hsvChannel(3.0f, hue, s, v), hsvChannel(1.0f, hue, s, v));
    kvStore(image, x, y, make_float3(c.x + (r.x - c.x) * weight, c.y + (r.y - c.y) * weight, c.z + (r.z - c.z) * weight));
}
