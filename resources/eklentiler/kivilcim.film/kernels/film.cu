// kivilcim.film: film greni ve vinyet.
// Sözleşme (kivilcim_eklenti.cuh, derleyici otomatik ekler): KvImage, KvParams, kvPixel, kvLoad, kvStore, kvLuma, kvHash.

__device__ inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

__device__ inline float smoothstepf(float edge0, float edge1, float x) {
    const float t = fminf(fmaxf((x - edge0) / (edge1 - edge0), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// values[0] miktar (0-1), values[1] tane boyutu (px)
extern "C" __global__ void filmGreni(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float amount = params.values[0];
    const float size = fmaxf(params.values[1], 0.5f);

    // Değer gürültüsü: tane boyutundaki hücrelerin köşeleri arasında yumuşak geçiş.
    const float fx = x / size;
    const float fy = y / size;
    const int ix = static_cast<int>(floorf(fx));
    const int iy = static_cast<int>(floorf(fy));
    const float tx = fx - ix;
    const float ty = fy - iy;
    const float top = lerpf(kvHash(ix, iy, 17u), kvHash(ix + 1, iy, 17u), tx);
    const float bottom = lerpf(kvHash(ix, iy + 1, 17u), kvHash(ix + 1, iy + 1, 17u), tx);
    const float noise = lerpf(top, bottom, ty) - 0.5f;

    const float3 color = kvLoad(image, x, y);
    const float luma = fminf(fmaxf(kvLuma(color), 0.0f), 1.0f);
    const float weight = fmaxf(4.0f * luma * (1.0f - luma), 0.25f);   // orta tonlarda daha belirgin
    const float grain = noise * amount * 0.5f * weight;
    kvStore(image, x, y, make_float3(color.x + grain, color.y + grain, color.z + grain));
}

// values[0] miktar (-1..1, artı karartır), values[1] yarıçap, values[2] yumuşaklık
extern "C" __global__ void vinyet(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float amount = params.values[0];
    const float radius = params.values[1];
    const float softness = fmaxf(params.values[2], 0.01f);

    const float u = (x + 0.5f) / image.width - 0.5f;
    const float v = (y + 0.5f) / image.height - 0.5f;
    const float distance = sqrtf(u * u + v * v) * 2.0f;   // köşelerde ~1.41
    const float edge = smoothstepf(radius - softness, radius + softness, distance);
    const float factor = fmaxf(1.0f - amount * edge, 0.0f);

    const float3 color = kvLoad(image, x, y);
    kvStore(image, x, y, make_float3(color.x * factor, color.y * factor, color.z * factor));
}
