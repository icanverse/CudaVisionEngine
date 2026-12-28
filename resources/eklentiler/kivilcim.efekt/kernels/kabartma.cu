// kivilcim.efekt: kabartma. Parlaklık yükseklik sayılır, seçilen yönden aydınlatılır.

__device__ inline float heightAt(const KvImage& image, float x, float y) {
    const int ix = static_cast<int>(floorf(x)), iy = static_cast<int>(floorf(y));
    const float tx = x - ix, ty = y - iy;
    const float a = kvLuma(kvLoad(image, ix, iy)), b = kvLuma(kvLoad(image, ix + 1, iy));
    const float c = kvLuma(kvLoad(image, ix, iy + 1)), d = kvLuma(kvLoad(image, ix + 1, iy + 1));
    return (a + (b - a) * tx) * (1.0f - ty) + (c + (d - c) * tx) * ty;
}

// 0 miktar, 1 yön (derece: 0 sağ, 90 yukarı), 2 kalınlık (uzun kenarı 2000 px görüntüde piksel), 3 gri zemin (0/1)
extern "C" __global__ void kabartma(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float angle = params.values[1] * 3.14159265f / 180.0f;
    // Önizleme ile tam çözünürlük aynı görünsün: kalınlık görüntünün boyutuyla ölçeklenir.
    const float reach = fmaxf(params.values[2] * max(image.width, image.height) / 2000.0f, 0.5f);
    const float dx = cosf(angle) * reach, dy = sinf(angle) * reach;   // satır 0 alt kenar: artı y yukarı
    const float slope = heightAt(image, x - dx, y - dy) - heightAt(image, x + dx, y + dy);
    const float light = slope * params.values[0];
    const float3 c = kvLoad(image, x, y);
    if (params.values[3] >= 0.5f) kvStore(image, x, y, make_float3(0.5f + light, 0.5f + light, 0.5f + light));
    else kvStore(image, x, y, make_float3(c.x + light, c.y + light, c.z + light));
}
