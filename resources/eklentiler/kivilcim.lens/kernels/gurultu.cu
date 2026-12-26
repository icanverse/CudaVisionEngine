// kivilcim.lens: gürültü azaltma. Parlaklıkta yerel olmayan ortalama (NLM, yama + arama penceresi),
// renkte geniş ve seyrek komşuluk; iki bileşen ayrı süzülür.

namespace {

struct Ycc { float y, cb, cr; };

__device__ inline Ycc toYcc(float3 c) {
    const float y = 0.299f * c.x + 0.587f * c.y + 0.114f * c.z;
    return {y, c.z - y, c.x - y};
}

constexpr int SEARCH = 4;
constexpr int COLOR_SAMPLES = 48;

} // namespace

// parlaklik, ayrinti, renk (0-100)
extern "C" __global__ void gurultu(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const float luminance = params.values[0] * 0.01f, detail = params.values[1] * 0.01f, chroma = params.values[2] * 0.01f;
    const Ycc center = toYcc(kvLoad(image, x, y));
    Ycc result = center;

    if (luminance > 0.0f) {
        // Merkez yaması bir kez okunur.
        float patch[9];
        for (int j = -1; j <= 1; ++j) {
            for (int i = -1; i <= 1; ++i) patch[(j + 1) * 3 + i + 1] = toYcc(kvLoad(image, x + i, y + j)).y;
        }
        const float strength = luminance * 0.16f * (1.0f - 0.7f * detail);
        const float inverse = 1.0f / (strength * strength + 1.0e-7f);
        float sum = 0.0f, total = 0.0f;
        for (int dy = -SEARCH; dy <= SEARCH; ++dy) {
            for (int dx = -SEARCH; dx <= SEARCH; ++dx) {
                float distance = 0.0f, value = 0.0f;
                for (int j = -1; j <= 1; ++j) {
                    for (int i = -1; i <= 1; ++i) {
                        const float other = toYcc(kvLoad(image, x + dx + i, y + dy + j)).y;
                        const float d = other - patch[(j + 1) * 3 + i + 1];
                        distance += d * d;
                        if (i == 0 && j == 0) value = other;
                    }
                }
                const float weight = expf(-distance / 9.0f * inverse * 2.0f) * expf(-(dx * dx + dy * dy) / 18.0f);
                sum += value * weight;
                total += weight;
            }
        }
        result.y = sum / total;
    }

    if (chroma > 0.0f) {
        // Altın açılı sarmal: renk lekeleri büyüktür, geniş yarıçap az örnekle taranır.
        const float radius = 3.0f + 21.0f * chroma;
        const float colorScale = 1.0f / (2.0f * (0.02f + 0.13f * chroma) * (0.02f + 0.13f * chroma));
        const float lightScale = 1.0f / (2.0f * 0.12f * 0.12f);
        const float turn = kvHash(x, y, 5u) * 6.2831853f;
        // Ağırlıklar merkezin 3×3 ortalamasına göre: tek pikselin kendi gürültüsü ölçüt olmasın.
        Ycc guide = {0.0f, 0.0f, 0.0f};
        for (int j = -1; j <= 1; ++j) {
            for (int i = -1; i <= 1; ++i) {
                const Ycc c = toYcc(kvLoad(image, x + i, y + j));
                guide.y += c.y / 9.0f; guide.cb += c.cb / 9.0f; guide.cr += c.cr / 9.0f;
            }
        }
        float cb = guide.cb, cr = guide.cr, total = 1.0f;
        for (int k = 0; k < COLOR_SAMPLES; ++k) {
            const float distance = radius * sqrtf((k + 0.5f) / COLOR_SAMPLES), angle = turn + k * 2.39996323f;
            const Ycc c = toYcc(kvLoad(image, x + static_cast<int>(roundf(distance * cosf(angle))), y + static_cast<int>(roundf(distance * sinf(angle)))));
            const float db = c.cb - guide.cb, dr = c.cr - guide.cr, dl = c.y - guide.y;
            const float weight = expf(-(db * db + dr * dr) * colorScale - dl * dl * lightScale);
            cb += c.cb * weight; cr += c.cr * weight;
            total += weight;
        }
        const float amount = fminf(chroma * 4.0f, 1.0f);
        result.cb += (cb / total - result.cb) * amount;
        result.cr += (cr / total - result.cr) * amount;
    }
    const float red = result.cr + result.y, blue = result.cb + result.y;
    kvStore(image, x, y, make_float3(red, (result.y - 0.299f * red - 0.114f * blue) / 0.587f, blue));
}
