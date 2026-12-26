// kivilcim.lens: perspektif, bozulma ve lens profili.
// Çıktı pikselinden kaynağa ters eşleme; bikübik örnekleme. Koordinatlar görüntü merkezinden, yarım köşegene
// bölünmüştür (köşe = 1); satır 0 alt kenar olduğu için y yukarı doğru artar.
// Lens profilinin modelleri Lensfun ile aynıdır (ptlens, poly3, poly5, poly3 TCA, pa); hesap özgündür.

namespace {

__device__ inline float cubicWeight(float x) {      // Catmull-Rom
    x = fabsf(x);
    if (x < 1.0f) return ((1.5f * x - 2.5f) * x) * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

struct Frame {
    float halfWidth, halfHeight, halfDiagonal;      // piksel
    __device__ explicit Frame(const KvImage& image)
        : halfWidth(image.width * 0.5f), halfHeight(image.height * 0.5f),
          halfDiagonal(sqrtf(halfWidth * halfWidth + halfHeight * halfHeight)) {}
    __device__ float2 at(int x, int y) const {
        return make_float2((x + 0.5f - halfWidth) / halfDiagonal, (y + 0.5f - halfHeight) / halfDiagonal);
    }
    __device__ float2 corner(float sx, float sy) const { return make_float2(sx * halfWidth / halfDiagonal, sy * halfHeight / halfDiagonal); }
    __device__ bool inside(float2 p) const {
        return fabsf(p.x) <= halfWidth / halfDiagonal + 1.0e-5f && fabsf(p.y) <= halfHeight / halfDiagonal + 1.0e-5f;
    }
};

// Kaynaktan bikübik okuma; görüntünün dışı siyahtır. Eşleme küçültüyorsa (step > 1) ağırlıklar genişler.
__device__ float3 sampleAt(const KvImage& image, const Frame& frame, float2 p, float step) {
    if (!(fabsf(p.x) < 8.0f) || !(fabsf(p.y) < 8.0f)) return make_float3(0.0f, 0.0f, 0.0f);
    const float x = p.x * frame.halfDiagonal + frame.halfWidth - 0.5f, y = p.y * frame.halfDiagonal + frame.halfHeight - 0.5f;
    // Yarım pikselden uzağı boş sayılır.
    if (x < -0.51f || y < -0.51f || x > image.width - 0.49f || y > image.height - 0.49f) return make_float3(0.0f, 0.0f, 0.0f);
    const float width = fminf(fmaxf(step, 1.0f), 4.0f);
    const int reach = static_cast<int>(ceilf(2.0f * width));
    const int ix = static_cast<int>(floorf(x)), iy = static_cast<int>(floorf(y));
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    float total = 0.0f;
    for (int j = 1 - reach; j <= reach; ++j) {
        const float wy = cubicWeight((iy + j - y) / width);
        if (wy == 0.0f) continue;
        for (int i = 1 - reach; i <= reach; ++i) {
            const float w = wy * cubicWeight((ix + i - x) / width);
            if (w == 0.0f) continue;
            const float3 c = kvLoad(image, ix + i, iy + j);
            sum.x += c.x * w; sum.y += c.y * w; sum.z += c.z * w;
            total += w;
        }
    }
    return make_float3(sum.x / total, sum.y / total, sum.z / total);
}

// Çerçevenin kenarı kaynağın içinde kalacak en büyük ölçek (en geniş görüş).
template <typename Map>
__device__ float coveringScale(const Frame& frame, const Map& map) {
    float low = 0.1f, high = 4.0f;
    for (int step = 0; step < 18; ++step) {
        const float middle = 0.5f * (low + high);
        bool covered = true;
        for (int i = 0; i < 16 && covered; ++i) {
            const float t = (i & 3) * 0.5f - 1.0f;                  // -1, -0.5, 0, 0.5
            const float2 edge = (i >> 2) == 0 ? frame.corner(t, -1.0f) : (i >> 2) == 1 ? frame.corner(1.0f, t)
                              : (i >> 2) == 2 ? frame.corner(-t, 1.0f) : frame.corner(-1.0f, -t);
            float2 source;
            covered = map(make_float2(edge.x * middle, edge.y * middle), source) && frame.inside(source);
        }
        if (covered) low = middle; else high = middle;
    }
    return low;
}

struct Perspective {
    float cosine, sine, vertical, horizontal, stretch;
    __device__ bool operator()(float2 p, float2& out) const {
        const float w = 1.0f + vertical * p.y + horizontal * p.x;
        if (w < 0.05f) return false;
        const float x = p.x / (w * stretch), y = p.y * stretch / w;
        out = make_float2(x * cosine - y * sine, x * sine + y * cosine);
        return true;
    }
};

// Yarıçapa bağlı çarpan: 1 + d0 + d1 r + d2 r² + d3 r³ + d4 r⁴
struct Radial {
    float d[5];
    __device__ bool operator()(float2 p, float2& out) const {
        const float r = sqrtf(p.x * p.x + p.y * p.y);
        const float factor = 1.0f + d[0] + r * (d[1] + r * (d[2] + r * (d[3] + r * d[4])));
        if (factor <= 0.0f) return false;
        out = make_float2(p.x * factor, p.y * factor);
        return true;
    }
};

__device__ inline float stepOf(const Frame& frame, float2 a, float2 b) {
    return hypotf(a.x - b.x, a.y - b.y) * frame.halfDiagonal;
}

template <typename Map>
__device__ bool mapped(const Frame& frame, const Map& map, int x, int y, float scale, float2& source, float& step) {
    const float2 p = frame.at(x, y), right = frame.at(x + 1, y), above = frame.at(x, y + 1);
    float2 a, b;
    if (!map(make_float2(p.x * scale, p.y * scale), source)) return false;
    step = 1.0f;
    if (map(make_float2(right.x * scale, right.y * scale), a) && map(make_float2(above.x * scale, above.y * scale), b)) {
        step = fmaxf(stepOf(frame, source, a), stepOf(frame, source, b));
    }
    return true;
}

__device__ inline float toLinear(float v) {
    return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
}
__device__ inline float toDisplay(float v) {
    return v <= 0.0031308f ? v * 12.92f : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

} // namespace

// dikey, yatay (-100..100), aci (derece, artı: saat yönü), oran (-100..100), olcek (%), kirp
extern "C" __global__ void perspektif(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const Frame frame(image);
    const float angle = params.values[2] * 0.01745329252f;
    const Perspective map{cosf(angle), sinf(angle), params.values[0] * 0.006f, params.values[1] * 0.006f, powf(2.0f, params.values[3] * 0.005f)};
    float scale = params.values[5] > 0.5f ? coveringScale(frame, map) : 1.0f;
    scale /= fmaxf(params.values[4] * 0.01f, 0.01f);
    float2 source;
    float step;
    kvStore(image, x, y, mapped(frame, map, x, y, scale, source, step) ? sampleAt(image, frame, source, step) : make_float3(0.0f, 0.0f, 0.0f));
}

// bozulma (artı: fıçıyı düzeltir), kirmizi, mavi (-100..100), kirp
extern "C" __global__ void bozulma(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const Frame frame(image);
    const Radial map{{0.0f, 0.0f, params.values[0] * -0.003f, 0.0f, 0.0f}};
    const float scale = params.values[3] > 0.5f ? coveringScale(frame, map) : 1.0f;
    float2 p;
    float step;
    if (!mapped(frame, map, x, y, scale, p, step)) {
        kvStore(image, x, y, make_float3(0.0f, 0.0f, 0.0f));
        return;
    }
    const float red = 1.0f + params.values[1] * 0.00005f, blue = 1.0f + params.values[2] * 0.00005f;
    float3 color = sampleAt(image, frame, p, step);
    if (params.values[1] != 0.0f) color.x = sampleAt(image, frame, make_float2(p.x * red, p.y * red), step).x;
    if (params.values[2] != 0.0f) color.z = sampleAt(image, frame, make_float2(p.x * blue, p.y * blue), step).z;
    kvStore(image, x, y, color);
}

// Sıra manifestteki gibidir: 0-2 şiddetler, 3 kirp, 4-6 bilgi (odak, diyafram, çarpan), 7-11 bozulma (yüzde),
// 12-14 kırmızı, 15-17 mavi (binde), 18-20 köşe kararması (r², r⁴, r⁶).
extern "C" __global__ void lensProfili(KvImage image, KvParams params) {
    int x, y;
    if (!kvPixel(image, x, y)) return;
    const Frame frame(image);
    const float* v = params.values;
    Radial map;
    bool bends = false;
    for (int i = 0; i < 5; ++i) {
        map.d[i] = v[7 + i] * 0.01f * v[0];
        bends = bends || map.d[i] != 0.0f;
    }
    const float scale = bends && v[3] > 0.5f ? coveringScale(frame, map) : 1.0f;
    float2 p = frame.at(x, y);
    float step = 1.0f;
    float3 color;
    if (!bends) {
        color = kvLoad(image, x, y);
    } else if (mapped(frame, map, x, y, scale, p, step)) {
        color = sampleAt(image, frame, p, step);
    } else {
        kvStore(image, x, y, make_float3(0.0f, 0.0f, 0.0f));
        return;
    }
    const float r2 = p.x * p.x + p.y * p.y, r = sqrtf(r2);
    const float red = 1.0f + (v[12] + v[13] * r + v[14] * r2) * 0.001f * v[1];
    const float blue = 1.0f + (v[15] + v[16] * r + v[17] * r2) * 0.001f * v[1];
    if (red != 1.0f) color.x = sampleAt(image, frame, make_float2(p.x * red, p.y * red), step).x;
    if (blue != 1.0f) color.z = sampleAt(image, frame, make_float2(p.x * blue, p.y * blue), step).z;

    const float falloff = 1.0f + (v[18] + (v[19] + v[20] * r2) * r2) * r2;
    if (falloff != 1.0f && v[2] > 0.0f) {
        const float gain = powf(1.0f / fminf(fmaxf(falloff, 0.05f), 4.0f), v[2]);    // doğrusal ışıkta
        color.x = toDisplay(toLinear(fmaxf(color.x, 0.0f)) * gain);
        color.y = toDisplay(toLinear(fmaxf(color.y, 0.0f)) * gain);
        color.z = toDisplay(toLinear(fmaxf(color.z, 0.0f)) * gain);
    }
    kvStore(image, x, y, color);
}
