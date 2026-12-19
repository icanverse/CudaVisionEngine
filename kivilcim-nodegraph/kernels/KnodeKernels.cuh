#ifndef KIVILCIM_NODEGRAPH_KERNELS_KNODEKERNELS_CUH
#define KIVILCIM_NODEGRAPH_KERNELS_KNODEKERNELS_CUH

// =========================================================================
// Knode bağlam çekirdekleri (yalnızca NVRTC)
//   Üretilen kaynakta knodeEvaluate()'ten SONRA eklenir. Her bağlam yüzey
//   bilgisini doldurur, grafiği değerlendirir ve sonucu birleştirir:
//   - knodePreview : editör önizlemesi (küre / küp / düzlem, üst satır önce)
//   - knodeImage   : görsel katmanı (RGBA float, satır 0 alt kenar; derinlik
//                    fiziksel katmandan, aynı satır düzeninde)
//   - knodeImageLayer : materyal katmanı: sonuç RGBA8 (alfa = opaklık × maske),
//                    çalışma alanı onu katman olarak birleştirir
//   - knodeSurface : 3D ray tracer'ın G-tamponu (KnodeSurface dizisi)
//   Ortak imza parçası: p = parametre tamponu, time = saniye, probe = önizlenen
//   çıkış (-1: materyal çıkışı).
// =========================================================================

__device__ KnodeResult knodeEvaluate(const KnodeSurface& s, const float* p, float time, int probe);

KN_DEVICE float3 kn_rotateY(float3 v, float angle) {
    const float c = cosf(angle), s = sinf(angle);
    return make_float3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}
KN_DEVICE float3 kn_rotateX(float3 v, float angle) {
    const float c = cosf(angle), s = sinf(angle);
    return make_float3(v.x, c * v.y - s * v.z, s * v.y + c * v.z);
}

KN_DEVICE float4 kn_compose(const KnodeResult& r, float light) {
    float3 c = r.raw ? r.color : kn_add(kn_multiply(r.color, kn_splat(light)), r.emission);
    return make_float4(kn_clamp01(c.x), kn_clamp01(c.y), kn_clamp01(c.z), r.raw ? 1.0f : r.opacity);
}

// Önizleme kamerası: dik izdüşüm, +z'ye bakar. Işık sabit (sol üst önden).
// shape: 0 küre, 1 küp, 2 düzlem. angle: nesnenin y ekseni dönüşü (radyan).
// (u, v): pikselin içindeki örnek noktası (-1..1 ekran, y yukarı). Sonuç önceden
// alfayla çarpılmış renk + kapsama; ıskalarsa sıfır.
KN_DEVICE float4 kn_previewSample(float px, float py, const float* p, float time, int probe, int shape, float angle) {
    const float3 origin = make_float3(px, py, -4.0f);
    const float3 direction = make_float3(0.0f, 0.0f, 1.0f);
    const float tilt = 0.45f;

    // Işın nesne uzayına: önce eğim (x), sonra dönüş (y) geri alınır.
    const float3 o = kn_rotateY(kn_rotateX(origin, -tilt), -angle);
    const float3 d = kn_rotateY(kn_rotateX(direction, -tilt), -angle);

    float t = -1.0f;
    float3 localNormal = make_float3(0.0f, 0.0f, -1.0f);
    float2 uv = make_float2(0.0f, 0.0f);
    if (shape == 0) {
        const float b = kn_dot(o, d);
        const float c = kn_dot(o, o) - 1.0f;
        const float h = b * b - c;
        if (h >= 0.0f) {
            t = -b - sqrtf(h);
            const float3 hit = kn_add(o, make_float3(d.x * t, d.y * t, d.z * t));
            localNormal = kn_normalize(hit);
            uv = make_float2(0.5f + atan2f(hit.z, hit.x) / 6.2831853f, 0.5f - asinf(fmaxf(-1.0f, fminf(1.0f, hit.y))) / 3.1415927f);
        }
    } else if (shape == 1) {
        const float half = 0.75f;
        float tNear = -1e20f, tFar = 1e20f;
        int axis = 0;
        float sign = 1.0f;
        const float oc[3] = {o.x, o.y, o.z};
        const float dc[3] = {d.x, d.y, d.z};
        bool hit = true;
        for (int i = 0; i < 3 && hit; ++i) {
            if (fabsf(dc[i]) < 1e-8f) { if (fabsf(oc[i]) > half) hit = false; continue; }
            float t1 = (-half - oc[i]) / dc[i], t2 = (half - oc[i]) / dc[i];
            float s = -1.0f;
            if (t1 > t2) { const float tmp = t1; t1 = t2; t2 = tmp; s = 1.0f; }
            if (t1 > tNear) { tNear = t1; axis = i; sign = s; }
            if (t2 < tFar) tFar = t2;
            if (tNear > tFar) hit = false;
        }
        if (hit && tFar > 0.0f) {
            t = tNear;
            localNormal = make_float3(axis == 0 ? sign : 0.0f, axis == 1 ? sign : 0.0f, axis == 2 ? sign : 0.0f);
            const float3 q = kn_add(o, make_float3(d.x * t, d.y * t, d.z * t));
            const float a = axis == 0 ? q.z : q.x, bb = axis == 1 ? q.z : q.y;
            uv = make_float2(a / (2.0f * half) + 0.5f, bb / (2.0f * half) + 0.5f);
        }
    } else {
        // y = 0 düzlemi (yer), kenarı 2.4
        if (fabsf(d.y) > 1e-6f) {
            const float tp = -o.y / d.y;
            const float3 q = kn_add(o, make_float3(d.x * tp, d.y * tp, d.z * tp));
            if (tp > 0.0f && fabsf(q.x) <= 1.2f && fabsf(q.z) <= 1.2f) {
                t = tp;
                localNormal = make_float3(0.0f, o.y > 0.0f ? 1.0f : -1.0f, 0.0f);
                uv = make_float2(q.x / 2.4f + 0.5f, q.z / 2.4f + 0.5f);
            }
        }
    }
    if (t < 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    KnodeSurface s;
    s.position = kn_add(o, make_float3(d.x * t, d.y * t, d.z * t));        // nesne uzayı: desen nesneyle döner
    s.normal = kn_rotateX(kn_rotateY(localNormal, angle), tilt);              // dünya
    s.view = make_float3(0.0f, 0.0f, -1.0f);
    s.objectPosition = make_float3(0.0f, 0.0f, 0.0f);
    s.inputColor = make_float3(0.8f, 0.8f, 0.8f);
    s.uv = uv;
    s.depth = t;
    const float3 lightDirection = kn_normalize(make_float3(-0.5f, 0.7f, -0.6f));
    s.light = 0.15f + 0.85f * kn_clamp01(kn_dot(s.normal, lightDirection));

    const float4 c = kn_compose(knodeEvaluate(s, p, time, probe), s.light);
    return make_float4(c.x * c.w, c.y * c.w, c.z * c.w, c.w);
}

// Önizleme: piksel başına 4 örnek (döndürülmüş ızgara) — kenarlar ve ince desenler
// yumuşak. Çıktı üst satır önce, düz (çarpılmamış) alfa; nesnenin dışı saydam.
extern "C" __global__ void knodePreview(float4* out, int width, int height, const float* p, float time, int probe,
                                        int shape, float angle) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float scale = 1.25f;
    const float aspect = (float)width / (float)height;
    const float offsets[4][2] = {{0.375f, 0.125f}, {0.875f, 0.375f}, {0.125f, 0.625f}, {0.625f, 0.875f}};
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < 4; ++i) {
        const float px = ((x + offsets[i][0]) / width * 2.0f - 1.0f) * scale * aspect;
        const float py = (1.0f - (y + offsets[i][1]) / height * 2.0f) * scale;
        const float4 sample = kn_previewSample(px, py, p, time, probe, shape, angle);
        sum = make_float4(sum.x + sample.x, sum.y + sample.y, sum.z + sample.z, sum.w + sample.w);
    }
    const float alpha = sum.w * 0.25f;
    out[y * width + x] = alpha > 0.0f ? make_float4(sum.x / sum.w, sum.y / sum.w, sum.z / sum.w, alpha)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// Görsel bağlamı: in / out RGBA float (0-1), satır 0 alt kenar. depth: fiziksel
// katman (0 uzak, 1 yakın; satır 0 alt kenar, depthWidth × depthHeight) ya da
// nullptr. Işık uygulanmaz (renk + ışıma); opaklık kadar girdiye karıştırılır.
extern "C" __global__ void knodeImage(const float4* in, float4* out, int width, int height, const float* depth,
                                      int depthWidth, int depthHeight, float relief, const float* p, float time, int probe) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float u = (x + 0.5f) / width;
    const float v = (y + 0.5f) / height;
    float d = 0.0f, dx = 0.0f, dy = 0.0f;
    if (depth != nullptr && depthWidth > 1 && depthHeight > 1) {
        const auto sample = [&](float su, float sv) {
            const float fx = fminf(fmaxf(su * depthWidth - 0.5f, 0.0f), depthWidth - 1.0f);
            const float fy = fminf(fmaxf(sv * depthHeight - 0.5f, 0.0f), depthHeight - 1.0f);
            const int x0 = (int)fx, y0 = (int)fy;
            const int x1 = min(x0 + 1, depthWidth - 1), y1 = min(y0 + 1, depthHeight - 1);
            const float ax = fx - x0, ay = fy - y0;
            const float top = depth[y0 * depthWidth + x0] * (1.0f - ax) + depth[y0 * depthWidth + x1] * ax;
            const float bottom = depth[y1 * depthWidth + x0] * (1.0f - ax) + depth[y1 * depthWidth + x1] * ax;
            return top * (1.0f - ay) + bottom * ay;
        };
        d = sample(u, v);
        const float eu = 1.0f / depthWidth, ev = 1.0f / depthHeight;
        dx = (sample(u + eu, v) - sample(u - eu, v)) * 0.5f * depthWidth;
        dy = (sample(u, v + ev) - sample(u, v - ev)) * 0.5f * depthHeight;
    }

    const float aspect = (float)width / (float)height;
    const float4 source = in[y * width + x];
    KnodeSurface s;
    s.position = make_float3(u * aspect, v, d * relief);
    s.normal = kn_normalize(make_float3(-dx * relief, -dy * relief, 1.0f));
    s.view = make_float3(0.0f, 0.0f, 1.0f);
    s.objectPosition = make_float3(aspect * 0.5f, 0.5f, 0.0f);
    s.inputColor = make_float3(source.x, source.y, source.z);
    s.uv = make_float2(u, v);
    s.depth = d;
    s.light = kn_clamp01(kn_dot(s.normal, kn_normalize(make_float3(-0.4f, 0.5f, 0.75f))));

    const KnodeResult r = knodeEvaluate(s, p, time, probe);
    const float3 c = r.raw ? r.color : kn_add(r.color, r.emission);
    const float amount = r.raw ? 1.0f : r.opacity;
    out[y * width + x] = make_float4(kn_clamp01(source.x + (c.x - source.x) * amount),
                                     kn_clamp01(source.y + (c.y - source.y) * amount),
                                     kn_clamp01(source.z + (c.z - source.z) * amount), source.w);
}

// Materyal katmanı. in: o ana kadarki birleşim (RGBA float 0-1, satır 0 alt kenar);
// out: RGBA8, renk = materyalin sonucu (renk + ışıma), alfa = materyal opaklığı ×
// maske (mask nullptr: tamamı). depth nullptr: düz izdüşüm (derinlik 0, normal ekrana
// dik); değilse fiziksel katman (derinliğe sarılı). Desen (u, v) merkez etrafında
// kaydırılır (offset), döndürülür (rotation, radyan) ve ölçeklenir (scale > 1 büyütür).
extern "C" __global__ void knodeImageLayer(const float4* in, uchar4* out, int width, int height, const unsigned char* mask,
                                           const float* depth, int depthWidth, int depthHeight, float relief, float scale,
                                           float rotation, float offsetX, float offsetY, const float* p, float time, int probe) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const int index = y * width + x;

    const float coverage = mask != nullptr ? mask[index] / 255.0f : 1.0f;
    if (coverage <= 0.0f) {
        out[index] = make_uchar4(0, 0, 0, 0);
        return;
    }

    const float u = (x + 0.5f) / width;
    const float v = (y + 0.5f) / height;
    float d = 0.0f, dx = 0.0f, dy = 0.0f;
    if (depth != nullptr && depthWidth > 1 && depthHeight > 1) {
        const auto sample = [&](float su, float sv) {
            const float fx = fminf(fmaxf(su * depthWidth - 0.5f, 0.0f), depthWidth - 1.0f);
            const float fy = fminf(fmaxf(sv * depthHeight - 0.5f, 0.0f), depthHeight - 1.0f);
            const int x0 = (int)fx, y0 = (int)fy;
            const int x1 = min(x0 + 1, depthWidth - 1), y1 = min(y0 + 1, depthHeight - 1);
            const float ax = fx - x0, ay = fy - y0;
            const float top = depth[y0 * depthWidth + x0] * (1.0f - ax) + depth[y0 * depthWidth + x1] * ax;
            const float bottom = depth[y1 * depthWidth + x0] * (1.0f - ax) + depth[y1 * depthWidth + x1] * ax;
            return top * (1.0f - ay) + bottom * ay;
        };
        d = sample(u, v);
        const float eu = 1.0f / depthWidth, ev = 1.0f / depthHeight;
        dx = (sample(u + eu, v) - sample(u - eu, v)) * 0.5f * depthWidth;
        dy = (sample(u, v + ev) - sample(u, v - ev)) * 0.5f * depthHeight;
    }

    // Desen koordinatı: merkez etrafında kaydır, döndür, ölçekle.
    const float aspect = (float)width / (float)height;
    const float safeScale = fmaxf(scale, 1e-4f);
    const float cx = (u - 0.5f - offsetX) * aspect, cy = v - 0.5f - offsetY;
    const float c = cosf(-rotation), s = sinf(-rotation);
    const float qx = (c * cx - s * cy) / safeScale, qy = (s * cx + c * cy) / safeScale;

    const float4 source = in[index];
    KnodeSurface surface;
    surface.position = make_float3(qx + 0.5f * aspect, qy + 0.5f, d * relief / safeScale);
    surface.normal = kn_normalize(make_float3(-dx * relief / aspect, -dy * relief, 1.0f));
    surface.view = make_float3(0.0f, 0.0f, 1.0f);
    surface.objectPosition = make_float3(0.5f * aspect, 0.5f, 0.0f);
    surface.inputColor = make_float3(source.x, source.y, source.z);
    surface.uv = make_float2(qx / aspect + 0.5f, qy + 0.5f);
    surface.depth = d;
    surface.light = kn_clamp01(kn_dot(surface.normal, kn_normalize(make_float3(-0.4f, 0.5f, 0.75f))));

    const KnodeResult r = knodeEvaluate(surface, p, time, probe);
    const float3 color = r.raw ? r.color : kn_add(r.color, r.emission);
    const float alpha = (r.raw ? 1.0f : r.opacity) * coverage;
    out[index] = make_uchar4((unsigned char)(kn_clamp01(color.x) * 255.0f + 0.5f), (unsigned char)(kn_clamp01(color.y) * 255.0f + 0.5f),
                             (unsigned char)(kn_clamp01(color.z) * 255.0f + 0.5f), (unsigned char)(kn_clamp01(alpha) * 255.0f + 0.5f));
}

// 3D bağlamı: ray tracer'ın doldurduğu G-tamponu. Sonuç RGBA (ışık × renk + ışıma).
extern "C" __global__ void knodeSurface(const KnodeSurface* surfaces, float4* out, int count, const float* p, float time,
                                        int probe) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const KnodeSurface s = surfaces[i];
    out[i] = kn_compose(knodeEvaluate(s, p, time, probe), s.light);
}

#endif // KIVILCIM_NODEGRAPH_KERNELS_KNODEKERNELS_CUH
