#include "../../include/Kernels/LayerComposite.cuh"

__global__ void initializeCompositeFromRgb(const float* d_rgb, float* d_rgba, int width, int height, int rgbChannels, float alpha) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int pixel = dx + dy * width;
        unsigned int source = pixel * rgbChannels;
        unsigned int target = pixel * 4;

        d_rgba[target]     = d_rgb[source];
        d_rgba[target + 1] = d_rgb[source + 1];
        d_rgba[target + 2] = d_rgb[source + 2];
        d_rgba[target + 3] = alpha;
    }
}

namespace {

__device__ __forceinline__ void compositePixel(float* backdrop, const float* source, float sourceAlpha, const unsigned char* d_mask,
                                               size_t pixel, int x, int y, float opacity, int blendMode, bool keepAlpha) {
    float amount = sourceAlpha * opacity;
    if (d_mask != nullptr) amount *= d_mask[pixel] * (1.0f / 255.0f);
    if (blendMode == LAYER_BLEND_DISSOLVE) amount = BlendMath::grain(x, y) < amount ? 1.0f : 0.0f;
    BlendMath::over(backdrop, source, amount, blendMode, keepAlpha);
}

} // namespace

__global__ void compositeLayerRgba8(float* d_rgba, const unsigned char* d_layer, const unsigned char* d_mask, int width, int height,
                                    float opacity, int blendMode, bool keepAlpha) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const size_t pixel = static_cast<size_t>(y) * width + x;
    const unsigned char* layer = d_layer + pixel * 4;
    if (layer[3] == 0) return;
    const float source[3] = {layer[0] / 255.0f, layer[1] / 255.0f, layer[2] / 255.0f};
    compositePixel(d_rgba + pixel * 4, source, layer[3] / 255.0f, d_mask, pixel, x, y, opacity, blendMode, keepAlpha);
}

__global__ void compositeLayerRgbaFloat(float* d_rgba, const float* d_layer, const unsigned char* d_mask, int width, int height,
                                        float opacity, int blendMode, bool keepAlpha) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const size_t pixel = static_cast<size_t>(y) * width + x;
    const float* layer = d_layer + pixel * 4;
    compositePixel(d_rgba + pixel * 4, layer, layer[3], d_mask, pixel, x, y, opacity, blendMode, keepAlpha);
}

__global__ void mixRgbaByMask(float* d_after, const float* d_before, const unsigned char* d_mask, int width, int height, float opacity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const size_t pixel = static_cast<size_t>(y) * width + x;
    const float amount = d_mask != nullptr ? opacity * d_mask[pixel] * (1.0f / 255.0f) : opacity;
    if (amount >= 1.0f) return;
    float* after = d_after + pixel * 4;
    const float* before = d_before + pixel * 4;
    const float afterWeight = after[3] * amount;
    const float beforeWeight = before[3] * (1.0f - amount);
    const float alpha = afterWeight + beforeWeight;
    for (int c = 0; c < 3; ++c) {
        after[c] = alpha > 0.0f ? (after[c] * afterWeight + before[c] * beforeWeight) / alpha : before[c];
    }
    after[3] = alpha;
}

__global__ void scaleAlphaByMaskFloat(float* d_rgba, const unsigned char* d_mask, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t pixel = static_cast<size_t>(y) * width + x;
    d_rgba[pixel * 4 + 3] *= d_mask[pixel] * (1.0f / 255.0f);
}

__global__ void copyRgbaToRgb(const float* d_rgba, float* d_rgb, int width, int height, int rgbChannels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t pixel = static_cast<size_t>(y) * width + x;
    for (int c = 0; c < 3; ++c) d_rgb[pixel * rgbChannels + c] = d_rgba[pixel * 4 + c];
}

__global__ void copyRgbToRgbaKeepAlpha(const float* d_rgb, float* d_rgba, int width, int height, int rgbChannels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t pixel = static_cast<size_t>(y) * width + x;
    for (int c = 0; c < 3; ++c) d_rgba[pixel * 4 + c] = fminf(1.0f, fmaxf(0.0f, d_rgb[pixel * rgbChannels + c]));
}

__global__ void packRgba8(const float* d_rgba, unsigned char* d_rgba8, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t index = (static_cast<size_t>(y) * width + x) * 4;
    for (int c = 0; c < 4; ++c) {
        d_rgba8[index + c] = static_cast<unsigned char>(fminf(1.0f, fmaxf(0.0f, d_rgba[index + c])) * 255.0f + 0.5f);
    }
}

__global__ void resizeMask8(const unsigned char* d_src, int srcWidth, int srcHeight, unsigned char* d_dst, int dstWidth, int dstHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstWidth || y >= dstHeight) return;

    const float scaleX = static_cast<float>(srcWidth) / dstWidth;
    const float scaleY = static_cast<float>(srcHeight) / dstHeight;
    float sum = 0.0f;
    float weightSum = 0.0f;
    const auto accumulate = [&](int sx, int sy, float weight) {
        sum += d_src[static_cast<size_t>(sy) * srcWidth + sx] * weight;
        weightSum += weight;
    };
    if (scaleX > 1.0f || scaleY > 1.0f) {   // resizeRgba8 ile aynı: alan ortalaması
        const float x0 = x * scaleX, x1 = (x + 1) * scaleX;
        const float y0 = y * scaleY, y1 = (y + 1) * scaleY;
        const int ix1 = min(static_cast<int>(ceilf(x1)), srcWidth);
        const int iy1 = min(static_cast<int>(ceilf(y1)), srcHeight);
        for (int sy = static_cast<int>(floorf(y0)); sy < iy1; ++sy) {
            const float wy = fminf(y1, sy + 1.0f) - fmaxf(y0, static_cast<float>(sy));
            for (int sx = static_cast<int>(floorf(x0)); sx < ix1; ++sx) {
                const float wx = fminf(x1, sx + 1.0f) - fmaxf(x0, static_cast<float>(sx));
                if (wx > 0.0f && wy > 0.0f) accumulate(sx, sy, wx * wy);
            }
        }
    } else {
        const float fx = fminf(fmaxf((x + 0.5f) * scaleX - 0.5f, 0.0f), srcWidth - 1.0f);
        const float fy = fminf(fmaxf((y + 0.5f) * scaleY - 0.5f, 0.0f), srcHeight - 1.0f);
        const int sx0 = static_cast<int>(fx), sy0 = static_cast<int>(fy);
        const int sx1 = min(sx0 + 1, srcWidth - 1), sy1 = min(sy0 + 1, srcHeight - 1);
        const float tx = fx - sx0, ty = fy - sy0;
        accumulate(sx0, sy0, (1.0f - tx) * (1.0f - ty));
        accumulate(sx1, sy0, tx * (1.0f - ty));
        accumulate(sx0, sy1, (1.0f - tx) * ty);
        accumulate(sx1, sy1, tx * ty);
    }
    d_dst[static_cast<size_t>(y) * dstWidth + x] =
        weightSum > 0.0f ? static_cast<unsigned char>(fminf(sum / weightSum, 255.0f) + 0.5f) : 0;
}

__global__ void invertMask8(unsigned char* d_mask, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    unsigned char& value = d_mask[static_cast<size_t>(y) * width + x];
    value = 255 - value;
}

__global__ void tintByMask(float* d_rgba, const unsigned char* d_mask, int width, int height, float strength) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t pixel = static_cast<size_t>(y) * width + x;
    const float amount = (1.0f - d_mask[pixel] * (1.0f / 255.0f)) * strength;
    if (amount <= 0.0f) return;
    float* out = d_rgba + pixel * 4;
    const float alpha = out[3];
    const float total = amount + alpha * (1.0f - amount);
    const float red[3] = {0.95f, 0.12f, 0.15f};
    for (int c = 0; c < 3; ++c) out[c] = (red[c] * amount + out[c] * alpha * (1.0f - amount)) / total;
    out[3] = total;
}

__global__ void convertRgbToRgba8(const float* d_rgb, unsigned char* d_rgba8, int width, int height, int rgbChannels) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int pixel = dx + dy * width;
        unsigned int source = pixel * rgbChannels;
        unsigned int target = pixel * 4;

        for (int c = 0; c < 3; ++c) {
            float value = fminf(1.0f, fmaxf(0.0f, d_rgb[source + c]));
            d_rgba8[target + c] = static_cast<unsigned char>(value * 255.0f + 0.5f);
        }
        d_rgba8[target + 3] = 255;
    }
}

__global__ void convertRgba8ToRgb(const unsigned char* d_rgba8, float* d_rgb, int width, int height, int rgbChannels) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int pixel = dx + dy * width;
        unsigned int source = pixel * 4;
        unsigned int target = pixel * rgbChannels;

        d_rgb[target]     = d_rgba8[source] / 255.0f;
        d_rgb[target + 1] = d_rgba8[source + 1] / 255.0f;
        d_rgb[target + 2] = d_rgba8[source + 2] / 255.0f;
    }
}

__global__ void convertRgbToRgba8KeepAlpha(const float* d_rgb, const unsigned char* d_alphaSource,
                                           unsigned char* d_rgba8, int width, int height, int rgbChannels) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int pixel = dx + dy * width;
        unsigned int source = pixel * rgbChannels;
        unsigned int target = pixel * 4;

        for (int c = 0; c < 3; ++c) {
            float value = fminf(1.0f, fmaxf(0.0f, d_rgb[source + c]));
            d_rgba8[target + c] = static_cast<unsigned char>(value * 255.0f + 0.5f);
        }
        d_rgba8[target + 3] = d_alphaSource[target + 3];
    }
}

__global__ void blendRgbByMask(float* d_adjusted, const float* d_original, const unsigned char* d_mask,
                               int width, int height, int rgbChannels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int index = x + y * width;
    const float amount = d_mask[index] * (1.0f / 255.0f);
    if (amount >= 1.0f) return;

    for (int channel = 0; channel < rgbChannels; ++channel) {
        const int i = index * rgbChannels + channel;
        d_adjusted[i] = d_original[i] + (d_adjusted[i] - d_original[i]) * amount;
    }
}

__global__ void scaleAlphaByMask(unsigned char* d_rgba8, const unsigned char* d_mask, int width, int height, bool keepOutside) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int index = x + y * width;
    float amount = d_mask != nullptr ? d_mask[index] * (1.0f / 255.0f) : 1.0f;
    if (keepOutside) amount = 1.0f - amount;
    unsigned char* alpha = d_rgba8 + 4 * index + 3;
    *alpha = static_cast<unsigned char>(*alpha * amount + 0.5f);
}

__global__ void compositeOffsetRgba8(unsigned char* d_dst, const unsigned char* d_base, const unsigned char* d_floating,
                                     int width, int height, int offsetX, int offsetY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int index = x + y * width;
    const unsigned char* base = d_base + 4 * index;
    unsigned char* out = d_dst + 4 * index;

    const int sourceX = x - offsetX;
    const int sourceY = y - offsetY;
    float sourceAlpha = 0.0f;
    const unsigned char* source = nullptr;
    if (sourceX >= 0 && sourceX < width && sourceY >= 0 && sourceY < height) {
        source = d_floating + 4 * (sourceX + sourceY * width);
        sourceAlpha = source[3] * (1.0f / 255.0f);
    }

    if (sourceAlpha <= 0.0f) {
        out[0] = base[0]; out[1] = base[1]; out[2] = base[2]; out[3] = base[3];
        return;
    }

    const float baseAlpha = base[3] * (1.0f / 255.0f);
    const float outAlpha = sourceAlpha + baseAlpha * (1.0f - sourceAlpha);
    for (int c = 0; c < 3; ++c) {
        const float value = (source[c] * sourceAlpha + base[c] * baseAlpha * (1.0f - sourceAlpha)) / outAlpha;
        out[c] = static_cast<unsigned char>(fminf(255.0f, value + 0.5f));
    }
    out[3] = static_cast<unsigned char>(outAlpha * 255.0f + 0.5f);
}

namespace {

__device__ void sampleRgbBilinear(const float* image, int width, int height, float u, float v, float* out) {
    const float x = fminf(fmaxf(u * width - 0.5f, 0.0f), width - 1.0f);
    const float y = fminf(fmaxf(v * height - 0.5f, 0.0f), height - 1.0f);
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const float fx = x - x0;
    const float fy = y - y0;
    for (int c = 0; c < 3; ++c) {
        const float top = image[3 * (x0 + y0 * width) + c] * (1.0f - fx) + image[3 * (x1 + y0 * width) + c] * fx;
        const float bottom = image[3 * (x0 + y1 * width) + c] * (1.0f - fx) + image[3 * (x1 + y1 * width) + c] * fx;
        out[c] = top * (1.0f - fy) + bottom * fy;
    }
}

} // namespace

__global__ void applyLightingRgba(float* d_rgba, int width, int height,
                                  const float* d_shade, const float* d_specular, int lightWidth, int lightHeight,
                                  float opacity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float u = (x + 0.5f) / width;
    const float v = (y + 0.5f) / height;
    float shade[3];
    float specular[3];
    sampleRgbBilinear(d_shade, lightWidth, lightHeight, u, v, shade);
    sampleRgbBilinear(d_specular, lightWidth, lightHeight, u, v, specular);

    float* pixel = d_rgba + 4 * (x + y * width);
    for (int c = 0; c < 3; ++c) {
        const float lit = fminf(fmaxf(pixel[c] * shade[c] + specular[c], 0.0f), 1.0f);
        pixel[c] = pixel[c] + (lit - pixel[c]) * opacity;
    }
}

namespace {
__device__ float lookupLut(const float* table, int size, float x) {
    const float position = fminf(fmaxf(x, 0.0f), 1.0f) * (size - 1);
    const int index = min(static_cast<int>(position), size - 2);
    const float t = position - static_cast<float>(index);
    return table[index] * (1.0f - t) + table[index + 1] * t;
}
} // namespace

__global__ void applyColorTransformRgba(float* d_rgba, int width, int height, const float* d_decode,
                                        const float* d_matrix, const float* d_encode, int lutSize) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float* pixel = d_rgba + (static_cast<size_t>(y) * width + x) * 4;
    const float r = lookupLut(d_decode, lutSize, pixel[0]);
    const float g = lookupLut(d_decode + lutSize, lutSize, pixel[1]);
    const float b = lookupLut(d_decode + 2 * lutSize, lutSize, pixel[2]);
    const float* m = d_matrix;
    pixel[0] = lookupLut(d_encode, lutSize, sqrtf(fmaxf(m[0] * r + m[1] * g + m[2] * b, 0.0f)));
    pixel[1] = lookupLut(d_encode + lutSize, lutSize, sqrtf(fmaxf(m[3] * r + m[4] * g + m[5] * b, 0.0f)));
    pixel[2] = lookupLut(d_encode + 2 * lutSize, lutSize, sqrtf(fmaxf(m[6] * r + m[7] * g + m[8] * b, 0.0f)));
}

__global__ void applyProofRgba(float* d_rgba, int width, int height, const float* d_table, int size, float warnAbove) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float* pixel = d_rgba + (static_cast<size_t>(y) * width + x) * 4;
    int low[3];
    float part[3];
    for (int i = 0; i < 3; ++i) {
        const float position = fminf(fmaxf(pixel[i], 0.0f), 1.0f) * (size - 1);
        low[i] = min(static_cast<int>(position), size - 2);
        part[i] = position - low[i];
    }
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int corner = 0; corner < 8; ++corner) {
        const int r = corner & 1, g = (corner >> 1) & 1, b = corner >> 2;
        const float weight = (r ? part[0] : 1.0f - part[0]) * (g ? part[1] : 1.0f - part[1]) * (b ? part[2] : 1.0f - part[2]);
        const float* entry = d_table + (((low[2] + b) * size + low[1] + g) * size + low[0] + r) * 4;
        for (int c = 0; c < 4; ++c) sum[c] += weight * entry[c];
    }
    const bool warn = warnAbove > 0.0f && sum[3] > warnAbove;
    for (int c = 0; c < 3; ++c) pixel[c] = warn ? 0.5f : sum[c];
}

__global__ void resizeRgba8(const unsigned char* d_src, int srcWidth, int srcHeight,
                            unsigned char* d_dst, int dstWidth, int dstHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstWidth || y >= dstHeight) return;

    const float scaleX = static_cast<float>(srcWidth) / dstWidth;
    const float scaleY = static_cast<float>(srcHeight) / dstHeight;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // renk alfa ile ağırlıklı, sum[3] alfa toplamı
    float weightSum = 0.0f;

    const auto accumulate = [&](int sx, int sy, float weight) {
        const unsigned char* p = d_src + (static_cast<size_t>(sy) * srcWidth + sx) * 4;
        const float alpha = p[3] * weight;
        sum[0] += p[0] * alpha;
        sum[1] += p[1] * alpha;
        sum[2] += p[2] * alpha;
        sum[3] += alpha;
        weightSum += weight;
    };

    if (scaleX > 1.0f || scaleY > 1.0f) {
        // Alan ortalaması: hedef pikselin kapladığı kaynak dikdörtgeni (kenarlar kısmi ağırlıkla).
        const float x0 = x * scaleX, x1 = (x + 1) * scaleX;
        const float y0 = y * scaleY, y1 = (y + 1) * scaleY;
        const int ix0 = static_cast<int>(floorf(x0)), ix1 = min(static_cast<int>(ceilf(x1)), srcWidth);
        const int iy0 = static_cast<int>(floorf(y0)), iy1 = min(static_cast<int>(ceilf(y1)), srcHeight);
        for (int sy = iy0; sy < iy1; ++sy) {
            const float wy = fminf(y1, sy + 1.0f) - fmaxf(y0, static_cast<float>(sy));
            for (int sx = ix0; sx < ix1; ++sx) {
                const float wx = fminf(x1, sx + 1.0f) - fmaxf(x0, static_cast<float>(sx));
                if (wx > 0.0f && wy > 0.0f) accumulate(sx, sy, wx * wy);
            }
        }
    } else {
        // Çift doğrusal: piksel merkezleri hizalı.
        const float fx = fminf(fmaxf((x + 0.5f) * scaleX - 0.5f, 0.0f), srcWidth - 1.0f);
        const float fy = fminf(fmaxf((y + 0.5f) * scaleY - 0.5f, 0.0f), srcHeight - 1.0f);
        const int sx0 = static_cast<int>(fx), sy0 = static_cast<int>(fy);
        const int sx1 = min(sx0 + 1, srcWidth - 1), sy1 = min(sy0 + 1, srcHeight - 1);
        const float tx = fx - sx0, ty = fy - sy0;
        accumulate(sx0, sy0, (1.0f - tx) * (1.0f - ty));
        accumulate(sx1, sy0, tx * (1.0f - ty));
        accumulate(sx0, sy1, (1.0f - tx) * ty);
        accumulate(sx1, sy1, tx * ty);
    }

    unsigned char* out = d_dst + (static_cast<size_t>(y) * dstWidth + x) * 4;
    if (sum[3] <= 0.0f || weightSum <= 0.0f) {
        out[0] = out[1] = out[2] = out[3] = 0;
        return;
    }
    for (int c = 0; c < 3; ++c) out[c] = static_cast<unsigned char>(fminf(sum[c] / sum[3], 255.0f) + 0.5f);
    out[3] = static_cast<unsigned char>(fminf(sum[3] / weightSum, 255.0f) + 0.5f);
}
