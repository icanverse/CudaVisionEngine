//
// Created by Can on 2.03.2026.
//

#include "../../include/Kernels/ToneAdjustment.cuh"

__global__ void saturationAdjustment(float* d_hsv, int width, int height, int channels, float value) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        const float saturation = d_hsv[index + 1];

        if (value >= 1.0f) {
            d_hsv[index + 1] = fminf(1.0f, fmaxf(0.0f, saturation * value));
            return;
        }

        // Azaltırken renk kendi parlaklığındaki griye yaklaşır. Yalnızca S'yi küçültmek griyi en parlak
        // kanala eşitler: kırmızı beyaza döner. Ton değişmez, bu yüzden yeni S ve V doğrudan hesaplanır.
        const float amount = fmaxf(value, 0.0f);
        const float hue = d_hsv[index] / 60.0f;
        const float high = d_hsv[index + 2];
        const float chroma = high * saturation;
        const float weights[3] = {0.2126f, 0.7152f, 0.0722f};
        const float offsets[3] = {5.0f, 3.0f, 1.0f};
        float luma = high;
        for (int i = 0; i < 3; ++i) {
            const float k = fmodf(offsets[i] + hue, 6.0f);
            luma -= weights[i] * chroma * fmaxf(0.0f, fminf(fminf(k, 4.0f - k), 1.0f));
        }
        const float new_high = luma + (high - luma) * amount;
        d_hsv[index + 1] = new_high > 0.0f ? chroma * amount / new_high : 0.0f;
        d_hsv[index + 2] = new_high;
    }
}

__global__ void brightnessAdjustment(float* d_hsv, int width, int height, int channels, float value) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        float brightness = d_hsv[index + 2];

        float new_brightness = fminf(1.0f, fmaxf(0.0f, brightness + value));

        d_hsv[index + 2] = new_brightness;
    }
}

__global__ void contrastAdjustment(float* d_hsv, int width, int height, int channels, float contrastFactor, float midpoint) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        float v = d_hsv[index + 2];

        // Tahterevalli Matematiği
        float new_v = (v - midpoint) * contrastFactor + midpoint;

        // Kontrast değerleri çok çabuk 0'ın altına veya 1'in üstüne taşırır.
        // Bu yüzden clamp (sınırlandırma) BURADA HAYATİ DERECEDE ÖNEMLİDİR!
        new_v = fminf(1.0f, fmaxf(0.0f, new_v));

        d_hsv[index + 2] = new_v;
    }
}

__global__ void shadowsHighlightsAdjustment(float* d_hsv, int width, int height, int channels, float shadowAmount, float highlightAmount) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        float value = d_hsv[index + 2];
        float shadow_weight = 1.0f - fminf(1.0f, value * 2.0f);
        float highlight_weight = fmaxf(0.0f, (value - 0.5f) * 2.0f);

        float new_value = value + (shadowAmount * shadow_weight) + (highlightAmount * highlight_weight);
        new_value = fminf(1.0f, fmaxf(0.0f, new_value));
        d_hsv[index + 2] = new_value;

    }
}

__global__ void temperatureAdjustment(float* d_rgb, int width, int height, int channels, float temperature) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        float red = d_rgb[index];
        float blue = d_rgb[index + 2];

        float new_red = fminf(1.0f, fmaxf(0.0f, red + temperature));
        float new_blue = fminf(1.0f, fmaxf(0.0f, blue - temperature));

        d_rgb[index] = new_red;
        d_rgb[index + 2] = new_blue;
    }
}

__global__ void gammaCorrectionAdjustment(float* d_hsv, int width, int height, int channels, float gamma){
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        float value = d_hsv[index + 2];
        float new_value = powf(value,gamma);

        float clamp_value = fminf(1.0f, fmaxf(0.0f, new_value));

        d_hsv[index + 2] = clamp_value;

    }

}

__global__ void tintAdjustment(float* d_rgb, int width, int height, int channels, float tint) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        float green = d_rgb[index + 1];
        d_rgb[index + 1] = fminf(1.0f, fmaxf(0.0f, green - tint));
    }
}

__global__ void exposureAdjustment(float* d_rgb, int width, int height, int channels, float ev) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        float gain = exp2f(ev);

        d_rgb[index]     = fminf(1.0f, fmaxf(0.0f, d_rgb[index]     * gain));
        d_rgb[index + 1] = fminf(1.0f, fmaxf(0.0f, d_rgb[index + 1] * gain));
        d_rgb[index + 2] = fminf(1.0f, fmaxf(0.0f, d_rgb[index + 2] * gain));
    }
}

__global__ void hueShiftAdjustment(float* d_hsv, int width, int height, int channels, float degrees) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        float hue = fmodf(d_hsv[index] + degrees, 360.0f);
        if (hue < 0.0f) {
            hue += 360.0f;
        }

        d_hsv[index] = hue;
    }
}

__global__ void lightnessAdjustment(float* d_hsv, int width, int height, int channels, float lightness) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        float saturation = d_hsv[index + 1];
        float value = d_hsv[index + 2];

        if (lightness < 1.0f) {
            // Siyaha doğru: parlaklık ölçeklenir, ton ve doygunluk korunur.
            value *= fmaxf(0.0f, lightness);
        } else {
            // Beyaza doğru: parlaklık 1'e, doygunluk 0'a yaklaşır.
            float amount = fminf(1.0f, lightness - 1.0f);
            value = value + (1.0f - value) * amount;
            saturation = saturation * (1.0f - amount);
        }

        d_hsv[index + 1] = fminf(1.0f, fmaxf(0.0f, saturation));
        d_hsv[index + 2] = fminf(1.0f, fmaxf(0.0f, value));
    }
}

// --- RGB ton ayarları ---

__device__ __forceinline__ float clamp01(float value) {
    return fminf(1.0f, fmaxf(0.0f, value));
}

__global__ void brightnessAdjustmentRgb(float* d_rgb, int width, int height, int channels, float value) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        d_rgb[index]     = clamp01(d_rgb[index]     + value);
        d_rgb[index + 1] = clamp01(d_rgb[index + 1] + value);
        d_rgb[index + 2] = clamp01(d_rgb[index + 2] + value);
    }
}

__global__ void contrastAdjustmentRgb(float* d_rgb, int width, int height, int channels, float contrastFactor, float midpoint) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        d_rgb[index]     = clamp01((d_rgb[index]     - midpoint) * contrastFactor + midpoint);
        d_rgb[index + 1] = clamp01((d_rgb[index + 1] - midpoint) * contrastFactor + midpoint);
        d_rgb[index + 2] = clamp01((d_rgb[index + 2] - midpoint) * contrastFactor + midpoint);
    }
}

__global__ void shadowsHighlightsAdjustmentRgb(float* d_rgb, int width, int height, int channels, float shadowAmount, float highlightAmount) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        float red = d_rgb[index];
        float green = d_rgb[index + 1];
        float blue = d_rgb[index + 2];

        float luminance = 0.2126f * red + 0.7152f * green + 0.0722f * blue;
        float shadow_weight = 1.0f - fminf(1.0f, luminance * 2.0f);
        float highlight_weight = fmaxf(0.0f, (luminance - 0.5f) * 2.0f);
        float offset = (shadowAmount * shadow_weight) + (highlightAmount * highlight_weight);

        d_rgb[index]     = clamp01(red + offset);
        d_rgb[index + 1] = clamp01(green + offset);
        d_rgb[index + 2] = clamp01(blue + offset);
    }
}

__global__ void gammaCorrectionAdjustmentRgb(float* d_rgb, int width, int height, int channels, float gamma) {
    unsigned int dx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dy = blockIdx.y * blockDim.y + threadIdx.y;

    if (dx < width && dy < height) {
        unsigned int index = (dx + dy * width) * channels;

        d_rgb[index]     = clamp01(powf(d_rgb[index],     gamma));
        d_rgb[index + 1] = clamp01(powf(d_rgb[index + 1], gamma));
        d_rgb[index + 2] = clamp01(powf(d_rgb[index + 2], gamma));
    }
}
