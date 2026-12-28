//
// Created by Can on 2.03.2026.
//

#ifndef CUDAVISIONENGINE_TONEADJUSTMENT_CUH
#define CUDAVISIONENGINE_TONEADJUSTMENT_CUH


// HSV: doygunluk çarpanı. < 1 iken Rec.709 parlaklığı korunur (0: doğru tonlu siyah beyaz).
__global__ void saturationAdjustment(float* d_hsv, int width, int height, int channels, float value);
__global__ void brightnessAdjustment(float* d_hsv, int width, int height, int channels, float value);
__global__ void contrastAdjustment(float* d_hsv, int width, int height, int channels, float contrastFactor, float midpoint);
__global__ void shadowsHighlightsAdjustment(float* d_hsv, int width, int height, int channels, float shadowAmount, float highlightAmount);
__global__ void temperatureAdjustment(float* d_rgb, int width, int height, int channels, float temperature);
__global__ void gammaCorrectionAdjustment(float* d_hsv, int width, int height, int channels, float gamma);

// RGB: yeşil kanalı kaydırır. Pozitif değer macentaya, negatif değer yeşile çeker.
__global__ void tintAdjustment(float* d_rgb, int width, int height, int channels, float tint);
// RGB: pozlama, EV (stop) cinsinden. Her kanal 2^ev ile çarpılır.
__global__ void exposureAdjustment(float* d_rgb, int width, int height, int channels, float ev);
// HSV: ton açısını derece cinsinden kaydırır (H 0..360).
__global__ void hueShiftAdjustment(float* d_hsv, int width, int height, int channels, float degrees);
// HSV: açıklık. 1 etkisiz; < 1 siyaha, > 1 beyaza doğru götürür (beyaza giderken doygunluk da azalır).
__global__ void lightnessAdjustment(float* d_hsv, int width, int height, int channels, float lightness);

// RGB karşılıkları: her kanal aynı formülle değişir. HSV'de yalnızca V'yi
// değiştirmek siyaha yakın piksellerde kararsız S/H değerlerini görünür
// renkli gürültüye çevirdiği için fotoğraf ayarlarında bunlar kullanılır.
__global__ void brightnessAdjustmentRgb(float* d_rgb, int width, int height, int channels, float value);
__global__ void contrastAdjustmentRgb(float* d_rgb, int width, int height, int channels, float contrastFactor, float midpoint);
// Ağırlıklar Rec.709 parlaklığından hesaplanır; aynı miktar üç kanala eklenir.
__global__ void shadowsHighlightsAdjustmentRgb(float* d_rgb, int width, int height, int channels, float shadowAmount, float highlightAmount);
__global__ void gammaCorrectionAdjustmentRgb(float* d_rgb, int width, int height, int channels, float gamma);




#endif //CUDAVISIONENGINE_TONEADJUSTMENT_CUH