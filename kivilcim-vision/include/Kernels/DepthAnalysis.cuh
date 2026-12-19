#ifndef KIVILCIM_VISION_KERNELS_DEPTHANALYSIS_CUH
#define KIVILCIM_VISION_KERNELS_DEPTHANALYSIS_CUH

// Tek görüntüden kaba derinlik tahmini için ipucu (cue) kernelleri.
// Çıktılar tek kanallı float haritalardır. Derinlik kuralı: 1 = yakın, 0 = uzak.

// Odak ölçüsü: parlaklığın Laplace'ının mutlak değeri. Keskin (odaktaki)
// bölgeler yüksek çıkar; genellikle öndeki nesnelerdir.
__global__ void depthFocusMeasure(const float* d_rgb, float* d_focus, int width, int height, int channels);

// Sis / atmosfer ölçüsü: en koyu kanal ve düşük doygunluk. Uzaktaki puslu
// bölgeler yüksek çıkar.
__global__ void depthHazeMeasure(const float* d_rgb, float* d_haze, int width, int height, int channels);

// İpuçlarını yakınlık haritasında birleştirir. focus ve haze 0..1'e
// normalize edilmiş olmalıdır. bottomRowFirst: 1 ise satır 0 görüntünün alt kenarıdır.
__global__ void depthCombineCues(const float* d_focus, const float* d_haze, float* d_depth,
                                 int width, int height,
                                 float focusWeight, float hazeWeight, float verticalWeight,
                                 int bottomRowFirst);

// Kenar korumalı yumuşatma (joint bilateral): komşular hem uzaklığa hem de rehber
// görüntüdeki renk farkına göre ağırlıklandırılır. Böylece derinlik, nesne
// kenarlarında komşu nesneye taşmadan yumuşar.
__global__ void depthJointBilateral(const float* d_depth, const float* d_guideRgb, float* d_out,
                                    int width, int height, int guideChannels,
                                    int radius, float sigmaSpatial, float sigmaColor);

// Değerleri [lowValue, highValue] aralığından 0..1'e taşır ve kırpar.
__global__ void depthNormalizeRange(float* d_values, int count, float lowValue, float highValue);

#endif // KIVILCIM_VISION_KERNELS_DEPTHANALYSIS_CUH
