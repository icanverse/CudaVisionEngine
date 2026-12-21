#ifndef KIVILCIM_VISION_KERNELS_LAYERCOMPOSITE_CUH
#define KIVILCIM_VISION_KERNELS_LAYERCOMPOSITE_CUH

// Katman birleştirme. Çıktı tamponu düz (premultiplied olmayan) RGBA float'tır;
// katmanlar RGBA8 olarak saklanır. Karışım modu sırası Kdata::BlendMode ile aynıdır.
constexpr int LAYER_BLEND_NORMAL = 0;
constexpr int LAYER_BLEND_MULTIPLY = 1;
constexpr int LAYER_BLEND_SCREEN = 2;
constexpr int LAYER_BLEND_OVERLAY = 3;

// RGB görüntüden (rgbChannels kanallı) birleştirme tamponunu başlatır; alfa sabit verilir.
__global__ void initializeCompositeFromRgb(const float* d_rgb, float* d_rgba, int width, int height, int rgbChannels, float alpha);

// RGBA8 katmanı tamponun üstüne opaklık ve karışım moduyla bindirir (W3C birleştirme formülü).
__global__ void compositeLayerRgba8(float* d_rgba, const unsigned char* d_layer, int width, int height, float opacity, int blendMode);

// Float RGB görüntüyü opak RGBA8 katman verisine çevirir (katman çoğaltma için).
__global__ void convertRgbToRgba8(const float* d_rgb, unsigned char* d_rgba8, int width, int height, int rgbChannels);

// Piksel katmanını ayar zincirine sokmak için: RGBA8 → float RGB (alfa atılır).
__global__ void convertRgba8ToRgb(const unsigned char* d_rgba8, float* d_rgb, int width, int height, int rgbChannels);

// Ayarlanmış float RGB'yi, alfayı kaynak katmandan alarak RGBA8'e geri yazar.
__global__ void convertRgbToRgba8KeepAlpha(const float* d_rgb, const unsigned char* d_alphaSource,
                                           unsigned char* d_rgba8, int width, int height, int rgbChannels);

// Maskeli ayar: ayarlanmış görüntü, maskenin seçmediği yerde ayar öncesine döner.
// sonuç = önce + (sonra - önce) · maske/255. Maske görüntüyle aynı satır düzenindedir.
__global__ void blendRgbByMask(float* d_adjusted, const float* d_original, const unsigned char* d_mask,
                               int width, int height, int rgbChannels);

// Seçimle katman kesme / kopyalama: alfa maskeyle (keepOutside=false: a·m, seçilen kısım)
// ya da tersiyle (keepOutside=true: a·(1-m), kesilince kalan kısım) çarpılır.
// Maske nullptr ise tamamı seçili sayılır.
__global__ void scaleAlphaByMask(unsigned char* d_rgba8, const unsigned char* d_mask, int width, int height, bool keepOutside);

// Taşıma önizlemesi: dst = base üstüne, (offsetX, offsetY) kadar kaydırılmış floating
// (tampon pikseli; satır düzeni tamponlarla aynı). Düz (premultiplied olmayan) alfa.
__global__ void compositeOffsetRgba8(unsigned char* d_dst, const unsigned char* d_base, const unsigned char* d_floating,
                                     int width, int height, int offsetX, int offsetY);

// Işık katmanı: birleşik görüntü (düz RGBA, 0-1) gölgelendirme çarpanı ve parlamayla
// aydınlatılır: c' = c · shade + specular; opacity ile karıştırılır. shade / specular
// lightWidth × lightHeight RGB'dir (derinlik çözünürlüğü), çift doğrusal örneklenir;
// satır düzeni birleşik görüntüyle aynıdır.
__global__ void applyLightingRgba(float* d_rgba, int width, int height,
                                  const float* d_shade, const float* d_specular, int lightWidth, int lightHeight,
                                  float opacity);

// RGBA8 yeniden boyutlandırma (alfa ağırlıklı: saydam piksellerin rengi kenara sızmaz).
// Küçültmede hedef pikselin kaynaktaki alanının ortalaması, büyütmede çift doğrusal örnekleme.
// İki tampon da satır 0 alt kenar düzeninde ve aynı yönde.
__global__ void resizeRgba8(const unsigned char* d_src, int srcWidth, int srcHeight,
                            unsigned char* d_dst, int dstWidth, int dstHeight);

// Matris/TRC renk dönüşümü (RGBA, alfa korunur): çözme LUT'u → 3x3 matris → kodlama LUT'u (sqrt(doğrusal) dizinli).
// d_decode / d_encode: kanal başına lutSize öğe (R, G, B ardışık), d_matrix: 9 öğe satır düzeni.
__global__ void applyColorTransformRgba(float* d_rgba, int width, int height, const float* d_decode,
                                        const float* d_matrix, const float* d_encode, int lutSize);

#endif // KIVILCIM_VISION_KERNELS_LAYERCOMPOSITE_CUH
