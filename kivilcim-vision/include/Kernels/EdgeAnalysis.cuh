#ifndef KIVILCIM_VISION_KERNELS_EDGEANALYSIS_CUH
#define KIVILCIM_VISION_KERNELS_EDGEANALYSIS_CUH

// Kenar analizi. Manyetik kement (Kutil::LiveWire) bu maliyet haritasının en ucuz
// yolunu izler: güçlü kenar = düşük maliyet.
//
// Kaynak float RGB (0-255, satır 0 görüntünün ALT kenarı); çıktı dstWidth × dstHeight
// maliyet haritası, görüntü düzeninde (satır 0 ÜST kenar, CPU'da yol aramaya hazır).
// Çıktı kaynaktan küçükse her hücre kaynağın karşılık gelen bölgesinden örneklenir.
// Maliyet: 1 / (1 + EDGE_GAIN · |∇L|), L = parlaklık (0-1), Sobel, adım = ölçek.
__global__ void edgeCostMap(const float* d_rgb, int sourceWidth, int sourceHeight, int channels,
                            float* d_cost, int costWidth, int costHeight);

#endif // KIVILCIM_VISION_KERNELS_EDGEANALYSIS_CUH
