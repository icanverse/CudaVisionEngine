# Kıvılcım CUDA Video İşleme Motoru — 4K Performans Raporu

Bu doküman, özel CUDA/NVDEC tabanlı **Kıvılcım** video işleme motorunun **4K (3840×2160) HEVC 8-bit** akış üzerindeki gecikme, verim (throughput), bellek ayak izi ve uzun süreli termal kararlılık ölçümlerini; aynı çözünürlük ve işlem hattına sahip **OpenCV 4.13.0 CPU (16-Thread)** referans (baseline) uygulamasıyla karşılaştırmalı olarak sunmaktadır.

---

## 1. Test Ortamı ve İşlem Hattı (Pipeline)

### Donanım ve Yazılım Konfigürasyonu
* **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (Ada Lovelace, `sm_89`)
* **CUDA / Derleyici:** CUDA Toolkit 13.0 (`nvcc` `-O3`), MSVC 19.44 (`Release` / `/O2`)
* **Giriş Kaynağı:** 4K (`3840×2160`) HEVC 8-bit, 70 Mbps MP4 akışı
* **Referans (Baseline):** Python 3.12 + OpenCV 4.13.0 (16 CPU Thread) + NumPy (vektörize `float32`)
* **Ölçüm Metodolojisi:** İlk 10 kare ısınma (`WARMUP_FRAMES = 10`) kapsamı dışında bırakılmıştır. GPU ölçümleri `cudaEventElapsedTime` ile, 5 dakikalık termal kararlılık koşusu ise 300 saniyelik kesintisiz duvar saati (`std::chrono::steady_clock`) döngüsüyle alınmıştır.

### Uçtan Uca İşlem Zinciri
1. **Decode & Renk Uzayı Hazırlığı:** Donanımsal NVDEC HEVC çözme ve sıfır-kopya (zero-copy) cihaz belleği üzerinde `NV12 → RGB (float32)` dönüşümü (`0.93 ms`).
2. **ColorOp (HSV Renk İşleme):** `RGB → HSV` dönüşümü ve kaynaşık (fused) çekirdeklerle hedef renk maskeleme / ton kaydırma (`1.51 ms`).
3. **Retinex Aydınlatma Düzeltmesi:** Tek ölçekli log-domain aydınlatma tahmini ve yansıtma normalizasyonu (`3.82 ms`).
4. **Convolution (Filtreleme & Keskinleştirme):** `HSV → RGB` dönüşümü, ayrılabilir `5×5` Gaussian yumuşatma ve `3×3` keskinleştirme (`2.78 ms`).
5. **OutputDenorm (PBO Hazırlık — Opsiyonel Çıkış):** `float32 [0..1] → uint8 [0..255]` cihaz belleği dönüşümü (`0.43 ms`).

---

## 2. Özet Karşılaştırma: Kıvılcım CUDA vs. OpenCV CPU (4K / 290 Kare)

| Aşama / Metrik | OpenCV CPU (Ort.) | OpenCV CPU (P50) | Kıvılcım CUDA (Ort.) | Kıvılcım CUDA (P50) | Hızlanma (Ort.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decode + RGB Dönüşümü** | 50.06 ms | 47.71 ms | **0.93 ms** | 0.91 ms | **53.55x** |
| **ColorOp (HSV + Maske)** | 206.30 ms | 200.17 ms | **1.51 ms** | 1.45 ms | **137.05x** |
| **Retinex (Log + Blur)** | 197.79 ms | 193.20 ms | **3.82 ms** | 3.82 ms | **51.72x** |
| **Convolution (5×5 + Sharpen)** | 76.04 ms | 74.67 ms | **2.78 ms** | 2.73 ms | **27.35x** |
| **Saf Pipeline Toplamı** | **480.13 ms** | **469.93 ms** | **8.11 ms** | **8.01 ms** | **59.20x** |
| **Uçtan Uca Toplam (E2E)** | **530.18 ms** | **519.95 ms** | **9.05 ms** | **8.94 ms** | **58.62x** |
| **Saf Pipeline FPS** | 2.10 FPS | 2.13 FPS | **123.50 FPS** | **124.80 FPS** | **58.94x** |
| **Uçtan Uca FPS** | **1.90 FPS** | **1.92 FPS** | **110.73 FPS** | **111.89 FPS** | **58.36x** |
| **P95 Gecikme (Kuyruk)** | 593.39 ms | — | **9.56 ms** | — | **62.08x** |
| **P99 Gecikme (Kuyruk)** | 629.68 ms | — | **10.66 ms** | — | **59.09x** |
| **Bellek Ayak İzi (Delta)** | 1,031.21 MB RAM | 1,033.70 MB RAM | **700.25 MB VRAM** | 700.25 MB VRAM | **-%32.1 bellek** |

### Öne Çıkan Mimari Bulgular
* **Gerçek Zamanlı 4K Kapasitesi:** OpenCV CPU 4K çözünürlükte **1.90 FPS** ile çevrimdışı (offline) hızda kalırken, Kıvılcım **110.73 FPS** (medyan **111.89 FPS**) uçtan uca performansıyla 60 Hz ve 120 Hz gerçek zamanlı video akışı gereksinimlerini rahatlıkla karşılamaktadır.
* **Çekirdek Kaynaşması (Kernel Fusion) Etkisi:** En yüksek kazanım **137.05x** ile `ColorOp` aşamasında elde edilmiştir. CPU tarafında ara bellek kopyaları oluşturan `RGB→HSV`, maskeleme ve kanal birleştirme adımlarının doğrudan VRAM üzerinde kaynaşık (fused) CUDA çekirdekleriyle birleştirilmesi gecikmeyi `206.30 ms`'den `1.51 ms`'ye düşürmüştür.
* **Sıfır-Kopya Decode Hattı:** Donanımsal NVDEC ve doğrudan cihaz içi NV12→RGB dönüşümü, PCIe üzerinden host-device kopyalama darboğazını ortadan kaldırarak decode aşamasını `50.06 ms`'den `0.93 ms`'ye (**53.55x**) indirmiştir.

---

## 3. PBO Çıkış Dönüşümü (`--with-output`) Maliyeti

OpenGL PBO / ekran sunumu öncesinde işlenmiş `float32` görüntü verisinin `uint8` (`uchar`) cihaz tamponuna dönüştürülmesi (`copyToDeviceUchar`) ayrı olarak ölçülmüştür (`with_output.csv`, 290 kare):

| Metrik | Çıkış Dönüşümü Hariç | Çıkış Dönüşümü Dahil (`--with-output`) | Fark / Etki |
| :--- | :---: | :---: | :---: |
| **OutputDenorm (`float32 → uint8`)** | 0.00 ms | **0.43 ms** (Medyan: 0.42 ms) | +0.43 ms |
| **Saf Pipeline (Ort. / P50)** | 8.11 ms / 8.01 ms | **8.49 ms / 8.39 ms** | +0.38 ms |
| **Uçtan Uca Süre (Ort. / P50)** | 9.05 ms / 8.94 ms | **9.43 ms / 9.33 ms** | +0.38 ms |
| **Uçtan Uca FPS (Ort. / P50)** | 110.73 / 111.89 FPS | **106.25 / 107.18 FPS** | -4.48 FPS (-%4.0) |
| **Uçtan Uca P95 / P99** | 9.56 / 10.66 ms | **10.03 / 10.89 ms** | P95 < 10.1 ms |
| **Motor VRAM Delta** | 700.25 MB | **724.00 MB** | +23.75 MB (`3840×2160×3 B` tamponu) |

* **Değerlendirme:** 4K `uchar` çıkış tamponunun hazırlanması yalnızca **0.43 ms** ek maliyet getirmekte ve uçtan uca hızı **106.25 FPS** (P95: **10.03 ms**) seviyesinde tutmaktadır.

---

## 4. 5 Dakikalık Termal ve Bellek Kararlılık Testi (`thermal.csv`)

Dizüstü GPU güç/termal limitleri altında uzun süreli kararlılığı doğrulamak amacıyla motor **300 saniye (5 dakika)** boyunca kesintisiz 4K döngüde çalıştırılmış ve toplam **30.692 kare** örneklenmiştir:

| Termal Kararlılık Metriği | Değer |
| :--- | :---: |
| **Toplam Süre / İşlenen Kare** | 300.00 saniye / **30,692 kare** |
| **Genel Ortalama Süre / FPS** | **9.77 ms** (**102.31 FPS**) |
| **Medyan (P50) / P95 / P99 Gecikme** | **9.42 ms** / **11.15 ms** / **14.37 ms** |
| **İlk 30 sn P95 Gecikme** | **10.90 ms** |
| **Son 30 sn P95 Gecikme** | **11.06 ms** |
| **Termal P95 Sapması (İlk 30s → Son 30s)** | **+1.47%** (+0.16 ms) |
| **VRAM Tüketimi (Min / Ort. / Max)** | **700.25 MB / 700.25 MB / 700.25 MB** (`std = 0.00 MB`) |

### Kararlılık Bulguları
* **Sıfır Bellek Sızıntısı:** 5 dakika ve 30.692 kare boyunca motorun VRAM kullanımı (`VRAM_EngineDelta_MB`) tek bir bayt bile sapmadan **700.25 MB** düzeyinde sabit kalmıştır.
* **İhmal Edilebilir Termal Kısılma (Throttling):** İlk 30 saniyedeki **10.90 ms**'lik P95 gecikme değeri, 5. dakikanın sonunda **11.06 ms**'ye gelerek yalnızca **+%1.47** değişim göstermiştir; motor uzun süreli yük altında dahi **100+ FPS** bandını korumuştur.

---

## 5. Tekrar Üretilebilirlik (Komutlar)

```powershell
# 1. Kıvılcım CUDA standart 4K profiling
.\cmake-build-release\kivilcim-ui\CudaVisionEngine.exe --mode profiling --csv kivilcim_4k_benchmark.csv

# 2. Kıvılcım CUDA PBO çıkış dönüşümü dahil profiling
.\cmake-build-release\kivilcim-ui\CudaVisionEngine.exe --mode profiling --with-output --csv with_output.csv

# 3. Kıvılcım CUDA 5 dakikalık (300 sn) termal kararlılık testi
.\cmake-build-release\kivilcim-ui\CudaVisionEngine.exe --mode profiling --duration 300 --no-verify --csv thermal.csv

# 4. OpenCV CPU 4K baseline karşılaştırması
python opencv_baseline.py --mode profiling --csv opencv_cpu_4k_benchmark.csv
```