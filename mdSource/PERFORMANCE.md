# ⚡ Kıvılcım CUDA Video İşleme Motoru — 4K Performans Raporu

<p align="center">
  <img src="https://img.shields.io/badge/Resolution-4K%20(3840x2160)-blue?style=for-the-badge" alt="4K Resolution"/>
  <img src="https://img.shields.io/badge/End--to--End-110.73%20FPS-00C853?style=for-the-badge" alt="110.73 FPS"/>
  <img src="https://img.shields.io/badge/Speedup%20vs%20CPU-58.62x-FF6D00?style=for-the-badge" alt="58.62x Speedup"/>
  <img src="https://img.shields.io/badge/Speedup%20vs%20cv2.cuda-2.65x-FF6D00?style=for-the-badge" alt="2.65x vs OpenCV CUDA"/>
  <img src="https://img.shields.io/badge/VRAM%20Leak-0.00%20MB%20(5%20min)-76B900?style=for-the-badge&logo=nvidia" alt="Zero VRAM Leak"/>
  <img src="https://img.shields.io/badge/CUDA-13.0%20%7C%20sm__89-76B900?style=for-the-badge&logo=nvidia" alt="CUDA 13.0"/>
</p>

Bu rapor, özel CUDA çekirdekleri ve donanımsal NVDEC üzerine inşa edilen **Kıvılcım** video işleme motorunun **4K (3840×2160) HEVC 8-bit** akış üzerindeki performansını; aynı işlem hattına sahip **OpenCV 4.13.0 CPU (16-Thread)** ve **OpenCV CUDA (`cv2.cuda`)** referans uygulamalarıyla karşılaştırmalı olarak belgelendirmektedir.

---

## 🎬 4K Gerçek Zamanlı İşleme Vitrini

<p align="center">
  <img src="mdSource/benchmark/charts/Fiery%20Bird%20Over%20Neon%20Circuitry.gif" alt="Kıvılcım 4K Gerçek Zamanlı Demo" width="92%"/>
  <br/>
  <em>RTX 4070 Laptop GPU üzerinde 4K (3840×2160) gerçek zamanlı işleme akışı — 110+ FPS</em>
</p>

---

## 🏗️ 1. Sıfır-Kopya (Zero-Copy) Mimari ve Test Ortamı

```mermaid
flowchart LR
    A["4K HEVC MP4<br/>(70 Mbps)"] -->|Demuxer| B["NVDEC Donanımsal<br/>Çözücü (VRAM)"]
    B -->|"Zero-Copy NV12→RGB<br/>0.93 ms"| C["ColorOp (Fused)<br/>RGB→HSV + Maske<br/>1.51 ms"]
    C -->|"VRAM In-Place"| D["Retinex Fast<br/>Log-Domain Blur<br/>3.82 ms"]
    D -->|"VRAM In-Place"| E["Convolution<br/>HSV→RGB + 5x5 + Sharpen<br/>2.78 ms"]
    E -->|"Opsiyonel PBO<br/>+0.43 ms"| F["OpenGL PBO / Ekran<br/>106.25 FPS"]

    style B fill:#1b4332,stroke:#52b788,color:#ffffff
    style C fill:#0d3b66,stroke:#4cc9f0,color:#ffffff
    style D fill:#0d3b66,stroke:#4cc9f0,color:#ffffff
    style E fill:#0d3b66,stroke:#4cc9f0,color:#ffffff
    style F fill:#3c096c,stroke:#c77dff,color:#ffffff
```

### Donanım & Yazılım Konfigürasyonu
- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (Ada Lovelace, `sm_89`)
- **Derleyici & Araç Zinciri:** CUDA Toolkit 13.0 (`nvcc -O3`), MSVC 19.44 (`Release /O2`)
- **Giriş Kaynağı:** 4K (`3840×2160`) HEVC 8-bit, 70 Mbps MP4
- **Referanslar (Baseline):**
    - **OpenCV CPU:** Python 3.12 + OpenCV 4.13.0 (16 CPU Thread)
    - **OpenCV CUDA (`cv2.cuda`):** Ubuntu 22.04, OpenCV 4.10 / CUDA 12.6, 3000 iterasyon (video decode ve host→GPU upload hariç saf GPU pipeline)
- **Metodoloji:** İlk 10 kare ısınma (`WARMUP_FRAMES = 10`) kapsamı dışındadır. GPU zamanlamaları `cudaEventElapsedTime`, 5 dakikalık termal kararlılık koşusu ise `std::chrono::steady_clock` ile ölçülmüştür.

---

## 📊 2. Üçlü Karşılaştırma: OpenCV CPU vs. OpenCV CUDA vs. Kıvılcım CUDA

<p align="center">
  <img src="mdSource/benchmark/charts/fps_comparison.png" alt="4K FPS Karşılaştırması" width="92%"/>
</p>

| Aşama / Metrik (4K, 290 Kare) | OpenCV CPU (16T) | OpenCV CUDA (`cv2.cuda`)* | Kıvılcım CUDA (Release) | Hızlanma (vs. CPU) |
| :--- | :---: | :---: | :---: | :---: |
| **Decode + RGB Dönüşümü** | 50.06 ms | *Hariç* | **0.93 ms** | **53.55x** |
| **ColorOp (HSV + Maske)** | 206.30 ms | — | **1.51 ms** | **137.05x** |
| **Retinex (Log + Blur)** | 197.79 ms | — | **3.82 ms** | **51.72x** |
| **Convolution (5×5 + Sharpen)** | 76.04 ms | — | **2.78 ms** | **27.35x** |
| **Saf Pipeline Toplamı** | **480.13 ms** | **21.50 ms** | **8.11 ms** | **59.20x** *(2.65x vs. cv2.cuda)* |
| **Uçtan Uca Toplam (E2E)** | **530.18 ms** | *Hariç* | **9.05 ms** | **58.62x** |
| **Saf Pipeline FPS** | 2.10 FPS | **46.50 FPS** | **123.50 FPS** | **58.94x** *(2.66x vs. cv2.cuda)* |
| **Uçtan Uca FPS** | **1.90 FPS** | *Hariç* | **110.73 FPS** | **58.36x** |
| **P95 / P99 Kuyruk Gecikmesi** | 593.39 / 629.68 ms | — | **9.56 / 10.66 ms** | **62.08x / 59.09x** |
| **Bellek Ayak İzi (Delta)** | 1,031.21 MB RAM | — | **700.25 MB VRAM** | **-%32.1 bellek** |

> *\*OpenCV CUDA (`cv2.cuda`) ölçümü, aynı RTX 4070 Laptop GPU üzerinde (Ubuntu 22.04, OpenCV 4.10 / CUDA 12.6, 3000 iterasyon) video decode ve host→GPU upload adımları hariç tutularak saf GPU pipeline üzerinden alınmıştır. Kıvılcım E2E değerlerine donanımsal NVDEC decode dahildir.*

<p align="center">
  <img src="mdSource/benchmark/charts/stage_breakdown.png" alt="Aşama Bazlı Gecikme Dağılımı" width="92%"/>
</p>

### Öne Çıkan Mimari Kazanımlar
- **Gerçek Zamanlı 4K Eşiği:** OpenCV CPU 4K'da **1.90 FPS**, `cv2.cuda` ise decode hariç **46.50 FPS** (60 FPS sınırının altında) verirken; Kıvılcım **123.50 FPS** saf pipeline ve **110.73 FPS** uçtan uca (NVDEC dahil) performansıyla 60 Hz / 120 Hz gerçek zamanlı akış gereksinimlerini rahatlıkla aşmaktadır.
- **Hazır GPU Kütüphanesine Karşı 2.65x Avantaj (`cv2.cuda`):** `cv2.cuda` her aşamada ayrı `GpuMat` bellek okuma/yazma trafiği üretirken, Kıvılcım'ın özel kaynaşık (fused) CUDA çekirdekleri saf işlem süresini **21.50 ms**'den **8.11 ms**'ye düşürmektedir.
- **Çekirdek Kaynaşması (Kernel Fusion — 137.05x vs. CPU):** `ColorOp` aşamasında ayrı ara bellek kopyaları yerine VRAM üzerinde kaynaşık çekirdekler kullanılması süreyi `206.30 ms`'den `1.51 ms`'ye indirmiştir.
- **PCIe Darboğazının Ortadan Kalkması (53.55x vs. CPU):** NVDEC donanımsal çözme + doğrudan VRAM üzerinde `NV12 → RGB` dönüşümü sayesinde CPU-GPU arası veri kopyalama maliyeti sıfırlanmıştır.

---

## 🖥️ 3. PBO Çıkış Dönüşümü (`--with-output`) Maliyeti

OpenGL PBO / ekran sunumu öncesinde `float32 [0..1]` verisinin `uint8 [0..255]` cihaz tamponuna dönüştürülmesi (`copyToDeviceUchar`) ayrı olarak ölçülmüştür (`with_output.csv`, 290 kare):

| Metrik | Çıkış Hariç | Çıkış Dahil (`--with-output`) | Fark / Etki |
| :--- | :---: | :---: | :---: |
| **OutputDenorm (`float32 → uint8`)** | 0.00 ms | **0.43 ms** (P50: 0.42 ms) | +0.43 ms |
| **Saf Pipeline (Ort. / P50)** | 8.11 / 8.01 ms | **8.49 / 8.39 ms** | +0.38 ms |
| **Uçtan Uca Süre (Ort. / P50)** | 9.05 / 8.94 ms | **9.43 / 9.33 ms** | +0.38 ms |
| **Uçtan Uca FPS (Ort. / P50)** | 110.73 / 111.89 FPS | **106.25 / 107.18 FPS** | -4.48 FPS (-%4.0) |
| **Uçtan Uca P95 / P99** | 9.56 / 10.66 ms | **10.03 / 10.89 ms** | P95 < 10.1 ms |
| **Motor VRAM Delta** | 700.25 MB | **724.00 MB** | +23.75 MB (`3840×2160×3 B`) |

---

## 🔥 4. 5 Dakikalık Termal ve Bellek Kararlılık Testi (`thermal.csv`)

Dizüstü GPU güç ve termal limitleri altında uzun süreli kararlılığı doğrulamak için motor **300 saniye (5 dakika)** kesintisiz çalıştırılmış ve **30.692 kare** örneklenmiştir:

| Termal Kararlılık Metriği | Ölçülen Değer |
| :--- | :---: |
| **Toplam Süre / İşlenen Kare** | 300.00 saniye / **30,692 kare** |
| **Ortalama Süre / FPS** | **9.77 ms** (**102.31 FPS**) |
| **P50 / P95 / P99 Gecikme** | **9.42 ms** / **11.15 ms** / **14.37 ms** |
| **İlk 30 sn → Son 30 sn P95 Gecikme** | **10.90 ms → 11.06 ms** (**+%1.47** / +0.16 ms) |
| **VRAM Tüketimi (Min / Ort. / Max)** | **700.25 MB / 700.25 MB / 700.25 MB** (`std = 0.00 MB`) |

- **Sıfır Bellek Sızıntısı:** 30.692 kare boyunca VRAM kullanımı tek bir bayt bile artmadan **700.25 MB** seviyesinde sabit kalmıştır.
- **İhmal Edilebilir Termal Kısılma:** 5 dakikalık kesintisiz yük sonunda P95 gecikme artışı yalnızca **+%1.47** olmuş ve motor **100+ FPS** bandını korumuştur.

---

## 🧪 5. Tekrar Üretilebilirlik ve Grafik Üretimi

```powershell
# 1. Kıvılcım CUDA standart 4K profiling
.\cmake-build-release\kivilcim-test\kivilcim-benchmark.exe --mode profiling --csv mdSource/benchmark/kivilcim_4k_benchmark.csv

# 2. Kıvılcım CUDA PBO çıkış dönüşümü dahil profiling
.\cmake-build-release\kivilcim-test\kivilcim-benchmark.exe --mode profiling --with-output --csv mdSource/benchmark/with_output.csv

# 3. Kıvılcım CUDA 5 dakikalık (300 sn) termal kararlılık testi
.\cmake-build-release\kivilcim-test\kivilcim-benchmark.exe --mode profiling --duration 300 --no-verify --csv mdSource/benchmark/thermal.csv

# 4. OpenCV CPU & CUDA baseline testleri
python opencv_baseline.py --mode profiling --csv mdSource/benchmark/opencv_cpu_4k_benchmark.csv

# 5. Tüm karşılaştırma grafiklerini (PNG) ve özet tabloyu üret
python generate_charts.py --data-dir mdSource/benchmark --out-dir mdSource/charts
```