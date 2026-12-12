# Kıvılcım Mimari ve Kodlama Yönergesi

Bu belge Kıvılcım'ın (CudaVisionEngine) modüler mimarisini, dizin düzenini ve
kod yazma kurallarını tek yerde toplar. Projeye kod ekleyen herkes (insan veya
yapay zekâ asistanı) bu kurallara uyar. Bir konu burada tanımlı değilse ve
mevcut koddan da net çıkarılamıyorsa **tahminle karar verilmez, proje sahibine
sorulur.**

Modüllerin ayrıntılı kullanım belgeleri için [README](README.md) ve
[Kullanım Rehberi](mdSource/USAGE.md) sayfalarına bakın. Performans ölçümleri
[PERFORMANCE.md](mdSource/PERFORMANCE.md) içindedir.

---

## 1. Katmanlı mimari

![Sistem Mimarisi](mdSource/SystemArc.png)

```text
&Input ──► Core ──► IO ──┬──► Vision ───┐
                         └──► Graphics ─┤
                                        ├──► (opsiyonel) UI / Sırça ──► &Output
                                        └──────────────────────────────► &Output
```

| Katman | Modül | Görev |
| --- | --- | --- |
| 0 | `kivilcim-core` | Donanım tespiti ve seçimi, CUDA bellek sahipliği, kaynak ömrü, ortak veri tipleri, hata yönetimi. Her zaman derlenir. |
| 0½ | `kivilcim-utility` | Alan yardımcıları: ROI tipleri (dikdörtgen, çokgen), seçimden maske üretimi, koordinat dönüşümleri. Vision, UI ve ileride yapay zekâ modülleri ortak kullanır. |
| 1 | `kivilcim-io` | Dış dünya ile motor arasındaki sınır: STB, FFmpeg demux, NVDEC decode, `.obj` / `.kvlcm` parse, network stream. |
| 2 | `kivilcim-vision` | Görüntü/video CUDA kernel'ları ve zincirlenebilir işlem arayüzü (`EngineFactory`). |
| 2½ | `kivilcim-depth` | Eklenti: Fiziksel Katman motoru — tek görüntüden derinlik tahmini, izohips çıkarma, izohips/alanlardan derinlik üretme. UI içermez. |
| 2 | `kivilcim-graphics` | Sahne, ray tracer/renderer, shader, parçacık sistemi, CUDA–OpenGL texture köprüsü. |
| 3 | `kivilcim-ui` | ImGui tabanlı **Sırça** arayüzü ve ana uygulama (`CudaVisionEngine`). Opsiyoneldir. |
| — | `kivilcim-test` | Arayüzden bağımsız benchmark ve test hedefleri. |

Temel ilke: **Vision ve Graphics UI olmadan da kullanılabilir.** UI motorun
zorunlu parçası değil, motorun üzerine oturan bir frontend'dir.

### Eklenti (plugin) yaklaşımı

Her modül ayrı bir CMake hedefidir ve yalnızca alt katmanlara bağımlıdır.
Donanıma özel kod ayrı backend hedefleri olarak eklenir; kullanılmayan backend
derlenmek zorunda değildir. Şu an yalnızca NVIDIA/CUDA backend'i vardır.
Gelecekteki hedefler:

```text
kivilcim-cuda-vision    (bugünkü kivilcim-vision)
kivilcim-amd-vision
kivilcim-intel-vision
kivilcim-cpu-vision
```

Core yalnızca derlenmiş ve mevcut donanımda çalışabilen backend'ler arasından
seçim yapar. Kontrol akışı (Core'un çalışma zamanında yönlendirmesi) ile derleme
bağımlılığı aynı şey değildir: Core, Vision veya UI başlıklarını include etmez.

---

## 2. Dizin haritası

```text
CudaVisionEngine/
├── CMakeLists.txt              # Kök: CUDA mimarisi, GLFW/FFmpeg FetchContent, add_subdirectory
├── main.cpp / main.h           # Sırça uygulamasının giriş noktası (kivilcim-ui hedefinde derlenir)
├── ARC.md                      # Bu belge
├── README.md
├── mdSource/                   # Belgeler, diyagramlar, benchmark CSV ve grafikleri
├── assets/                     # Çalışma zamanı test varlıkları (git'e dahil değil)
│   ├── assets/                 # Görsel, video, .cube LUT
│   └── assets-graphics/        # materials/*.kvlcm, models/*.obj, scenes/*.kvlcm
├── lib/                        # stb_image*.h, nvcuvid.lib (git'e dahil değil)
├── lib-assets/                 # UI varlıkları: cursor/, font/, icons/, logo.png (git'e dahil değil)
│   └── icons/                  # Cam Tüy ikon seti (200 ikon): tanımlar, üretici, svg/, atlas PNG
│
├── kivilcim-core/
│   ├── include/
│   │   ├── Cuda/               # CudaBuffer.cuh, CudaError.h, HardwareDetector.h, HardwareInfoData.h
│   │   └── SceneDescription.h  # IO ve Graphics arasında ortak sahne planı
│   └── src/Cuda/
│
├── kivilcim-utility/           # Kutil: ROI ve seçim yardımcıları
│   ├── include/Roi/            # RoiRect.h, RoiPolygon.h
│   └── src/Roi/
│
├── kivilcim-depth/             # Kdepth: Fiziksel Katman motoru (eklenti)
│   ├── include/Depth/          # DepthMap, DepthEstimator, HeuristicDepthEstimator, ContourExtractor,
│   │                           # DepthSynthesizer, DepthLayerDocument, DepthShapes, DepthPalette
│   └── src/Depth/
│
├── kivilcim-io/
│   ├── include/
│   │   ├── IDataSource.h, IRenderTarget.h          # Soyut kaynak/hedef arayüzleri
│   │   ├── StbImageSource.h, StbImageTarget.h
│   │   ├── GlfwWindowTarget.h, GlfwInteropTarget.h # Pencere / PBO adaptörleri
│   │   ├── NetworkStream.h
│   │   ├── Video/              # Demuxer.h (FFmpeg), NvDecoder.h (NVDEC)
│   │   ├── kvlcm/              # KvlcmSceneParser.h, MaterialLoader.h, ObjLoader.h
│   │   └── nv_sdk_interface/   # NVIDIA Video Codec SDK başlıkları (dokunulmaz)
│   └── src/  (aynı alt yapı: Video/, ...)
│
├── kivilcim-vision/
│   ├── include/
│   │   ├── EngineFactory/EngineFactory.cuh   # Yüksek seviye, zincirlenebilir arayüz
│   │   ├── OperationWrapper.cuh              # Düşük seviye kernel başlatıcıları
│   │   └── Kernels/<Kategori>.cuh            # __global__ bildirimleri
│   └── src/
│       ├── EngineFactory/EngineFactory.cu            # Kurucu, bellek, upload/download
│       ├── EngineFactory/EngineFactory_<Kategori>.cu # Kategori başına zincir metodları
│       ├── Wrapper/OperationWrapper.cu               # Ortak yardımcılar (calculateGrid vb.)
│       ├── Wrapper/OW_<Kategori>.cu                  # Kategori başına wrapper implementasyonu
│       └── Kernels/<Kategori>.cu                     # Kernel gövdeleri
│
├── kivilcim-graphics/
│   ├── include/
│   │   ├── Scene.cuh, SceneBuilder.h, Types3D.cuh
│   │   ├── Renderer3D.cuh, RayTracer.cuh
│   │   ├── Shaders.cuh, ElementaryNodes.h, Shaders/LiquidShader.cuh
│   │   ├── ParticleSystem/ParticleSystem.cuh
│   │   └── TextureUtility/     # TextureUtility.h (GL texture), CudaDynamicTexture.cuh (CUDA–GL surface)
│   └── src/  (aynı alt yapı)
│
├── kivilcim-ui/
│   ├── include/
│   │   ├── MainUI.h                         # Uygulama kabuğu: modlar, paneller, callback köprüleri
│   │   ├── w_TopPanel.h, w_LeftPanel.h,
│   │   │   w_RightPanel.h, w_BackgroundPanel.h   # Başlangıç ekranı panelleri (w_ = window)
│   │   ├── Workspace.h, WorkspaceTopPanel.h, CanvasPanel.h   # Düzenleme (çalışma alanı) modu
│   │   ├── PreferencesPanel.h
│   │   ├── Layers/             # Quick*Toolbox.h, WorkspaceToolboxes.h, ToolboxIconButton.h
│   │   ├── Tools/              # Gelişmiş editörler (DepthLayerEditor.h: Fiziksel Katman oluşturucu)
│   │   ├── Data/               # Kdata: *Data.h durum yapıları, ToolRegistry.h
│   │   ├── Persistence/        # KvlcmSerializer.h (proje / tercih kaydı), AppPaths.h (kullanıcı klasörleri), ThumbnailCache.h
│   │   ├── Processing/         # AdjustmentPipeline.h (proxy, ayar zinciri, katman birleştirme), LayerStack.h
│   │   ├── Theme/              # SircaTheme.h: fontlar, açık/koyu palet, stil profilleri
│   │   ├── AssetsManager/      # IconManager.h, IconAtlasLayout.h (üretilmiş)
│   │   └── ImGUI/              # Dear ImGui kaynakları ve backends/ (dokunulmaz)
│   └── src/  (aynı alt yapı)
│
└── kivilcim-test/
    ├── include/
    └── src/Benchmark/VideoBenchmark.cpp   # kivilcim-benchmark hedefi
```

---

## 3. CMake hedefleri ve bağımlılık yönü

| Hedef | Tür | Bağlandığı hedefler |
| --- | --- | --- |
| `kivilcim-core` (`Kivilcim::Core`) | STATIC | `CUDA::cudart` (public), `glfw` (private) |
| `kivilcim-utility` | STATIC | `kivilcim-core` |
| `kivilcim-vision` | STATIC | `kivilcim-core`, `CUDA::cudart` |
| `kivilcim-depth` | STATIC | `kivilcim-core`, `kivilcim-utility`, `kivilcim-vision`, `CUDA::cudart` |
| `kivilcim-io` | STATIC | `kivilcim-core`, `glfw`, `OpenGL::GL`, `CUDA::cuda_driver`, `nvcuvid`, FFmpeg |
| `kivilcim-graphics` | STATIC | `kivilcim-vision`, `kivilcim-io`, `OpenGL::GL`, `glfw` |
| `CudaVisionEngine` | EXE (`kivilcim-ui/`) | core, utility, depth, io, graphics, vision, `glfw`, `OpenGL::GL` + ImGui kaynakları |
| `kivilcim-benchmark` | EXE (`kivilcim-test/`) | `kivilcim-vision`, `kivilcim-io`, `CUDA::cudart` |

```text
kivilcim-core
├── kivilcim-utility
├── kivilcim-vision    (ROI gerektiğinde → utility)
├── kivilcim-io
├── kivilcim-graphics  (→ vision, io)
└── kivilcim-depth     (→ utility, vision)

kivilcim-ui   → core + utility + depth + vision + io + graphics
kivilcim-test → ihtiyaç duyduğu alt modüller (UI'a bağlanmaz)
```

Kurallar:

- Bağımlılık yalnızca **aşağı doğru** kurulur. Alt katman üst katmanın
  başlığını include etmez (ör. Graphics veya IO, UI başlığı kullanmaz).
- Her modülün `CMakeLists.txt` dosyası aynı bölüm sırasını izler:
  `SOURCE DOSYALARI → TARGET → TARGET PROPERTIES → INCLUDE → DEPENDENCIES`,
  bölümler `# ====` başlıklarıyla ayrılır.
- Kütüphane modülleri kaynakları `file(GLOB_RECURSE ... CONFIGURE_DEPENDS)` ile
  `src/` altından toplar; C++20 ve CUDA 20 standardı hedef özelliği olarak
  sabitlenir.
- Yeni modül `kivilcim-<ad>` olarak adlandırılır, `include/` + `src/` düzenini
  kullanır ve kök `CMakeLists.txt` içinde `add_subdirectory` ile eklenir.

---

## 4. Kaynak sahipliği ve veri akışı

1. **Core belleği tahsis eder ve sahiplenir.** CUDA tahsisleri RAII tabanlı
   `CudaBuffer<T>` ile yapılır (kopyalanamaz, taşınabilir).
2. **Vision / Graphics sahiplenmeyen görünüm kullanır:** `CudaBufferView<T>`
   veya ham `d_` pointer. Görünüm, sahibinden uzun yaşamaz.
3. **UI yalnızca sonucu gösterir:** Graphics'in verdiği texture kimliğini
   `ImGui::Image` ile çizer; piksel decode, STB çağrısı veya GL texture üretimi
   panel dosyalarında yapılmaz.
4. Kaynağı oluşturan sahip, yaşam döngüsü sonunda kaynağı bırakır.
5. Frame döngüsü içinde `cudaMalloc` / dosya açma / LUT yükleme yapılmaz;
   bunlar döngü öncesinde bir kez hazırlanır ve tekrar kullanılır.

Görüntü temsilleri (UI için):

| Temsil | Amaç | Önerilen uzun kenar |
| --- | --- | ---: |
| Tam çözünürlük | Nihai işlem ve dışa aktarma | — |
| Workspace proxy | Ekrana sığan çalışma görüntüsü | ≤ 2048 px |
| Filtre önizleme | Ayar sürüklenirken önizleme | ~1024 px |
| Thumbnail | Liste ve panel gösterimi | ~256 px |

Her panel için ayrı tam çözünürlüklü kopya tutulmaz.

---

## 5. Vision'a yeni işlem ekleme

Vision dört katmanlı bir yapı kullanır. Yeni bir işlem (ör. `Vignette`
kategorisinde `applyVignette`) eklenirken **dört dosyaya da** dokunulur ve
dosya adı kategoriyle eşleşir:

| Sıra | Dosya | İçerik |
| --- | --- | --- |
| 1 | `include/Kernels/<Kategori>.cuh` + `src/Kernels/<Kategori>.cu` | `__global__` kernel bildirimi ve gövdesi |
| 2 | `include/OperationWrapper.cuh` + `src/Wrapper/OW_<Kategori>.cu` | `static` wrapper: grid/block hesabı (`calculateGrid`), kernel başlatma, `checkKernelError("...")` |
| 3 | `include/EngineFactory/EngineFactory.cuh` + `src/EngineFactory/EngineFactory_<Kategori>.cu` | Zincirlenebilir metod, `EngineFactory&` döndürür |
| 4 | `mdSource/USAGE.md` / README özellik listesi | Gerekirse kullanım örneği |

Kalıplar:

```cpp
// Yerinde (in-place) işlem
EngineFactory& EngineFactory::isolateColor(float targetHue, float tolerance) {
    OperationWrapper::isolateColor(d_data, width, height, channels, targetHue, tolerance);
    return *this;
}

// Yerinde olmayan işlem: geçici buffer'a yaz, pointer'ları takasla
EngineFactory& EngineFactory::applySharpen() {
    OperationWrapper::applySharpen(d_data, d_temp_data, width, height, channels);
    std::swap(d_data, d_temp_data);
    return *this;
}
```

- Kernel adı, wrapper adı ve `EngineFactory` metod adı mümkün olduğunca aynıdır
  (`temperatureAdjustment` kernel'ı ↔ `OperationWrapper::temperatureAdjustment`
  ↔ `EngineFactory::applyTemperature`). Kernel ile aynı adı taşıyan wrapper
  içinde global kernel `::kernelAdı<<<...>>>` ile çağrılır.
- `EngineFactory` kurucuda yalnızca `dataBuffer`, `tempDataBuffer` ve min/max
  tamponlarını ayırır. Yalnızca bazı işlemlerin kullandığı çalışma buffer'ları
  (`CudaBuffer<T>` üyesi) ilk kullanımda özel bir `ensure<Ad>Buffer()` ile
  ayrılır ve sonra yeniden kullanılır; işlem metodu ilk satırında bunu çağırır.
- Güncel görüntü her zaman `d_data`'dadır (takaslar sonrası da).
  `dataBuffer.data()` doğrudan okunmaz; `getDeviceData()`, `downloadFrame()`,
  `copyToDeviceUchar()` `d_data` üzerinden çalışır.
- Renk uzayına bağlı işlemlerden önce beklenen uzaya geçilir (`rgbToHsv()`),
  görüntülenecek çıktıda zincir sonunda RGB'ye dönülür.

---

## 6. UI (Sırça) yapısı

- `MainUI` uygulama kabuğudur: ImGui context'i, fontlar, stil, `AppMode`
  (`START_SCREEN` / `WORKSPACE`) ve paneller arası callback köprüleri buradadır.
- Başlangıç ekranı panelleri `w_` önekli dosyalardadır (`w_LeftPanel` → sınıf
  `LeftPanel`). Çalışma alanı bileşenleri önek almaz (`Workspace`,
  `CanvasPanel`, `WorkspaceTopPanel`).
- Çalışma alanındaki araç kutuları `Layers/` altında `Quick<Ad>Toolbox`
  olarak adlandırılır; her araç kutusunun kendi `.h`/`.cpp` çifti vardır.
  Yerleşim ve ortak ölçüler için aşağıdaki "Çalışma alanı yerleşimi"ne bakın.
- **Tek doğruluk kaynağı** `Kdata::WorkspaceStateData`'dır. Paneller
  `render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight)`
  imzasıyla durumu alır; kendi içinde kalıcı iş verisi tutmaz.
- Paneller arası haberleşme `std::function` callback'leriyle yapılır:
  `setOn<Olay>Callback(...)` / üye `on<Olay>`.
- Araç tanımları (ad, ikon, tooltip) `UIRegistry::ToolRegistry` içinde toplanır;
  yeni araç önce `Kdata` enum'una, sonra registry'ye eklenir.
- Ağır CPU işi (görsel yükleme/küçültme) worker thread'de, GL texture üretimi
  render thread'inde yapılır.

### Başlangıç ekranı ilkeleri

Başlangıç ekranı (`TopPanel`, `LeftPanel`, `RightPanel`, `BackgroundPanel`)
kullanıcıyı en az adımla çalışma alanına taşımak için tasarlanmıştır. Yeni
özellik eklenirken bu ilkeler korunur:

- **Oluşturulan proje hemen açılır.** Görsel bırakmak / seçmek veya
  "Oluştur ve aç" projeyi kütüphaneye ekler ve doğrudan çalışma alanına geçer.
- **Kart tek tıkla açılır.** Diğer işlemler (favori, yeniden adlandır,
  klasörde göster, çöp kutusu) kartın üzerine gelince çıkan eylem şeridindedir.
- **Silme önce çöp kutusuna gider.** Kütüphane dosyasında `IS_TRASHED: 1` ve
  `TRASHED_AT` olarak işaretlenir; geri yüklenebilir. Kalıcı silme yalnızca
  kütüphaneden kaldırır, diskteki görsel ve proje klasörüne dokunmaz.
- **Kısayollar:** `Enter` son projeyi açar, `Ctrl+O` görselden proje başlatır,
  `Ctrl+N` yeni proje adına odaklanır. Bir metin alanı veya açılır pencere
  aktifken kısayollar çalışmaz.
- **Sürükle-bırak** yalnızca "Yeni proje" panelindeki bırakma alanında kabul
  edilir (GLFW drop callback'i `MainUI` içinde toplanır).
- Paneller pencere boyutuna göre yerleşir; sabit genişlik yalnızca sağ panelde
  (`RightPanel::getPanelWidth()`) tanımlıdır, sol panel kalan alanı kullanır.

### Çalışma alanı yerleşimi

```
┌ WorkspaceTopPanel: logo · menüler ··· tema · ayarlar │ _ □ ✕ ────────┐
│ [Baz Bar][bağlam barı]                       ┌ Özellikler ────────┐  │
│ ┌───┐ ┌──────── CanvasPanel ───────┐ ┌───┐   │ QuickInspector     │  │
│ │Sol│ │                            │ │Sağ│   └────────────────────┘  │
│ │   │ │                            │ │   │   ┌ Katmanlar ─────────┐  │
│ └───┘ └────────────────────────────┘ └───┘   └────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

- **Üst Araç Paneli** sol üsttedir ve `Icon` enum'undaki gruplara göre ayrılır:
  `QuickBaseToolbox` (Baz Bar: geri al, yinele, döndür, yakınlaştır, aynala)
  her zaman görünür; hemen sağında `QuickContextToolbox` aktif tuval aracına
  göre tek bir bar çizer:

  | Aktif araç | Bar | İçerik (`Kdata` bağlamı) |
  | --- | --- | --- |
  | `SELECT_RECTANGLE`, `SELECT_FREE` | `QuickSelectionToolbox` | Mod, yumuşatma (`selectionCtx`) |
  | `CROP` | `QuickCropToolbox` | Oran, onayla / iptal (`cropCtx`) |
  | `BRUSH`, `ERASE`, `COLOR_PICKER` | `QuickDrawToolbox` (Çizim Bar) | Fırça / silgi, boyut, sertlik veya opaklık, renk |
  | `SHAPES` | `QuickShapeToolbox` (Şekil Bar) | Şekil türü, kontur / dolgu, kalınlık, renk (`shapeCtx`) |
  | `TEXT` | `QuickTextToolbox` (Metin Bar) | Boyut, renk, hizalama, kalın / italik (`textCtx`) |

  `MOVE` ve araç seçilmemiş durumda yalnızca Baz Bar görünür. Yeni bir araç
  bar isterse yeni `Quick<Ad>Toolbox` eklenir ve `QuickContextToolbox` içindeki
  `switch` ile `hasBar()` güncellenir.
- **Sol Araç Paneli** (`QuickLeftToolbox`) ana araçları listeler; alt seçimler
  (silgi, şekil türü) bağlam barında yapılır ve sol panelde ana araç seçili
  görünür (`QuickLeftToolbox::isToolActive`).
- **Sağ Araç Paneli** (`QuickRightToolbox`) ayar araçlarını listeler; seçilen
  ayarın kaydırıcıları `QuickInspectorToolbox` içinde açılır.
- Ölçüler `ToolboxUI` (`Layers/ToolboxIconButton.h`) içindedir:
  `PANEL_MARGIN`, `iconSide()`, `buttonSide()`, `barHeight()`. Tuvalin kenar
  boşlukları `WorkspaceToolboxes` tarafından bu değerlerden hesaplanır;
  paneller sabit piksel konumu yazmaz.
- Araç kutuları stillerini `ToolboxUI::pushFloatingPanelStyle()` (yüzen barlar)
  ve `pushDockedPanelStyle()` (özellikler, katmanlar) ile alır; ikon butonları
  `ToolboxUI::toolButton()` ile çizilir.

### Tema ve tipografi

Renk, font ve stil ölçüleri `Kui::SircaTheme` içinde toplanır. Paneller sabit
renk (`IM_COL32(...)`, `ImVec4(...)`) yazmaz; `SircaTheme::palette()` alanlarını
kullanır. İçerik renkleri (şeffaflık deseni, kullanıcının seçtiği renk) istisnadır.

| Rol | Font | Boyut | Kullanım |
| --- | --- | ---: | --- |
| `FontRole::BODY` | Inter 18pt Regular | 15 px | Gövde metni, giriş alanları |
| `FontRole::MEDIUM` | Inter 18pt Medium | 15 px | Değerler, buton ve kart başlıkları |
| `FontRole::TITLE` | Inter 18pt SemiBold | 21 px | Panel ve bölüm başlıkları |
| `FontRole::SMALL` | Inter 18pt Regular | 13 px | İkincil etiketler, meta bilgisi |

- Başlık ve vurgular `SircaTheme::pushFont(FontRole::...)` / `popFont()` ile
  yapılır; `SetWindowFontScale` kullanılmaz.
- **Stil profilleri:** `ThemeSurface::WELCOME` 30 px kontrol, 1 px ince kenar
  ve 5 px köşe kullanır. `ThemeSurface::WORKSPACE` aynı palet ve fontlarla
  biraz daha sıkı ölçüler (`FramePadding` 8×5) kullanır; araç çubukları kendi
  buton ölçülerini `ToolboxUI` üzerinden uygular. `MainUI` her karede moda
  göre doğru profili uygular.
- **Açık/koyu tema** başlangıç ekranı, çalışma alanı ve ayarlar penceresinde
  geçerlidir. Tercih `PreferenceData::theme` alanında tutulur ve tercih
  dosyasına `THEME:` olarak yazılır; iki üst bardaki tema butonu ve ayarlardaki
  "Görünüm" seçeneği değiştirir. Çalışma alanındaki buton
  `WorkspaceStateData::themeToggleRequested` bayrağını kaldırır, `MainUI`
  tercihi değiştirip kaydeder.
- **Arka plan kıvılcımları** temaya göre çizilir: zemin rengi paletteki
  `sceneBackground` alanından `Renderer3D::setClearColor()` ile verilir.
  Koyu temada parçacıklar `ParticleBlendMode::ADDITIVE` ile eklenerek parlar,
  açık temada `ParticleBlendMode::MULTIPLY` ile zemini turuncuya koyulaştırır.
  Kıvılcımların üzerine tam örtü çizilmez; paneller yarı saydamdır.
- Sağ paneldeki likit shader'ın üzerine palette tanımlı bir örtü
  (`shaderScrim`) çizilir; shader hareketi hissedilir ama metin kontrastını
  yutmaz.

### Çalışma alanında görüntü işleme

- `Kui::AdjustmentPipeline` (`Processing/`) proje açılınca görseli bir kez
  okur, uzun kenarı ≤ 2048 px'lik proxy'ye küçültür
  (`TextureUtility::loadFittedPixels`) ve RGB bayt halini VRAM'de saklar.
- `AdjustmentContext` değiştiği karede zincir bu değişmeyen proxy'den yeniden
  çalışır ve sonucu `CudaDynamicTexture::updateFromDeviceData` ile doğrudan
  GL dokusuna yazar (CPU kopyası yok). Değişmediyse hiçbir şey yapmaz.
- Zincir sırası: RGB (pozlama → sıcaklık → ton → parlaklık → kontrast →
  gölge/ışık → gama) → HSV (ton açısı → doygunluk → açıklık) → RGB
  (bulanıklık → netlik). Etkisiz değerdeki adımlar atlanır.
- Işık ayarları (parlaklık, kontrast, gölge/ışık, gama) `*Rgb` sürümleriyle
  yapılır. HSV sürümleri yalnızca V'yi değiştirdiği için siyaha yakın
  piksellerde kararsız S/H değerlerini renkli gürültüye çevirir; HSV yalnızca
  ton ve doygunluk gibi renk işlemleri için kullanılır.
- Tuval `ProjectData::proxyID` dokusunu, yoksa kütüphane dokusunu gösterir.
  Tam çözünürlük ekrana yüklenmez; dışa aktarma ve "uygula" adımı aynı zinciri
  tam çözünürlükte çalıştıracaktır.

### Katman sistemi

- `Kdata::LayerData` katmanların tanımını tutar (indeks 0 en alt). İçerik
  `Kui::LayerStack`'tedir: piksel katmanı proxy boyutunda RGBA8 tampon,
  fiziksel katman `Kdepth::DepthLayerDocument`; arka planın içeriği
  `AdjustmentPipeline`'daki ayarlanmış görüntüdür.
- Yapısal işlemler (ekle, çoğalt, sil, yukarı/aşağı) menü ve panelden
  `LAYER_*` eylemi olarak ateşlenir; `LayerStack::handleAction` her karede
  işler ve eylemi `NONE`'a çeker. Görünürlük, kilit, ad, opaklık ve karışım modu
  doğrudan katman verisinde değişir.
- Kurallar: arka plan her zaman en alttadır, silinemez ve taşınamaz; kilitli
  katman silinmez ve taşınmaz; fiziksel katman şimdilik çoğaltılamaz.
- Birleştirme: `AdjustmentPipeline` ayarlanmış arka planı RGBA tampona alır,
  görünür piksel katmanlarını alttan üste opaklık ve karışım moduyla
  (`Kernels/LayerComposite.cu`) bindirir ve dokuya yazar. Ayarlar değişirse zincir,
  yalnızca katmanlar değişirse yalnızca birleştirme yeniden çalışır.
- Fiziksel (DEPTH) katmanlar birleştirmeye girmez ve tuvalde görünmez.

### Fiziksel Katman (kivilcim-depth)

- Amaç: sahnenin derinliğini sanal ışıklandırma ve grafik araçlarına vermek.
  Işıklandırmanın kendisi ayrı bir araçtır.
- Veri: çalışma çözünürlüğünde (uzun kenar ≤ 1024 px) tek kanallı derinlik
  haritası; 1 = yakın, 0 = uzak; satır 0 alt kenar (proxy ile aynı düzen).
- Otomatik mod: `DepthEstimator` arayüzü taban derinliği üretir. Bugün
  `HeuristicDepthEstimator` (Vision `Kernels/DepthAnalysis.cu`: odak, pus,
  dikey konum) kullanılır; yapay zekâ modeli aynı arayüzü uygulayıp
  `DepthLayerDocument::setEstimator` ile takılır.
- İzohipsler `ContourExtractor` ile haritadan çıkarılır (marching squares +
  Douglas-Peucker). Kullanıcı nokta sürükler, seviye değiştirir, yeni hat veya
  alan (tek derinlik / gradyan) çizer.
- `DepthSynthesizer`: sonuç = taban + Δ. Hat ve alan pikselleri kısıttır,
  aradaki Δ Laplace ile (kaba-ince Jacobi, GPU) doldurulur. Düzenlenmeyen
  hatlarda Δ ≈ 0 olduğu için değişiklik yereldir. Elle modda taban sabittir.
- Editör UI'dadır (`Tools/DepthLayerEditor`); "Katmanlara ekle" belgeyi
  `LayerStack`'e "Fiziksel Katman" adıyla taşır. Katmana çift tık editörü açar.
- Vision'daki birleştirme ve derinlik ipucu kernelleri zincirlenebilir görüntü
  işlemi olmadığı için yalnızca `OperationWrapper` katmanına kadar çıkar
  (`EngineFactory` metodu yoktur).

### Kullanıcı dosyaları

Kullanıcıya ait dosyalar kaynak koda yazılmış mutlak yollarla değil,
`Kui::AppPaths` üzerinden bulunur:

| Dosya | Konum |
| --- | --- |
| Proje kütüphanesi | `%APPDATA%/Sirca/sirca_workspace.kvlcm-project-library` |
| Tercihler | `%APPDATA%/Sirca/user_prefs.kvlcm-user-pref` |
| Kart küçük resim önbelleği | `%APPDATA%/Sirca/thumbs/*.kthumb` (`ThumbnailCache`) |
| Yeni proje varsayılan klasörü | `Belgeler/KivilcimProjects` |

Eski sürümlerin Masaüstü'ne yazdığı dosyalar ilk açılışta bir kez yeni konuma
kopyalanır (`AppPaths::migrateLegacyFile`); eski dosya silinmez.

---

## 7. Kodlama kuralları

### 7.1 Dosyalar

| Kural | Örnek |
| --- | --- |
| Dosya adı, içindeki ana sınıfın adıyla aynıdır (PascalCase). | `EngineFactory.cuh`, `NvDecoder.h` |
| CUDA sözdizimi (`__global__`, `__device__`, `<<<>>>`, CUDA tipleri) içeren başlık `.cuh`, kaynak `.cu`; saf C++ `.h` / `.cpp`. | `Scene.cuh`, `TextureUtility.h` |
| Büyük sınıfların implementasyonu kategoriye göre bölünür: `<Sınıf>_<Kategori>.cu`. | `EngineFactory_Retinex.cu` |
| Wrapper dosyaları `OW_<Kategori>.cu`. | `OW_ToneAdjustment.cu` |
| Public başlık `include/`, implementasyon `src/` altında, aynı alt klasör yapısıyla. | `include/Video/Demuxer.h` ↔ `src/Video/Demuxer.cpp` |
| Çalışma zamanı varlıkları (`png`, `obj`, `kvlcm`, shader) kaynak kod klasörlerine konmaz. | `assets/`, `lib-assets/` |

### 7.2 Header koruması

Yeni başlıklar `#ifndef` koruması kullanır. Makro adı
`KIVILCIM_<MODÜL>_<ALT_KLASÖR>_<DOSYA>_<UZANTI>` biçimindedir, kapanışta
yorumla tekrar edilir:

```cpp
#ifndef KIVILCIM_CORE_CUDA_CUDABUFFER_CUH
#define KIVILCIM_CORE_CUDA_CUDABUFFER_CUH
// ...
#endif // KIVILCIM_CORE_CUDA_CUDABUFFER_CUH
```

Mevcut `#pragma once` ve `CUDAVISIONENGINE_*` korumalı dosyalar, o dosyaya
başka bir sebeple dokunulmadıkça değiştirilmez.

### 7.3 Namespace

Yeni kod modülünün kısa namespace'i içinde yazılır:

| Modül | Namespace |
| --- | --- |
| core | `Kcore` |
| utility | `Kutil` |
| depth | `Kdepth` |
| vision | `Kvision` |
| io | `Kio` |
| graphics | `Kgraphics` |
| ui | `Kui` |
| ui veri yapıları (`Data/`) | `Kdata` |
| test | `Ktest` |

Dosya içi yardımcılar isimsiz `namespace { ... }` içinde tutulur. Mevcut
namespace'siz sınıflar (`EngineFactory`, `Demuxer`, paneller vb.) ve
`Kivilcim::Core::Cuda` gibi eski uzun namespace'ler toplu refactor kararı
alınmadan taşınmaz.

### 7.4 İsimlendirme

| Öğe | Kural | Örnek |
| --- | --- | --- |
| Sınıf / struct | PascalCase | `EngineFactory`, `ParticleSystem` |
| Durum/veri yapısı | `...Data` soneki | `LayerData`, `ProjectData` |
| Araç bağlamı | `...Context` soneki | `BrushToolContext` |
| Soyut arayüz | `I` öneki | `IDataSource`, `IRenderTarget` |
| Metod / fonksiyon | camelCase, fiil ile başlar | `uploadFrame()`, `loadManifest()` |
| Zincirlenebilir Vision metodu | `apply<İşlem>` veya dönüşüm adı | `applyGamma()`, `rgbToHsv()` |
| Getter | `get<Ad>()`, bool için `is/has<Ad>()` | `getWidth()`, `hasActiveLayer()` |
| Callback | `setOn<Olay>Callback()` / üye `on<Olay>` | `setOnCloseCallback()` |
| Statik metod | Diğer metodlarla aynı: camelCase | `TextureUtility::loadTextureFromFile()` |
| Üye değişken | camelCase, önek/sonek yok | `width`, `dataBuffer`, `projectStack` |
| Cihaz (GPU) pointer'ı | `d_` öneki | `d_data`, `d_temp_data`, `d_lutArray` |
| Host pointer'ı (cihaz karşılığıyla aynı yerde) | `h_` öneki | `h_kernel` |
| Sabit | `constexpr`, UPPER_SNAKE | `WINDOW_WIDTH`, `MAX_FRAME_DELTA_SECONDS` |
| Enum | `enum class`, değerler UPPER_SNAKE | `AppMode::START_SCREEN` |
| Kernel | camelCase, iş adını taşır | `temperatureAdjustment`, `rgbToHsv` |
| Kernel içi yardımcı/aşama kernel'ı | `k_` öneki | `k_MinMaxReduction`, `k_GaussianHorizontalV` |
| Graphics düğüm / hazır shader fonksiyonu | `n` / `s` öneki | `nFresnel`, `sQuantumGlitch` |
| Parçacık sistemi katman kernel'ı | `p` öneki | `pKinematicLayer` |

Projede tek isimlendirme stili kullanılır. Bu tabloya uymayan bir sınıfa yeni
metod eklenecekse, sınıfın mevcut metodları da aynı adımda bu stile çevrilir
ve tüm çağrı yerleri güncellenir; bir sınıf içinde iki stil bırakılmaz.

### 7.5 Include düzeni

```cpp
#include "EngineFactory/EngineFactory.cuh"   // 1. Bu dosyanın kendi başlığı

#include "Kernels/Normalization.cuh"         // 2. Proje başlıkları (modül include kökünden)
#include "OperationWrapper.cuh"

#include <cuda_runtime.h>                    // 3. Üçüncü parti / sistem

#include <cstddef>                           // 4. Standart kütüphane
#include <stdexcept>
```

- Proje başlıkları `"..."`, sistem ve üçüncü parti başlıklar `<...>` ile.
- Yollar hedefin public include kökünden yazılır; `../../` zincirleri
  kullanılmaz.
- Bir modül başka bir modülün `src/` dosyasını derlemez veya include etmez.
- FFmpeg gibi C kütüphaneleri `extern "C" { ... }` içinde include edilir.

### 7.6 Sınıf tasarımı

- GPU kaynağı tutan sınıflar RAII uygular; kopyalama `= delete`, gerekiyorsa
  taşıma desteklenir.
- Dönüş değeri göz ardı edilmemesi gereken fonksiyonlar `[[nodiscard]]`,
  hata fırlatmayanlar `noexcept`, tek argümanlı kurucular `explicit` olur.
- Bağımsız `static` yardımcı fonksiyonlar bir sınıfta toplanabilir
  (`OperationWrapper`, `TextureUtility`), ancak durum taşımaz.

### 7.7 Hata yönetimi ve loglama

- CUDA runtime çağrıları Core'daki `throwIfFailed(result, "islemAdi")` ile
  kontrol edilir; hata `CudaException` olarak fırlatılır.
- Kernel başlatmalarından sonra wrapper içinde `checkKernelError("...")` çağrılır.
- Konsol mesajları `[Bileşen] Mesaj` biçimindedir; Windows konsolunda bozulma
  olmaması için konsol metinlerinde Türkçe karakter kullanılmaz:
  `[EngineFactory] Core bellek kaynaklari hazir`.
- `main()` ve uygulama giriş noktaları `std::exception` yakalayıp
  `[Kivilcim] Kritik hata:` ile raporlar, `1` döndürür.

### 7.8 Yorumlar

- Yorumlar Türkçedir. Ne yapıldığını değil, **neden** yapıldığını anlatır.
- Bölüm ayırıcı olarak `// ====` blokları kullanılır.
- Dışarıya açılan sınıf ve fonksiyonlarda kısa açıklama başlıkta yazılır.

---

## 8. Arayüz ikonları (Cam Tüy)

Sırça'nın ikon dili adından gelir: **sırça** hem cam hem bir kuş adıdır.

| Kural | Açıklama |
| --- | --- |
| Izgara | 24×24 birim, çizim her kenarda ~2 birim boşluk bırakır ve merkezlenir. |
| Likit çizgi | Konturlar sabit kalınlıkta değildir: `swell` (ortası kalın) veya `lin` (bir uçtan diğerine incelen) profil kullanılır. |
| Kuş dili | Ok uçları gaga (`beak`), çizgi uçları tüy gibi sivrilir, saplar kırlangıç kuyruğu (`fork`) ile biter, geri/ileri gibi hareketler kanat kavisleriyle anlatılır. |
| Cam dolgu | Kapalı şekillerin içi %14 opaklıkta doldurulur; dolgu çizginin dışına taşmaz. |
| Tek renk | İkonlar beyaz çizilir; renk ve durum (normal / hover / aktif) kodda ImGui tint ile verilir. |

Üretim hattı:

```text
lib-assets/icons/sirca_icons.py       temel motifler + ilk 68 ikon
lib-assets/icons/sirca_icons_ext.py   pencere, genel arayüz, araç, ayar, katman, motor ikonları
        │  python lib-assets/icons/build_icons.py
        ├──► lib-assets/icons/svg/<ad>.svg
        ├──► lib-assets/icons/sirca_icons_atlas.png     (16×13 hücre, 80 px hücre, 64 px ikon)
        └──► kivilcim-ui/include/AssetsManager/IconAtlasLayout.h
```

- Çalışma zamanında SVG okunmaz. `IconManager` atlası
  `TextureUtility::loadMipmappedTextureFromFile()` ile tek bir mipmap'li
  texture olarak yükler; butonlar UV ile çizilir (`ToolboxUI::iconButton`).
- Atlas piksellerinin RGB değeri beyazdır, şekil yalnızca alpha kanalındadır;
  bu sayede küçültmede koyu hale oluşmaz.
- Yeni ikon eklemek için: `sirca_icons_ext.py` içindeki `EXT` sözlüğüne çizimi
  ekle (enum adı dosya adından üretilir: `window_close` → `Window_Close`) →
  `Icon` enum'una aynı adı ekle → `build_icons.py`'yi çalıştır. Script aynı ad
  iki kez kullanılırsa durur.
  `IconAtlasLayout.h` elle düzenlenmez.

---

## 9. Benchmark ve testler

Performans ölçümleri `kivilcim-test` modülündeki `kivilcim-benchmark`
hedefiyle yapılır; ana uygulama (`CudaVisionEngine`) her zaman arayüzü
başlatır. Ölçüm komutları ve sonuçlar [PERFORMANCE.md](mdSource/PERFORMANCE.md)
içindedir.

```powershell
cmake --build cmake-build-release --target kivilcim-benchmark
.\cmake-build-release\kivilcim-test\kivilcim-benchmark.exe --mode profiling --csv sonuc.csv
```

Yeni bir ölçüm veya test `kivilcim-test/src/<Alan>/` altında ayrı bir dosya ve
gerekirse ayrı bir hedef olarak eklenir; `main.cpp` benchmark için
değiştirilmez.

---

## 10. Bilinen sapmalar

Aşağıdakiler mevcut kodda bu yönergeyle çelişen noktalardır. Yeni kod bunları
örnek almaz; düzeltmeleri ayrı ve bilinçli refactor adımları olarak yapılır.

- `EngineFactory`, `OperationWrapper`, IO ve UI sınıflarının çoğu namespace
  dışındadır; `CudaBuffer` ise `Kivilcim::Core::Cuda`, `KvlcmSerializer`
  `Kivilcim`, `ToolRegistry` `UIRegistry` namespace'indedir.
- Bazı dosyalar `../../` ile başka modülün başlığını include eder
  (ör. `SceneBuilder.h`, `EngineFactory.cuh`, `ObjLoader.h`).
- `kivilcim-graphics/include/SceneBuilder.h`, UI katmanındaki
  `Persistence/KvlcmSerializer.h` başlığını include eder (yukarı yönlü bağımlılık).
- `NvDecoder` üyeleri `m_` öneki, `CudaBuffer` üyeleri `_` soneki kullanır.
- `Icon` enum değerleri `Pascal_Snake` biçimindedir (`Turn_Left`). Enum içinde
  tutarlılık için yeni değerler de bu biçimde eklenir.
- `GlfwWindowTarget` / `GlfwInteropTarget` IO içindedir; işlevleri itibarıyla
  ileride Graphics veya ayrı bir Platform alanına taşınmaları planlanır.
- `Wrapper/OW__Convolution.cu` dosya adında çift alt çizgi vardır.
- `Kdata::MaskData::d_maskData` adı cihaz işaretçisi gibi görünse de
  `KvlcmSerializer` onu CPU'da `new[]` ile doldurur ve kimse silmez. Katman
  maskeleri bağlanırken sahiplik `CudaBuffer` (veya `h_` + `std::vector`) ile
  netleştirilmelidir.
- `Kdata::CanvasTool` içindeki `SHAPE_CIRCLE`, `SHAPE_LINE`, `SHAPE_SQUARE`,
  `VECTOR_PATH`, `ERASER`, `TEXT_SIZE`, `TEXT_COLOR` değerleri eski orta
  panelden kalmadır ve artık kullanılmaz; şekil türü `shapeCtx`, silgi
  `CanvasTool::ERASE`, metin ayarları `textCtx` üzerinden tutulur.

---

## 11. Katkı ve asistan çalışma kuralları

1. Değişiklikten önce ilgili modülün kodu ve bu belge okunur.
2. Yeni sınıf, fonksiyon veya klasör bu belgedeki isim ve dizin kurallarına
   göre adlandırılır. Kural yoksa komşu dosyaların düzeni izlenir; o da net
   değilse proje sahibine sorulur.
3. Bağımlılık yönü (bölüm 3) ve kaynak sahipliği (bölüm 4) bozulmaz.
4. İstenen iş dışında kalan dosyalarda "temizlik" değişikliği yapılmaz;
   bilinen sapmalar (bölüm 10) ayrı görev olarak ele alınır.
5. Mimariyi değiştiren her karar bu belgeye işlenir.
