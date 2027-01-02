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
| 2½ | `kivilcim-lighting` | Eklenti: Sanal ışıklandırma — derinlikten normal, dağınık + parlama, derinlikten düşen gölgeler (`Klight`). UI içermez. |
| 2 | `kivilcim-graphics` | Sahne, ray tracer/renderer, shader, parçacık sistemi, CUDA–OpenGL texture köprüsü. |
| 2½ | `kivilcim-nodegraph` | Düğüm grafiği (`Knode`): shader düğümlerini bağlayarak materyal üretir; grafik CUDA'ya çevrilip çalışırken NVRTC ile derlenir. Bağlamlar: önizleme, görsel katmanı, 3D yüzey. UI içermez. |
| 2½ | `kivilcim-inference` | Yapay zekâ modellerini yerelde çalıştırır (`Kinfer`): ONNX Runtime + DirectML, model indirme ve denetimi, konu maskesi, kenar inceltme, derinlik. Modeller iş sırasında yüklenir, sonra bırakılır. UI ve CUDA içermez. |
| 2 | `kivilcim-script` | Kıvılcım betik dili (`Kscript`): sözcük ayırıcı, ayrıştırıcı, denetleyici, öneri, yorumlayıcı. Saf C++; görüntü işlemleri soyut `ImageBackend` üzerinden. |
| 2½ | `kivilcim-headless` | Başsız motor (`Kheadless`): betikleri arayüzsüz çalıştırır; CUDA arka ucu (`EngineFactory`) + `KivilcimHeadless` komut satırı. |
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
│   │   ├── Cuda/               # CudaBuffer.cuh, GpuMemory.h (VRAM / ek bellek yöneticisi), CudaError.h, HardwareDetector.h, HardwareInfoData.h
│   │   └── SceneDescription.h  # IO ve Graphics arasında ortak sahne planı
│   └── src/Cuda/
│
├── kivilcim-utility/           # Kutil: ROI, seçim maskesi, tuval dönüşümü, metin rasterleştirme
│   ├── include/Roi/            # RoiRect.h, RoiPolygon.h, LiveWire.h (manyetik kement yol bulucu)
│   ├── include/Mask/           # SelectionShape.h (normalize şekil + işlem), SelectionMask.h (GPU maske)
│   ├── include/Transform/      # CanvasTransform.h (ekran ↔ görüntü ↔ normalize ↔ kaynak), LayerTransform.h (katman dönüşümü,
│   │                           # bükme ağı, zincir), LayerResampler.h (GPU yeniden örnekleme),
│   │                           # LayerDetail.h (büyütülen metin / şekil için ortak yeniden çizim oranı)
│   ├── include/Paint/          # BrushStroke.h (GPU fırça / silgi vuruşu)
│   ├── include/Text/           # TextStyle.h, FontCatalog.h, TextRasterizer.h (CPU metin, stb_truetype), TextDetail.h (büyütülen metin)
│   ├── include/Shape/          # ShapeStyle.h (tür, stil, noktalar), ShapeRasterizer.h (CPU şekil çizimi, isabet, büyütülen şekil)
│   └── src/Roi/, src/Mask/ (SelectionMask.cu, MaskMath.cuh), src/Transform/ (LayerResampler.cu, TransformMath.cuh), src/Paint/ (BrushStroke.cu, PaintMath.cuh),
│       src/Text/ (FontCatalog.cpp, TextRasterizer.cpp, imstb_truetype.h: modülün kendi kopyası)
│
├── kivilcim-script/            # Kscript: Betik dili (GPU'suz)
│   ├── include/Script/         # ScriptTypes.h (türler), ScriptValues.h (metin / ışık / maske / fiziksel), CommandRegistry.h, Lexer.h, Ast.h,
│   │                           # Parser.h, Analyzer.h, Completion.h, Interpreter.h (ImageBackend)
│   └── src/Script/
│
├── kivilcim-headless/          # Kheadless: Başsız motor
│   ├── include/Headless/       # CudaImageBackend.h (EngineFactory), MaskRaster.h (betik maskesi), ScriptRunner.h
│   └── src/Headless/, src/main.cpp (KivilcimHeadless)
│
├── kivilcim-nodegraph/         # Knode: Düğüm grafiği / materyal (eklenti)
│   ├── include/Graph/          # NodeTypes.h (port türleri, bağlam), NodeGraph.h (düğüm, bağlantı, tür / döngü denetimi)
│   ├── include/Catalog/        # NodeCatalog.h (Türkçe karaktersiz kimlikler, iki dilli adlar, CUDA şablonları)
│   ├── include/Codegen/        # MaterialCodegen.h (grafik → CUDA; parametre tamponu, prob)
│   ├── include/Io/             # MaterialFile.h (.kvlcm-materyal)
│   ├── include/Runtime/        # NvrtcCompiler.h, MaterialProgram.h (sürücü API), MaterialCompiler.h (arka plan + önbellek)
│   ├── kernels/                # KnodeLibrary.cuh (kn_ düğüm fonksiyonları), KnodeKernels.cuh (bağlam çekirdekleri)
│   ├── cmake/EmbedSources.cmake  # kernels/ → programa gömülü bayt dizileri
│   └── src/ (aynı alt yapı)
│
├── kivilcim-lighting/          # Klight: Sanal ışıklandırma (eklenti)
│   ├── include/Lighting/       # LightTypes.h (ışık ve katman ayarları), LightingRenderer.h (GPU)
│   └── src/Lighting/           # LightingRenderer.cu, LightingMath.cuh (host+device, CPU'da test edilir)
│
├── kivilcim-depth/             # Kdepth: Fiziksel Katman motoru (eklenti)
│   ├── include/Depth/          # DepthMap, DepthEstimator, HeuristicDepthEstimator, ContourExtractor,
│   │                           # ContourTopology, DepthSynthesizer, DepthLayerDocument, DepthShapes, DepthPalette,
│   │                           # DepthPaint (fırça: sonuç = (1 − ağırlık) · hat/alan derinliği + kayma; 64×64 karolarla saklanır)
│   └── src/Depth/
│
├── kivilcim-io/
│   ├── include/
│   │   ├── IDataSource.h, IRenderTarget.h          # Soyut kaynak/hedef arayüzleri
│   │   ├── StbImageSource.h, StbImageTarget.h
│   │   ├── GlfwWindowTarget.h, GlfwInteropTarget.h # Pencere / PBO adaptörleri
│   │   ├── NetworkStream.h
│   │   ├── Export/             # ImageExporter.h (Kio: PNG/JPEG/WebP/TIFF/BMP/TGA/PDF/PPTX/ODP yazıcıları)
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
│   │   │   w_RightPanel.h, w_BackgroundPanel.h,
│   │   │   w_NotchPanel.h                   # Başlangıç ekranı panelleri ve çentik (w_ = window)
│   │   ├── Workspace.h, WorkspaceTopPanel.h, CanvasPanel.h   # Düzenleme (çalışma alanı) modu
│   │   ├── PreferencesPanel.h
│   │   ├── Layers/             # Quick*Toolbox.h, WorkspaceToolboxes.h, ToolboxIconButton.h, FontPreviews.h (font listesi önizlemesi)
│   │   ├── Tools/              # DepthLayerEditor.h (Fiziksel Katman), LightingEditor.h, NodeGraphEditor.h (Materyal grafiği);
│   │   │                       # tuval araçları: CanvasKeys (Delete / Esc), SelectionTool, CropTool,
│   │   │                       # TextTool, TextCursor (imleç / seçim, çizimsiz), MagneticLassoTool, TransformTool (tutamaklar), TransformEdit (ortak düzenleme işlemleri),
│   │   │                       # ShapeTool (şekil çizme ve düzenleme)
│   │   ├── Data/               # Kdata: *Data.h durum yapıları, ToolRegistry.h
│   │   ├── Persistence/        # KvlcmSerializer.h, AppPaths.h, ThumbnailCache.h, LibraryLoader.h (arka planda kütüphane), ProjectStore.h (çalışma alanı kaydı),
│   │   │                       # RecoveryStore.h (otomatik kaydın kurtarma kopyaları)
│   │   ├── Processing/         # AdjustmentPipeline.h (proxy, ayar zinciri, katman birleştirme), DetailPreview.h (yakınlaşınca keskin görünüm), LayerStack.h, WorkspaceHistory.h, LayerMemory.h (katman ve geçmişi RAM'e indirme),
│   │   │                       # SelectionPipeline.h (seçim maskesi + tuval kaplaması), LayerAdjustments.h,
│   │   │                       # TransformPipeline.h (içerik kutusu, piksellere işleme),
│   │   │                       # PaintPipeline.h (fırça / silgi), TextPipeline.h (metin katmanı; çizici Kutil'de),
│   │   │                       # ClipboardPipeline.h (kopyala / kes / yapıştır / taşı), MagneticLassoPipeline.h,
│   │   │                       # ShapePipeline.h (şekil katmanı; çizici Kutil'de), ColorPicker.h (tuvalden renk alma)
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
| `kivilcim-lighting` | STATIC | `kivilcim-core`, `CUDA::cudart` |
| `kivilcim-io` | STATIC | `kivilcim-core`, `glfw`, `OpenGL::GL`, `CUDA::cuda_driver`, `nvcuvid`, FFmpeg |
| `kivilcim-graphics` | STATIC | `kivilcim-vision`, `kivilcim-io`, `OpenGL::GL`, `glfw` |
| `kivilcim-nodegraph` | STATIC | `kivilcim-core`, `CUDA::cudart` (public); `CUDA::cuda_driver`, `CUDA::nvrtc` (private) |
| `kivilcim-script` | STATIC | — (saf C++) |
| `kivilcim-inference` | STATIC | `kivilcim-core`, `kivilcim-plugin` (public); `dxgi` (private); `onnxruntime.dll` çalışırken yüklenir |
| `kivilcim-assistant` | STATIC | `kivilcim-core`, `kivilcim-plugin`, `kivilcim-render` |
| `kivilcim-headless` | STATIC | `kivilcim-script`, `kivilcim-core`, `kivilcim-utility`, `kivilcim-vision`, `kivilcim-depth`, `kivilcim-lighting`, `kivilcim-io`, `CUDA::cudart` |
| `KivilcimHeadless` | EXE (`kivilcim-headless/`) | `kivilcim-headless` (Windows: `shell32`) |
| `CudaVisionEngine` | EXE (`kivilcim-ui/`) | core, utility, depth, lighting, nodegraph, io, script, headless, graphics, vision, `glfw`, `OpenGL::GL` + ImGui kaynakları (ImGuiColorTextEdit, imgui-node-editor dahil) |
| `kivilcim-benchmark` | EXE (`kivilcim-test/`) | `kivilcim-vision`, `kivilcim-io`, `CUDA::cudart` |

```text
kivilcim-core
├── kivilcim-utility
├── kivilcim-vision    (ROI gerektiğinde → utility)
├── kivilcim-io
├── kivilcim-graphics  (→ vision, io)
├── kivilcim-depth     (→ utility, vision)
├── kivilcim-lighting  (→ core; derinliği UI'dan alır)
└── kivilcim-nodegraph (→ core; NVRTC)

kivilcim-script   (bağımsız, saf C++)
kivilcim-headless → script + core + utility + vision + depth + lighting + io

kivilcim-ui   → core + utility + depth + lighting + nodegraph + vision + io + graphics + script + headless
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

### Ek bellek (VRAM dolunca RAM)

- `CudaBuffer` ve `KernelProgram` tamponları `Kcore::GpuMemory` üzerinden ayrılır. VRAM'de yer (kullanıcı sınırı ve boş
  bellek, 384 MB pay) yoksa önce `makeRoom` tampon indirir, yetmezse tampon sabitlenmiş RAM'den (`cudaHostAlloc`) ayrılır.
  Çekirdekler aynı `d_` pointer'ı kullanır; sonuç aynıdır, işlem yavaşlar.
- Boş yer ayırmadan **önce** sorulur: sürücü VRAM'i sessizce aşırı ayırabildiği için `cudaMalloc` hatası beklenemez.
- Yer bittiğinde 64 MB'a kadar olan çalışma tamponları sınırı en çok 256 MB aşarak VRAM'de kalır (yinelemeli çekirdekler
  RAM'den çok yavaş).
- `Kui::LayerMemory::update` her karede en çok bir tampon taşır, yalnızca yer azalınca. Sıra: yalnız geçmişte duran
  (en uzak adım önce) → gizli katman → görünen ama etkin olmayan katman. Yer açılınca geri döner. Fiziksel katman
  (derinlik belgesi) taşınmaz. Referansı bilinmeyen tampona dokunulmaz.
- `CudaBuffer::moveTo` pointer'ı değiştirir: ham `d_` pointer'ı kareler arasında saklama, her kullanımda sahibinden al.
- Taşıyıcı (`setReclaimer`) yalnızca ana iş parçacığında çalışır. Dokular (`cudaMallocArray`) ve küçük tablolar sayılmaz.
- Sınama: `KIVILCIM_VRAM_SINIRI_MB=1` ortam değişkeniyle bütün hat RAM'den çalışır.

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

- Proje kartında tıklama alanları çakışmaz: hover'da eylem şeridi görünürken
  kartın görünmez butonu yalnızca şeridin üstünü kaplar, şerit yalnızca
  butonlarındır. Hover animasyonludur (`tileHover`): gölge, alt gradyan, vurgu
  kenarı ve yuvarlak şerit butonları birlikte belirir.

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
- **Klavye ve sağ tık:** ok tuşları kart seçer; `Enter` seçileni açar, `F2`
  yeniden adlandırır, `Delete` çöp kutusuna taşır. Sağ tık (ya da menü tuşu)
  aynı işlemleri kart menüsünde gösterir.
- **Sürükle-bırak** pencerenin her yerinde kabul edilir; yalnızca açık bir soru
  ya da ayar penceresi varken yok sayılır (GLFW drop callback'i `MainUI` içinde toplanır).
- **Kütüphane arka planda yüklenir:** `LibraryLoader` küçük resimleri ve sayfa
  özetlerini kendi iş parçacığında okur; GPU dokusu ana iş parçacığında, karede
  en çok birkaç kart için oluşturulur. Yalnızca görünen kart satırları çizilir.
  stb'nin dikey çevirme ayarı bu yüzden iş parçacığına özeldir
  (`stbi_set_flip_vertically_on_load_thread`).
- Kenarlıksız pencere kenarından boyutlandırılır (`WindowResizer`).
- Paneller pencere boyutuna göre yerleşir; sabit genişlik yalnızca sağ panelde
  (`RightPanel::getPanelWidth()`) tanımlıdır, sol panel kalan alanı kullanır.

### Pencere akışı: başlangıç ekranı, çalışma alanı, çentik

- Başlangıç ekranı uygulamanın ana GLFW penceresidir; çalışma alanı ImGui'nin
  açtığı ikinci bir işletim sistemi penceresidir (`NoAutoMerge`). Ana pencere
  gizli oluşturulur, birincil ekranın çalışma alanına ortalanıp gösterilir
  (`GlfwInteropTarget::centerOnPrimaryMonitor`).
- Proje kartlarında hover `IsWindowHovered(AllowWhenBlockedByActiveItem)` ile
  ölçülür: düz `IsWindowHovered` fareye basılıyken false döndüğü için kart
  sönüyor, şerit butonları tıklama bırakılmadan kayboluyordu.
- Proje açılınca ana pencere gizlenir (`MainUI::hideStartScreen`) ve yerine
  `NotchPanel` (`w_NotchPanel`) gelir: çalışma alanının bulunduğu ekranın üst
  ortasına yapışık, alt köşeleri yuvarlak, her zaman üstte, görev çubuğunda
  görünmeyen ince bir pencere. Logo, açık proje adı ve "Ana ekrana dön" butonu
  taşır; üzerine gelinince aşağı genişleyip son projeleri listeler. Windows'ta
  pencere şekli `SetWindowRgn` ile kırpılır.
- Başlangıç ekranı gizliyken paneller ve arka plan sahnesi (kıvılcımlar) çizilmez.
- "Ana ekrana dön" başlangıç ekranını geri açar, çalışma alanı açık kalır; odak
  çalışma alanına geçince ekran yeniden çentiğe küçülür. Başka proje seçilirse
  açık olanın değişiklikleri önce kaydedilir.
- Çalışma alanı kapatılınca başlangıç ekranı geri açılır.
- Başlangıç ekranının ✕ butonu ve Alt+F4 pencereyi doğrudan kapatmaz
  (`TopPanel` yalnızca `closeRequested` bildirir, kapatma geri çağrısı
  `glfwSetWindowShouldClose`'u geri alır). Çalışma alanı açıksa onay sorulur:
  "Kaydet ve kapat" çalışma alanını kaydedip uygulamayı kapatır.
- Tercihler penceresi açıldığı yüzeyin (`hostViewportId`) ortasına yerleşir.
  Başlangıç ekranında onun içinde açılır; çalışma alanından açılınca kendi
  işletim sistemi penceresini alır (`NoAutoMerge`) ve öne getirilir. Başka bir
  pencerenin görünümüne `SetNextWindowViewport` ile kilitlenen pencere ImGui
  tarafından ikinci karede odaksız ayrı bir pencereye taşınır ve arkada kalır.
- Geçişler animasyonludur (`MainUI::updateStartScreenTransition`): başlangıç
  penceresi solarak çentiğin yerine küçülür (`NotchPanel::restingRect`),
  çentik pencere yaklaşınca belirir; dönüşte çentik geri çekilir, pencere
  oradan büyüyerek açılır. Büyütülmüş pencere animasyon için normal boyuta
  alınır, dönüşte yeniden büyütülür. Animasyon sırasında başlangıç ekranı
  girdi almaz; pencere çok daraldığında yalnızca arka plan sahnesi çizilir.
- Çalışma alanı penceresi görünmez açılıp belirir (`Platform_ShowWindow`
  sarmalanır, ilk gösterimde opaklık 0), kapanırken solar; asıl kapanış
  solma bitince yapılır.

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
  | `SHAPES` | `QuickShapeToolbox` (Şekil Bar) | Şekil türü, kontur / dolgu, kalınlık, köşe yarıçapı, yumuşak eğri, renk (`shapeCtx`) |
  | `TEXT` | `QuickTextToolbox` (Metin Bar) | Boyut, renk, hizalama, kalın / italik (`textCtx`) |

  `MOVE` ve araç seçilmemiş durumda yalnızca Baz Bar görünür. Yeni bir araç
  bar isterse yeni `Quick<Ad>Toolbox` eklenir ve `QuickContextToolbox` içindeki
  `switch` ile `hasBar()` güncellenir.
- **Sol Araç Paneli** (`QuickLeftToolbox`) ana araçları listeler; alt seçimler
  (silgi, şekil türü) bağlam barında yapılır ve sol panelde ana araç seçili
  görünür (`QuickLeftToolbox::isToolActive`).
- **Sağ Araç Paneli** (`QuickRightToolbox`) ayar araçlarını listeler. Bir ayara
  basmak onu seçili katmana alt öğe olarak ekler (aynı türden varsa onu seçer);
  kaydırıcıları `QuickInspectorToolbox` içinde açılır. Fiziksel veya kilitli
  katmanda ayar butonları pasiftir.
- **Üst bar menüleri** barın altından `MENU_POPUP_GAP` kadar boşlukla açılır,
  bar gradyanını kesmez; yuvarlatılmış köşe, ince kenar ve vurgu renkli hover
  `pushMenuStyle()` / `popMenuStyle()` ile verilir. Yeni menü bu ikilinin
  arasına yazılır.
- Ölçüler `ToolboxUI` (`Layers/ToolboxIconButton.h`) içindedir:
  `PANEL_MARGIN`, `iconSide()`, `buttonSide()`, `barHeight()`. Tuvalin kenar
  boşlukları `WorkspaceToolboxes` tarafından bu değerlerden hesaplanır;
  paneller sabit piksel konumu yazmaz.
- Araç kutuları stillerini `ToolboxUI::pushFloatingPanelStyle()` (yüzen barlar)
  ve `pushDockedPanelStyle()` (özellikler, katmanlar) ile alır; ikon butonları
  `ToolboxUI::toolButton()` ile çizilir.

### Tema ve tipografi

Ortak kontroller `Kui::SircaWidgets`'tadır; panellerde düz ImGui kaydırıcısı /
onay kutusu yerine bunlar kullanılır: `slider` / `sliderInt` / `percentSlider` /
`propertySlider` (ince ray + vurgu dolgusu + tutamak, sabit genişlikte değer
kutusu; rayda çift tık varsayılan, kutuda sürükleme ince ayar, çift tık klavye
girişi; aralık sıfırı içeriyorsa dolgu sıfırdan), `verticalSlider` (ölçekli
dikey) ve `toggle` (kayan anahtar). Renkler `GetColorU32` ile alınır; devre dışı
blokta soluklaşır.

Renk, font ve stil ölçüleri `Kui::SircaTheme` içinde toplanır. Paneller sabit
renk (`IM_COL32(...)`, `ImVec4(...)`) yazmaz; `SircaTheme::palette()` alanlarını
kullanır. İçerik renkleri (şeffaflık deseni, kullanıcının seçtiği renk) istisnadır.

| Rol | Font | Boyut | Kullanım |
| --- | --- | ---: | --- |
| `FontRole::BODY` | Inter 18pt Regular | 15 px | Gövde metni, giriş alanları |
| `FontRole::MEDIUM` | Inter 18pt Medium | 15 px | Değerler, buton ve kart başlıkları |
| `FontRole::TITLE` | Inter 18pt SemiBold | 21 px | Panel ve bölüm başlıkları |
| `FontRole::SMALL` | Inter 18pt Regular | 13 px | İkincil etiketler, meta bilgisi |

- Ölçüler mantıksal birimdir. `UiScale` bunları ekran ölçeği × "Arayüz boyutu"
  tercihiyle (sıkı 0.75, orta 0.88, büyük 1.0; en az 0.8) gerçek piksele çevirir.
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
- Ayarlar katmana aittir: `Kdata::Layer::adjustments` (`LayerAdjustment`: id,
  tür, `AdjustmentContext`, görünürlük). Katmanlar panelinde katmanın altında
  girintili alt öğe olarak, uygulama sırasıyla listelenir. Seçim
  `LayerData::activeAdjustmentId` ile tutulur; işlemler
  `Kui::LayerAdjustments` (`Processing/LayerAdjustments.h`) üzerinden yapılır.
- Fiziksel (DEPTH) katmana ayar eklenmez; kilitli katmana da eklenmez.
- Arka planın ayarları değişmeyen proxy'den, piksel katmanının ayarları kendi
  RGBA içeriğinden (RGB'ye çevir → zincir → alfa korunarak geri yaz) çalışır.
  Her katmanın sonucu, ayar imzası ve içerik revizyonuyla önbelleklenir;
  değişmeyen katman yeniden işlenmez. Sonuç `CudaDynamicTexture::updateFromDeviceData`
  ile doğrudan GL dokusuna yazılır (CPU kopyası yok).
- Her alt öğe kendi türünün adımlarını uygular: pozlama/gama, sıcaklık/ton,
  parlaklık/kontrast, gölge/ışık (RGB); ton açısı/doygunluk/açıklık (HSV);
  bulanıklık/netlik (RGB). Etkisiz değerdeki adımlar atlanır.
- Işık ayarları (parlaklık, kontrast, gölge/ışık, gama) `*Rgb` sürümleriyle
  yapılır. HSV sürümleri yalnızca V'yi değiştirdiği için siyaha yakın
  piksellerde kararsız S/H değerlerini renkli gürültüye çevirir; HSV yalnızca
  ton ve doygunluk gibi renk işlemleri için kullanılır.
  Doygunluk azaltılırken Rec.709 parlaklığı korunur (0: doğru tonlu siyah beyaz); yalnızca S
  küçültülseydi gri en parlak kanala eşitlenir, kırmızı beyaza dönerdi. Artırma yalnızca S'yi değiştirir.
- Tuval `ProjectData::proxyID` dokusunu, yoksa kütüphane dokusunu gösterir.
  Dışa aktarma aynı zinciri tam çözünürlükte çalıştırır.
- **Yakınlaşınca keskin görünüm** (`Kui::DetailPreview`): proxy ekranda 1,2 kattan çok
  büyütülüyorsa ve 0,35 sn bir şey değişmediyse belge ikinci bir `AdjustmentPipeline` ile
  uzun kenarı ≤ 4096 px üretilir (görsel arka planda okunur) ve tuvalde onun dokusu çizilir
  (`ViewportData::detailTexture`). Değişiklikte proxy geri gelir; uzaklaşınca 20 sn sonra
  boşaltılır; VRAM yetmezse proxy ile sürülür. Araçlar her zaman proxy'yi okur.
- Tuval ve sayfa geçişi dokuları (`CudaDynamicTexture`, `minified`) her güncellemede mipmap
  üretir: küçültülen görüntüde yazı ve ince çizgi kenarı kırılmaz.

### Renk araçları (seviyeler, eğriler, HSL, LUT)

- Ayarlar `resources/eklentiler/kivilcim.renk` paketindedir (seviyeler, egriler, ton_egrileri, hsl, lut) ve
  eklentilerle aynı yoldan geçer; hazır LUT'lar `kivilcim.lutlar`'dadır (`kaynak/lut_uret.py` üretir).
- Parametre türleri (`Krender::ParameterType`): NUMBER, CURVE, COLOR, LUT. Sayı dışındakiler metin olarak tutulur
  (`AdjustmentValues::texts`, `LayerAdjustment::text`); .kvlcm'de `anahtar=~<yüzde kodlu metin>` yazılır.
  Eğri metni `x,y;x,y`, renk `#rrggbb`, LUT bir başvurudur (`paket/kimlik`, `kullanici/ad.cube`).
- `KernelProgram` eğrileri tabloya çevirip çekirdeğe `KvParams.tables` / `offsets` ile verir (tablo önbellekli).
- `Krender::ToneCurve`, `ColorRanges` ve `CubeLut` CPU karşılıklarıdır; `ColorRanges::weights` ile `hsl.cu`
  aynı kalmalıdır.
- `ImageAnalysis` görüntüyü 16 × 16 karolarla GPU'da ölçer: parlaklık yüzdelikleri, doygunluk, griye yakın piksellerde
  renk kayması, düz bölgelerde gürültü, kenar keskinliği, sis, çizgilerin ortak eğimi. `AdjustmentAdvisor` istenen
  değişikliğin (aydınlat, ısıt, gürültüyü azalt ...) miktarını bu ölçümlerden çıkarır; ölçüm güvenilmezse öneri vermez.
  Deneme: `KivilcimHeadless --olc <görsel> [istek] [yön] [güç]`.
- `ImageHistogram` GPU'da hesaplanır. `AdjustmentPipeline::watchAdjustment` ile izlenen ayarın girişi
  (`Kdata::AdjustmentInput`: histogram + ≤ 512 px kopya) yakalanır; eğri ve seviye arka planı, görüntüden sürükleme
  ve LUT galerisi bunu kullanır. Panel kapalıyken hesaplanmaz.
- Arayüz: `Layers/AdjustmentEditors` düzenleyiciyi ayarın tanımından seçer (tür, grup, GORUNUM);
  `Tools/ColorRangeTool` görüntüden sürükleme, `Tools/LutGallery` galeri ve .cube kaydetme. Geçici durum
  `Kdata::ColorToolData`'dadır, projeye yazılmaz.
- `bakeLut` yalnızca `NOKTASAL` ve maskesiz ayarları yazar; ötekiler kullanıcıya bildirilir.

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
  görünür piksel katmanlarını (kendi ayarları uygulanmış halleriyle) alttan üste
  opaklık ve karışım moduyla (`Kernels/LayerComposite.cu`) bindirir ve dokuya
  yazar. Yalnızca ayarı ya da içeriği değişen katman yeniden işlenir.
- Arka plan çoğaltılırsa kopya ayarlanmış görüntüyü taşır, ayarları kopyalanmaz;
  piksel katmanı çoğaltılırsa ayarları yeni kimliklerle kopyalanır.
- Fiziksel (DEPTH) katmanlar birleştirmeye girmez ve tuvalde görünmez.
- İçerikler `shared_ptr` ile tutulur; silinen katmanın içeriği geçmiş adımı onu
  tuttuğu sürece bellekte kalır; piksel ve maske tamponları yazmadan önce kopyalanır.

### Gruplar, kırpma, piksel maskesi, karışım modları

- Karışım formülleri tek yerdedir: `Kernels/BlendModes.cuh` (27 mod + yalnızca gruplarda `PASS_THROUGH`).
  Numaralar proje dosyasına yazılır; değiştirilmez, yenisi sona eklenir. Betik adları da bu listededir.
- Grup düz listede bir katmandır (`LayerType::GROUP`), üyeleri hemen altında bitişik durur ve
  `Layer::parentId` ile bağlanır. Sıra ve ebeveyn yalnızca `Kdata::LayerTree` ile değiştirilir
  (`moveTo`, `step`, `normalize`); listeye elle ekleme / taşıma yapılmaz.
- Yeni grup geçirgendir: üyeler doğrudan alttaki görüntüye bindirilir; opaklık ve maske, sonucu
  grup öncesi görüntüyle karıştırır. Başka mod, görünür grup ayarı ya da kırpma tabanı olmak grubu
  ayrı tampona alır (`AdjustmentPipeline::drawGroup`). Ayrı tampondaki ışık ve materyal yalnızca grubu görür.
- Kırpma (`isClipped`): taban, aynı düzeyde alttaki ilk kırpılmamış katmandır (`LayerTree::clipBase`);
  gizli taban kırpılanları da gizler. Fiziksel ve ışık katmanı taban olamaz.
- Piksel maskesi (`Kdata::PixelMask`): belge boyutunda 8 bit, katmanda, grupta ve ayarda.
  255 gösterir, 0 gizler. Tamponlar `LayerStack`'te kimlikle tutulur, `maskRevision` önbelleği düşürür;
  önizleme ölçeğine `pixelMask()` indirir. Kayıtta `maske_<id>.png`.
- Maske işlemleri `LayerData::maskRequest` ile istenir, `Kui::MaskOperations::update` uygular.
  `maskEditing` açıkken fırça ve silgi maskeye boyar. Kırmızı örtü yalnızca ekran kopyasındadır, dışa aktarılmaz.
- Şekil maskeli ayar boyanmaya başlanınca şekil piksele çevrilir; şekil maskeleri kaldırılmadı.
- Kısayollar: Ctrl+G grupla, Ctrl+Shift+G çöz, Ctrl+Alt+G kırp, rozete Shift+tık maskeyi kapat / aç.

### Dönüştürme (ölçek, döndürme, bükme)

- Dönüşüm katmanda değer olarak durur (`Layer::transform` = `Kutil::LayerTransform`); pikseller değişmez.
  Uygulama sırası sabittir: bükme → eksen çevresinde ölçek → döndürme → konum. Birimler normalizedir.
- Piksel, metin ve grup katmanları dönüştürülür (`LayerTree::canTransform`). Grubun dönüşümü üyelerine geçer;
  `LayerTree::transformChain` zinciri içten dışa kurar. Arka plan, ışık, materyal ve fiziksel katman dönüşmez.
- Zincir tek örneklemede uygulanır (`Kutil::LayerResampler`), kaynak her zaman belge çözünürlüğüdür: afin zincir
  tek matrisle, bükme üçgen ağıyla. Büyütmede Catmull-Rom, küçültmede n×n örnek. Yeni bir yol dönüşümü
  kendisi örneklemez, zinciri `LayerResampler`'a verir.
- Katmanın maskesi ve ayarlarının maskeleri katmanla birlikte taşınır; ayarlar dönüşümden sonra çalışır.
- Büyütülen metin `Kutil::TextDetail` ile yalnız kendi bölgesinde, yüksek çözünürlükte yeniden çizilir. Çalışma alanı
  ve başsız motor aynı sınıfı kullanır.
- Fırça ve silgi dönüştürülmüş katmana ters dönüşümle yazar; katmanın kendi alanının dışına boyanamaz.
- Bükme ağı 4×4 Bézier'dir (`WarpMesh`), içerik kutusuna oturur, kutunun dışında doğrusal sürer. Hazır biçimler `WarpPreset`.
- `TransformPipeline` içerik kutusunu ölçüp `state.transformEdit`'e yazar; araç, araç çubuğu ve Özellikler paneli
  yalnız `Kui::TransformEdit` işlemlerini çağırır. "Piksellere işle" dönüşümü kalıcı yapar (tuval dışı kaybolur).
- Kayıt: `L_TRANSFORM` (eksenle birlikte) ve bükme varsa `L_WARP`. Kısayol: Ctrl+T; Enter bitirir, Esc vazgeçer.

### Renkle seçim ve rötuş

- Sihirli değnek ve renk aralığı `Kutil::ColorSelection` ile Lab uzaklığından 8 bit maske üretir; maske seçime `PIXELS`
  türünde bir şekil olarak girer. `ColorSelectPipeline` isteği belge çözünürlüğünde işler.
- Klonlama, iyileştirme ve içeriğe duyarlı doldurma etkin rötuş katmanına yazar (`Layer::isRetouch`, kayıtta `L_RETOUCH`);
  yoksa `LayerStack::addRetouchLayer` "Rötuş" katmanını açar. Özgün katmanın pikselleri değişmez.
- `RetouchPipeline` vuruş başında örneklenecek görüntüyü bir kez alır (`AdjustmentPipeline::sampleAt`; kapsam
  `SampleScope`). Vuruş kendi yazdığını örneklemez.
- İyileştirme kaynağın dokusunu, çevrenin rengine `MembraneSolver` ile uydurur. Doldurma (`ContentFill`) kabadan inceye
  yama eşleştirmesidir; renge ek olarak doku eğimine bakar, en kaba düzey dıştan içe halka halka örülür.
- Kısayol: Shift+Delete seçimi doldurur (Shift+F5 sunumun).

### Lens düzeltmeleri

- Ayarlar `resources/eklentiler/kivilcim.lens` paketindedir: perspektif, bozulma, lens_profili, gurultu.
- `Krender::LensLibrary` `resources/lensfun/*.xml` dosyalarını ilk istekte okur, makine ve lensi eşleştirir, odak ve
  diyafram arasında ara değer bulup `lens_profili` parametrelerini üretir. Çekirdek veritabanını bilmez.
  Lensfun'ın kütüphanesi kullanılmaz; veritabanı CC BY-SA 3.0'dır (`KAYNAKLAR.md`).
- Çekim bilgisi `Kio::PhotoInfoReader`'dan gelir (EXIF; RAW'da LibRaw). Okuma sınır denetimlidir, bozuk EXIF boş sonuç verir.
- Düzenleyici (`AdjustmentView::LENS`) seçili lensi `mercek` metniyle saklar; bu bir parametre değildir. Katsayılar projeye
  yazıldığından eski proje, veritabanı değişse de aynı görünür.
- Bozulma, renk sapması ve kırpma tek örneklemede yapılır. Köşe kararması doğrusal ışıkta düzeltilir.
- Eklenti çekirdeklerinde satır 0 alt kenardır. Başsız motorun resimleri üst satır önce olduğundan
  `CudaImageBackend::runOnGpu` ayar komutlarında satırları çevirir.
- Lens ayarı katmanı kaydırır, üstündeki rötuş katmanını kaydırmaz: önce lens, sonra rötuş.

### Geri al / yinele

- `Kui::WorkspaceHistory` adımları otomatik kaydeder: her karenin sonunda
  durum (ayarlar, katman tanımları, içerik imzası) son adımdan farklıysa ve
  `ImGui::IsAnyItemActive()` false ise yeni adım eklenir. Kaydırıcı sürükleme,
  ad yazma gibi işlemler bırakılınca tek adım olur. Katman seçimi adım değildir.
- Adım içeriği kopyalamaz: piksel tamponları ve derinlik belgeleri paylaşımlıdır,
  derinlik belgesinin durumu `Kdepth::DepthDocumentState` olarak saklanır
  (hatlar, alanlar, ayarlar ve paylaşımlı, değişmez taban).
- Geçmişin VRAM payı sınırın %30'udur; fazlası ek belleğe iner. Adım ancak RAM da dolunca ya da ek bellek kapalıysa
  düşer (en eski önce, en az 3 adım kalır).
- En fazla 50 adım. Ctrl+Z / Ctrl+Y (Ctrl+Shift+Z), Baz Bar ve Düzen menüsü.
- Fiziksel Katman editörü açıkken kayıt askıdadır; editörün kendi geçmişi
  vardır, "Vazgeç" belgeyi açılıştaki haline döndürür, "Tamam" tüm oturumu tek
  adım yapar.
- Seçim (`SelectionData::shapes`), kırpma (`CropData`) ve ayar maskeleri de
  adım karşılaştırmasına girer; seçim değişiklikleri geri alınabilir.
- Yeni bir değişiklik türü eklenirken: veri `WorkspaceStateData` veya
  `LayerStack` içinde olmalı ve `WorkspaceHistory` karşılaştırmasına girmelidir.

### Çalışma alanı kaydı

- `Kui::ProjectStore`, `<proje klasörü>/kivilcim_<id>/` altına yazar:
  `proje.kvlcm` (KVLCM_V2: katman tanımları ve her katmanın `L_ADJUSTMENT:`
  satırları, maskeli ayarların `L_ADJUSTMENT_MASK:` satırı, `L_PARENT` / `L_EXPANDED` / `L_CLIPPED` /
  `L_MASK` / `L_ADJUST_PIXEL_MASK`, kırpma için `CROP:`;
  eski kayıtlardaki genel `ADJUSTMENTS` satırı açılışta arka planın alt
  öğelerine taşınır), `katman_<id>.png`
  (piksel katmanları, proxy boyutunda) ve `derinlik_<id>.kdepth`
  (`DepthLayerDocument::save`: hatlar, alanlar, 16 bit taban).
- Kayıt: Ctrl+S, Dosya › Kaydet, kaydedilmemiş değişiklik varken çalışma alanı
  kapanırken (uygulama kapanışı dahil) otomatik. Proje açılınca kayıt varsa
  geri yüklenir; görsel boyutu değiştiyse piksel katmanları ölçeklenir,
  fiziksel katman boyutu uymazsa yüklenmez.

### Farklı kaydet ve Dışa aktar

- `Kui::DialogFrame` Sırça stil imzasıdır ve tüm Sırça pencereleri onu kullanır
  (Welcome'ın sağ paneli ve açılır pencereleri, Ayarlar, Farklı kaydet, Dışa aktar;
  Sanal Işık ve Fiziksel Katman editörleri bölüm başlıklarını):
  - zemin `drawBackdrop`: likit shader + tema örtüsü + kenar; doku tüm
    pencerelerde ortaktır ve karede bir kez akar (`releaseBackdrop` kapanışta),
  - başlık: vurgu renkli ikon rozeti + başlık + açıklama (+ isteğe bağlı kapat),
  - `sectionHeader`: vurgu renkli bölüm başlığı + ince çizgi; `fieldLabel`: soluk
    küçük alan etiketi,
  - `segmented` hap seçici (Ayarlar'ın sekmeleri de budur), `preview`,
  - alt çubuk: bilgi metni + Vazgeç + vurgu (veya `destructive` ile tehlike)
    butonu; Enter onaylar, Esc vazgeçer.
  Modallar çalışma alanı penceresinin ortasında, arkayı karartarak açılır.
- Farklı kaydet (`SaveAsDialog`, `ExclusiveEditor::SAVE_AS_DIALOG`): ad, konum
  (`FileDialogs::pickFolder`), "kopyayla devam et". Kopya yeni kimlikle kaydedilip
  kütüphaneye eklenir.
- Dışa aktar (`ExportDialog`, `ExclusiveEditor::EXPORT_SETTINGS`): görsel (PNG,
  JPEG, WebP, TIFF, BMP, TGA) ve belge / sunum (PDF, PPTX, ODP) formatları, kalite,
  şeffaflık, ölçek (%25-%200) veya özel boyut. `Kio::ImageExporter`
  (kivilcim-io, `Export/`; arayüzden bağımsız, başsız motor da kullanır) birleşimi
  kırpar, sRGB yeniden örnekler, dosyayı yazar. PDF tek sayfa (JPEG gömülü);
  PPTX / ODP tek slaytlık sunum (slayt dpi'ye göre, 1-56 inç; şeffaflık varsa
  PNG, yoksa JPEG gömülü), paket sıkıştırmasız ZIP. ODP'de `styles.xml`
  `office:styles` içermezse Impress sayfa boyutunu yok sayar.
- WebP `Kio::WebpCodec`'tedir (libwebp, kök CMake'te sürümü ve SHA256'sı sabit, statik): 8 bit, kayıplı ya da kayıpsız,
  saydamlık ve ICC korunur. Bir kenarı en çok 16383 pikseldir, aşılırsa dışa aktarma hata verir. Hareketli dosyanın yalnızca
  ilk karesi okunur. Betikte biçim adları `webp` ve `webp-kayipsiz` (`webp-lossless`).

- İçe aktar (`ImportDialog`, `ExclusiveEditor::IMPORT_DIALOG`): önce dosya seçici, sonra "Katman /
  Yeni sayfa" sorusu. Katman kendi boyutunda ortalanır, sayfadan büyükse sığdırılır; adı dosyanınkidir.
  Yeni sayfa seçilirse belge sunuma çevrilir (`MainUI::importImages`).

### Otomatik kayıt, çökme kurtarma ve hata günlüğü

- Otomatik kayıt projenin kaydına dokunmaz. Ayarlardaki süre (1-60 dk) dolduysa, kaydedilmemiş değişiklik
  varsa ve kullanıcı son kopyadan beri bir şey yaptıysa `MainUI::writeRecoveryCopy` (`MainUIRecovery.cpp`)
  değişen sayfaları GPU'dan indirir; `Kui::RecoveryStore` arka planda `%APPDATA%/Sirca/kurtarma/<a|b>/kivilcim_<id>/`
  altına proje klasörüyle aynı düzende yazar. İki yuva sırayla kullanılır, `kurtarma.kvlcm` işareti en son
  yazılır: yazarken çökme önceki kopyayı bozmaz. Fare basılıyken ve gösterimde kopya alınmaz.
- Proje kaydedilince, farklı kaydedilince ve kapanınca kopya silinir. Kayıt başarısız olursa kapanışta kopya bırakılır.
- Açılışta kalan kopya, beklenmedik kapanış demektir: `RecoveryDialog` önizleme, kopyanın ve son kaydın zamanıyla
  sorar (aç / daha sonra / sil). Asıl proje kopyadan sonra kaydedilmişse kopya eskimiştir ve silinir; başka bir
  açık Sırça'nın kopyasına dokunulmaz (işaretteki süreç kimliği ve başlangıç zamanı).
- `Kcore::AppLog`: `std::cout` / `std::cerr` satırları zaman damgasıyla `%APPDATA%/Sirca/gunluk/sirca_*.log`
  dosyasına da yazılır (en yeni 10, dosya başına 8 MB). Yakalanmayan hatada hata türü, yeri, çağrı yığını günlüğe,
  küçük döküm (`.dmp`, en yeni 3) yanına yazılır ve ileti gösterilir. `printf` çıktısı günlüğe girmez.

### Tuval

- Tuval kenarsızdır ve çalışma alanının tamamını kaplar; zemin çalışma alanı
  penceresinin gradyanıdır. Görüntü araç kutularının bıraktığı serbest alana
  sığdırılır ve ortalanır (`CanvasPanel::render` içindeki insets). Izgara
  serbest alanda tam görünür, dışına doğru 96 px boyunca söner; araç
  kutularının altında ve pencere kenarlarında çizgi kalmaz.
- Proje adı, yakınlaştırma, görünen boyut ve araca göre ipucu alt ortadaki
  bilgi hapındadır (dar alanda ipucu, daha darda hap gizlenir).
- Üst bar koyudan (üst) sıcak tona (alt) geçer; alt kenarda çizgi yoktur, sıcak
  ton `WorkspaceTopPanel::drawBottomFade` ile tuvalin üstüne erir (araç
  kutuları bunun da üstündedir).

### Araç çubukları ve Özellikler paneli

- Görünüm › Araç Çubukları tüm çubukları listeler (`Kdata::ToolbarVisibility`):
  Baz Bar, bağlam barı, Sol / Sağ Araç Paneli, Özellikler, Katmanlar; "Tümünü
  göster". Gizlenen çubuğun yeri tuvalin serbest alanına katılır; Özellikler
  gizliyse Katmanlar sütunun tamamını kullanır. Görünürlük oturum boyunca tutulur.
- Özellikler paneli aktif aracın seçeneklerini büyük haliyle gösterir. Fırça,
  metin ve şekilde ortada büyük renk çarkı (`ColorPicker`, alfa çubuğu =
  opaklık), yanında ölçekli dikey kaydırıcılar (boyut, sertlik / opaklık /
  kalınlık, metinde harf aralığı), altında hazır renkler ve mod butonları.
  Ölçekli kaydırıcı özel çizilir (değer etiketi, ölçek çizgileri, ray + dolgu +
  tutamak); `StageColumns` onları çarkla aynı üst kenara ve yüksekliğe oturtup
  kalan genişliğe eşit dağıtır. Sürükle / tekerlek, çift tık varsayılan;
  boyutlarda logaritmik ölçek.
- Yatay barlarda öğeler arası `ImGui::SameLine` yerine `ToolboxUI::barNext()`
  kullanılır: ImGui farklı FramePadding'li öğeleri taban çizgisine göre
  hizalayıp sonrakileri aşağı kaydırır; barNext her öğeyi satırın üst kenarına koyar. Seçim ve kırpmada bar seçenekleri
  ve eylem butonları. Bar ile panel aynı `Kdata` bağlamını düzenler.

### Fırça ve silgi

- Tuval yalnızca vuruş noktalarını `Kdata::CanvasStroke`'a (normalize) yazar;
  `Kui::PaintPipeline` aynı karede tüketir. Hedef seçili piksel katmanıdır;
  arka plan / fiziksel / metin katmanı seçiliyse fırça üstüne yeni piksel
  katmanı açar, silgi yalnızca piksel katmanında çalışır, kilitli katmana
  boyanmaz. Seçim varsa boya yalnızca seçimin içine (yumuşatmasıyla) düşer.
- `Kutil::BrushStroke` vuruşu kapsüllerin (ardışık noktalar arası yuvarlak
  uçlu çizgi) en büyük kapsaması olarak biriktirir: izler üst üste binip
  koyulaşmaz, hızlı harekette boşluk kalmaz. Değişen bölge her noktada vuruş
  öncesi içerikten yeniden birleştirilir. Silgi alfayı azaltır.
- Vuruş başında katman içeriği kopyalanır (`LayerStack::beginPixelWrite`,
  copy-on-write); geçmiş adımları eski tamponu tutar. Piksel tamponlarının
  kimliği `contentSignature`'a girer, vuruş bitince tek geri alma adımı olur.
- Yarıçap proje pikseli cinsindendir (proxy'ye ölçeklenir); tuvalde fırça ucu
  çember olarak, yumuşak fırçada sertlik yarıçapı iç çember olarak görünür.

### Metin katmanı

- `LayerType::TEXT` katmanı düzenlenebilir içeriği `Kdata::TextContent`'te
  taşır: metin, normalize çapa ve `Kdata::TextStyle` (= `Kutil::TextStyle`; font ailesi, boyut, renk,
  hizalama, kalın / italik / altı / üstü çizili, harf ve satır aralığı, dış
  çizgi, gölge). Metin aracı bağlamı da aynı `TextStyle`'ı tutar; düzenlenen
  katmana bütün olarak kopyalanır. Piksel hali `Kui::TextPipeline` tarafından
  içerik değişince CPU'da rasterleştirilir (`Kutil::TextRasterizer`; utility'de
  olduğu için betik ve başsız motor da kullanır; stb_truetype'ın modüle ait kopyası): dolgu kapsaması → kontur (Öklid uzaklık dönüşümüyle
  genişletme, alt piksel kenar) → gölge (kaydırma + üç kutu bulanıklığı), alttan üste birleştirilir.
  Ailenin kalın / italik yüzü yoksa kalınlaştırma ile, italik harfin dış hattı eğilerek üretilir. Sonuç
  `LayerStack::replacePixels` ile yeni tampona yüklenir.
- `Kutil::FontCatalog` fontları ilk kullanımda tarar (gömülü Inter başta; Windows'ta
  %WINDIR%\Fonts ve kullanıcı fontları, diğerlerinde /usr/share/fonts vb.).
  Dosyanın yalnızca tablo dizini ile `name` / `OS/2` / `head` tabloları okunur;
  yüzler tipografik aile adına göre gruplanır, her biçim için ağırlığı ve
  genişliği en yakın yüz seçilir. Katman ailenin adını saklar; makinede yoksa
  Inter ile çizilir. Inter `lib-assets/` altında, `FontCatalog::setAssetRoot`
  köküne (varsayılan çalışma klasörü) göredir; başsız motor betik klasörüne
  geçmeden önce kökü sabitler. Hangi tamponun hangi içerik için üretildiği hatırlanır:
  geri al / yinele sonrası yeniden çizilmez (yinele dalı korunur).
- Rasterleştirici UI'dadır: font kaynağı ImGui ile gelir; utility'ye font
  bağımlılığı eklenmez.
- Nokta ve kutu metni: `TextContent::boxWidth` 0 ise nokta metnidir (x hizalamaya
  göre çapa); > 0 ise kutu metnidir (x sol kenar, satırlar sözcük sözcük sarılır,
  sığmayan sözcük harften bölünür, hizalama kutu içindedir). Kayıt: `L_TEXT_BOX`.
- Metin aracı: metin tuvalde, yerinde yazılır. Tıklama nokta metni, sürükleme kutu metni açar
  (`LAYER_ADD_TEXT`, `TextEditData::pendingBoxWidth`); "Metin yazın" örneği seçili gelir, ilk
  harf yerine geçer. Yeni yazının boyutu kısa kenarın 1/14'üdür. Metnin içi imleç ve seçim, dış
  kenarı taşımadır. Tutamaklar: sol / sağ kenar kutu genişliği, köşeler yazı boyutu (karşı köşe
  sabit). Esc, Ctrl+Enter ya da boş yere tıklama yalnızca bitirir. Gezinme araçlarıyla
  metne çift tıklama da düzenlemeyi açar; bitince o araca dönülür.
- İmleç ve seçim `Kui::TextCursor`'dadır (bayt konumu, UTF-8 sınırları); satır ve harf yerleri
  `Kutil::TextLayout::lines`'tan gelir, ekrana dönüşüm zinciriyle taşınır. Yazarken
  `PlatformImeData.WantTextInput` ile kısayollar kapanır. Aralıksız yazma (0,7 sn) tek geri alma
  adımıdır (`TextEditData::historyHoldFrame`).
- Yazılmamış örnek (`TextEditData::isSample`) ve boş metin katmanı bitince silinir; kaydetme, dışa
  aktarma, sayfa değiştirme ve gösterimden önce `MainUI::dropUnwrittenText` kaldırır.
- Metnin yanındaki küçük çubuk (`QuickTextToolbox::renderCompact`) font, boyut, renk, kalın /
  italik ve hizalamayı taşır; aralık, dış çizgi ve gölge Metin Bar'dadır. Font listesinde aile adları
  kendi yazı tipiyle çizilir (`Kui::FontPreviews`: görünen satırlar, karede en çok ~6 ms).
  Kayıt: `L_TEXT`, `L_TEXT_STYLE`, `L_TEXT_FONT` ve `L_TEXT_CONTENT` (kaçışlı).

### Şekil katmanı ve renk seçici

- `LayerType::SHAPE` içeriği `Kutil::ShapeContent`'tir (0-1 noktalar + stil): elips, çizgi, dikdörtgen (köşe
  yarıçapı), vektör yolu (açık / kapalı, isteğe bağlı yumuşak eğri). Piksel hali `Kui::ShapePipeline` ile içerik
  değişince CPU'da üretilir (`Kutil::ShapeRasterizer`: dolguda tam alan örtüsü, konturda uzaklık). Dönüşümle
  büyütülen şekil ve yakın görünüm `ShapeDetail` ile yeniden çizilir, pikselleşmez.
- `Kui::ShapeTool`: sürükleyerek çizer (Shift eşit kenar / 45°, Alt ortadan); seçili şekil tutamaklarla ve
  gövdesinden düzenlenir, bar ve Özellikler seçili şeklin stilini değiştirir. Vektör: her tık nokta, başlangıca tık
  kapatır, Enter ya da çift tık bitirir, Backspace / Ctrl+Z son noktayı siler, Esc vazgeçer. Seçili şeklin dışına
  tık seçimi bırakır (vektörde yeni yolun ilk noktasıdır). Taşıma aracında çift tık şekli düzenlemeye açar.
- Kayıt: `L_SHAPE`, `L_SHAPE_POINTS`. Betik üretici şekilleri henüz yazmaz, not düşer.
- Renk seçici (`Kui::ColorPicker`, fırçada Alt): önizleme birleşiminden nokta, 3×3 ya da 5×5 ortalama okur; fırça,
  şekil ve yeni metin rengini ayarlar.

### Pano ve taşıma

- `Kui::ClipboardPipeline`: Ctrl+C / Ctrl+X / Ctrl+V (yeni katman, yerinde),
  Ctrl+J (seçimi yeni katmana kopyala), Ctrl+Shift+J (seçimi yeni katmana taşı),
  Delete (seçili pikselleri sil). Seçim varsa yalnızca seçili alan (yumuşatmasıyla).
  Arka plan ve metin katmanında kes / taşı kopyala gibi davranır (kaynak bozulmaz).
- Taşıma aracı seçim varken sürüklemede seçili pikselleri taşır (`MoveInput`):
  parça kaldırılır (`scaleAlphaByMask`), kayık olarak bindirilir
  (`compositeOffsetRgba8`), seçim de birlikte kayar. Seçim yokken tuvali kaydırır.

### Manyetik kement

- Vision'da `EdgeAnalysis.cu` (`edgeCostMap`): ayarlanmış görüntünün Sobel
  parlaklık gradyanından maliyet haritası (≤ 1024 px, güçlü kenar = düşük maliyet).
- Utility'de `Kutil::LiveWire`: maliyet haritasında Dijkstra (8 komşu, yerel
  pencere ≤ 640 px) ile en ucuz yol; kapatılan yol Douglas-Peucker ile sadeleşir.
- Araç (`MagneticLassoTool` + `MagneticLassoPipeline`): tıklama çapa koyar, imleçle
  önizleme kenara yapışır; başlangıca tıklama / çift tık / Enter kapatır,
  Backspace son çapayı siler, Esc vazgeçer. Birleştirme seçim barındaki modla.

### Seçim, maske ve kırpma (kivilcim-utility)

- **Koordinat sistemleri** `Kutil::CanvasTransform` içinde toplanır: ekran
  (ImGui) ↔ görüntü pikseli (proje boyutu, sol üst, y aşağı) ↔ normalize (0-1)
  ↔ kaynak (tam çözünürlük) ↔ tampon satırı (satır 0 alt kenar). Tuval
  (`CanvasPanel`) görüntüyü ve kaplamaları bu dönüşümün köşe ve UV'leriyle
  `AddImageQuad` olarak çizer; araçlar ekran noktasını yalnızca bu sınıfla çevirir.
- **Görünüm**: yakınlaştırma imlecin altındaki noktayı sabit tutar
  (`zoomAround`). Baz Bar'ın döndür (90°) ve aynala butonları yalnızca
  görünümdür (`ViewportData::quarterTurns`, `mirrorHorizontal/Vertical`);
  görüntü verisi değişmez. Aynalama döndürmeden sonra, ekran ekseninde yapılır.
- **Seçim verisi** normalize şekillerdir (`Kutil::SelectionShape`: çokgen +
  işlem). Dikdörtgen seçim ekranda çizilir ve köşe köşe görüntüye taşınır
  (döndürülmüş görünümde de doğru). Şekiller sırayla birleşir: yeni / ekle /
  çıkar / kesişim (bar modu; Shift = ekle, Alt = çıkar, Shift+Alt = kesişim).
  "Yeni" modda tıklamak seçimi kaldırır. Ctrl+A tümünü seçer, Ctrl+D kaldırır.
- **Maske** (`Kutil::SelectionMask`): proxy boyutunda 8 bit, GPU'da üretilir.
  Kenarlar piksel başına 2×2 örnekle yumuşak rasterleştirilir; yumuşatma üç
  geçişli kutu bulanıklığıdır (≈ Gauss, yarıçap ≈ 2σ). Yalnızca şekiller
  değişince rasterleştirilir, yalnızca yumuşatma değişince bulanıklık yeniden
  çalışır. Yumuşatma kaynak pikseli cinsindendir, proxy'ye ölçeklenir.
  Piksel matematiği `MaskMath.cuh`'tadır (host+device, CPU'da test edilir).
- **Tuval kaplaması** (`Kui::SelectionPipeline`): seçilmeyen alan koyulaşır,
  sert maskenin kenarında yürüyen karıncalar; ≤ 1024 px dokuya yazılır.
- **Seçime ayar**: seçim varken eklenen ayar seçimi kendi maskesi olarak alır
  (`LayerAdjustment::maskShapes`, `maskFeather`). Hat ayar öncesi görüntüyü
  saklar, ayarı uygular ve `blendRgbByMask` ile maskenin dışını geri karıştırır.
  Özellikler panelinden maske seçimle güncellenir veya kaldırılır; katmanlar
  panelinde maskeli ayarın satırında maske rozeti görünür.
- **Kırpma tahribatsızdır** (`CropData`, normalize): katmanlar, ayarlar ve
  seçim tüm görüntüde kalır; tuval yalnızca kırpılmış bölgeyi gösterir,
  dışa aktarma bu bölgeyi kullanacaktır. Kırpma aracı açıkken görüntünün
  tamamı ve çerçeve görünür; tutamaklar, taşıma, oran kilidi, Enter / Esc.
  Düzen › Kırpma › Kırpmayı kaldır ile geri alınır.

### Betik dili ve başsız motor (kivilcim-script, kivilcim-headless)

- Dosya uzantısı `.kvlcm-betik`. Sözdizimi:
  - Atama `ad = ifade`; türlü bildirim `tür ad = ifade`; yorum `#`; deyimler satır sonu veya `;` ile ayrılır.
  - Türler (çalışma alanının katmanları): `resim` / `image`, `metin` / `text`, `fiziksel` / `depth`,
    `ışık` (`isik`) / `light`, `maske` / `mask`, `sayi` / `number`, `yazi` / `string`. Tür sözcükleri
    bağlamsaldır: yalnızca `tür ad =` kalıbında türdür. Fiziksel katman resim beklenen yere (ör.
    `harmanla`) gri harita olarak, yazı metin beklenen yere metin katmanı olarak geçer.
  - İşlem `islem ad(p1, p2) { … }` (İngilizce `function`); tanımdan önce çağrılabilir, kendini
    çağıramaz, iç içe tanımlanamaz. Parametreler başvurudur: işlem çağıranın resmini değiştirir.
  - Döngü `her resim : dizin { … }` (İngilizce `for image : folder { … }`); kaynak klasör yoludur, içindeki png / jpg / bmp / tga ada göre işlenir.
  - Zincir `foto.parlak(0.1).kontrast(1.2)` alt satırdan `.` ile sürebilir. Yöntemler hedefin
    türüne göre seçilir (`renk`: metin ve ışıkta ayrı komutlardır). Resim, metin, ışık ve fiziksel
    katman yerinde değişir; analizler (`kenarBul`, `sobelX/Y`, `hareket`) yeni resim,
    `mesafeHarita` fiziksel katman döndürür. Maske işlemleri (`topla`, `eksilt`, `ortak`, `ters`,
    `yumusak`) yeni maske döndürür. `b = a` değişebilir değerin kopyasını alır.
  - Maske: `kutu` / `elips` / `serbest(x1, y1, …)` (normalize, sol üst orijin). Ayar ve filtrelerin
    isteğe bağlı son argümanıdır; aradaki isteğe bağlı sayılar atlanabilir (`beyazDenge(25, m)`).
  - Metin: `metin y = "MERHABA"`, `konum`, `boyut` (resim pikseli), `font`, `renk` (0-255), `kalin`,
    `italik`, `hiza`, `genislik`, `kontur`, `golge`; `foto.ekle(y)` resme çizer.
  - Işık: `nokta(x, y)`, `paralel(azimut, açı)`, `spot(x, y, hedefX, hedefY)`; `renk`, `guc`,
    `yukseklik`, `erisim`, `koni`. `foto.yak(fiziksel, ışık…).ortam(x).golge(x).portre()`: `ortam`, `golge` ve `portre`
    yalnızca bu zincirde geçerlidir ve tek ışıklandırmanın ayarı olarak toplanır.
  - Çok satırlı yazı üç tırnakla (`"""`) yazılır. Açılıştan hemen sonraki satır sonu yazıya girmez; kapanış kendi
    satırındaysa önceki satır sonu ve her satırdan kapanışın girintisi atılır. Kaçışlar tek tırnaktaki gibidir
    (yalnızca `\"` ve `\\`; `"C:\new"` olduğu gibi kalır).
  - Fiziksel katman: `oku("x.kdepth")` (kayıtlı katman), `foto.mesafeHarita()` (tahmin);
    `.hat(seviye, x1, y1, …)` izohips, `.alan(seviye, x1, y1, …)` sabit derinlikli alan ekler.
- Her komutun Türkçe ve İngilizce adı vardır (`CommandRegistry`; hedef türü, değişken sayıda
  parametre ve `bind` ile argüman bağlama orada); ayrıştırıcı ikisini de kabul eder. Türkçe adlarda ç ğ ı ö ş ü İ kullanılmaz (istisna: kullanıcının seçtiği `ışık` türü; `isik` de geçerli). Öneri ve üretilen kodun dili Ayarlar › Genel › Betik'tedir (`PreferenceData::scriptLanguage`).
- `Analyzer` tanımsız değişken / bilinmeyen komut (en yakın komutu önerir) / bildirilen tür /
  argüman sayısı ve türü / yöntemin hangi türe ait olduğu / işlem çağrıları / `ortam`-`golge`
  zinciri / nokta listeleri denetler; mesajlar Türkçedir. `Completion` önerileri hedefin türüne göre
  süzer (önceki satırdan süren zincirler dahil), satır başında tür sözcüklerini ve `islem` kalıbını önerir.
- `Interpreter` değerleri paylaşımlı tutar: resim tutamaçları son başvuru gidince `ImageBackend`'e
  bırakılır; metin / ışık / fiziksel tanımları (`ScriptValues.h`) yerinde değişir, maske ağacı
  değişmezdir. Türü çalışırken belli olan hedefte (işlem parametresi) yöntem gerçek türe göre seçilir.
  `kaydet(hedef)` hedef uzantısızsa klasördür, dosya kaynağın adıyla yazılır.
- Birleştirme: `harmanla(resim, oran, "kip")` ve saydamlığı koruyan
  `katman("dosya.png", opaklik, "kip", maske)`; `maskeResmi("dosya.png")` gri resmi maske yapar.
  Kip adları `BlendModes.cuh` listesindedir. Grupların opaklığı, modu, maskesi ve ayarları ile kırpma betikte
  yoktur; `ScriptGenerator` bunları not olarak yazar.
- Dönüştürme: `donustur(x, y, olcekX, olcekY, aci, eksenX, eksenY)`, `buk("bicim", miktar)` ve
  `bukNokta(sol, ust, sag, alt, 32 sayı)`; yalnız `katman(...)` ya da `ekle(...)` ardından gelir ve yazılış sırasıyla
  uygulanır. `buk` içerik kutusunu kullandığı için `donustur`'dan önce yazılır.
- Renk komutları: `seviye`, `otoSeviye`, `egri`, `tonEgri`, `renkAralik`, `lut`, `lutResim`, `lutKaydet`. `ayar`
  ayrıca `"anahtar=değer"` metinleri alır (eğri, renk, LUT yalnızca böyle).
- Rötuş ve lens komutları: `benzerRenk`, `renkMaskesi` (maske üretir), `klonla`, `iyilestir`, `icerikDoldur`, `perspektif`,
  `bozulmaDuzelt`, `lensProfili`, `gurultuAzalt`. `lensProfili()` lensi dosyanın EXIF bilgisinden bulur, bulamazsa hata verir.
- `Kheadless::CudaImageBackend` ayarları çalışma alanıyla aynı anlamda uygular (`AdjustmentPipeline::applyAdjustment` ile birebir: RGB / HSV seçimi, gama tersi, beyaz dengesi ölçeği). İkisinden biri değişirse diğeri de güncellenmelidir. Kırpma, ölçek ve harmanlama CPU'dadır; kayıt `Kio::ImageExporter` ile.
  - Maskeli komut kopyada çalışır, `MaskRaster` (CPU, 4×4 örnek, üç geçişli kutu yumuşatma)
    kapsamasıyla özgüne karışır.
  - Metin `Kutil::TextRasterizer` ile çizilir (font boyutu resim pikseli).
  - Fiziksel katman `Kdepth::DepthLayerDocument` ile kurulur: `.kdepth` dosyası başlığındaki
    çalışma boyutunda açılır ya da resimden tahmin edilir; betikteki hatlar `applyContourEdit`
    (yoldaki hatlar itilir), alanlar `rebuild` ile eklenir.
  - Işıklandırma `Klight::LightingRenderer` + `OperationWrapper::applyLightingRgba` (çalışma
    alanıyla aynı birleştirme).
- Komut satırı: `KivilcimHeadless betik.kvlcm-betik [--en]`. Göreli yollar betiğin klasörüne göre çözülür.
- Arayüz: Araçlar › Betik düzenleyici `QuickScriptPanel`'i Özellikler'in yerinde açar (`WorkspaceLayout`: sütun 600 px, panel yüksekliğin ~%66'sı, Katmanlar en az 200 px).
  - Editör ImGuiColorTextEdit'tir (`include/ImGUI/extras`, MIT); iki Kıvılcım eki işaretlidir: `GetCursorScreenPosition` ve geri alınabilir `ReplaceSelection`. Döngü, işlem ve tür sözcükleri anahtar kelime rengindedir.
  - Kullanıcı yazmadıkça betik `ScriptGenerator` ile çalışma alanını izler; düzenleme yoksa editör
    boştur. Üretilen betik: düzenlemeler `islem duzenle(foto) { … }` bloğunda (arka plan ayarları,
    maskeli ayarlar maske değişkeniyle, katmanlar alttan üste türlü değişkenlerle; fiziksel katman
    kayıtlı projede `oku(.kdepth)`, değilse `mesafeHarita()`), ardından projenin görseline uygulanıp
    kaydedilir; klasör döngüsü yorum satırıdır. Karşılığı olmayanlar (piksel katmanları, bazı biçim
    ayarları) "Notlar"da yazılır.
  - Çalıştır, betiği arka plan iş parçacığında `ScriptRunner::runSource` ile yürütür; çalışma klasörünü değiştirmez.

### Kuş yardımcı (kivilcim-assistant)

- `Kassist`, yazılan isteği programın özelliklerine çevirir. Metin üretmez, ağa çıkmaz, görüntüye dokunmaz; bulunanı
  çağıran uygular. Dış kütüphane yok.
- `FeatureCatalog` (`resources/kus/ozellikler.kvlcm-kus`): özelliğin adı, nasıl uygulandığı (`EYLEM`), örnek istekleri ve
  yön / miktar sözcükleri, iki dilde. Yeni özellik buraya eklenir; örnekler değişince model yeniden üretilir.
- `LanguageModel`: multilingual-e5-small'un int8 çalıştırıcısı ve üstündeki sınıflandırıcı. Dosyayı
  `python tools/kus_model_uret.py <model klasörü> <çıktı>` üretir (~49 MB, depoda yok).
- `WishParser`: cümleyi parçalara böler, özelliği modelle ve terimlerle, yönü ve miktarı kurallarla bulur. Güveni 0,6'nın
  altında kalan ya da yönü anlaşılmayan istek `certain = false` olur: uygulanmaz, sorulur.
- `WishPlanner`: anlaşılmış istekleri katmana eklenecek ayarlara ya da açılacak araca çevirir. Ayarın değeri
  `Krender::AdjustmentAdvisor` ile görüntünün ölçümünden gelir; ölçümün gösterdiği kusurlar öneri düğmesi olur.
- Deneme: `KivilcimHeadless --istek <model> <cümle|dosya>` ve `--iste <model> <görsel> <cümle> [çıktı.png]`.
- Arayüz `Kui::AssistantPanel`: tuvalin sağ alt köşesinde neon kuş (`Theme/Neon`) ve paneli. Model ilk istekte arka planda
  yüklenir (`resources/kus/kus.kvlcm-model`; yoksa yalnızca öneri düğmeleri çalışır). Ölçümü MainUI,
  `AdjustmentPipeline::analyzeActiveLayer` ile yapar (seçim varsa seçili alan). Bir isteğin tüm ayarları aynı karede eklenir:
  tek geri alma adımı. "Geri al" yalnızca son adım kuşunkiyse görünür. Söylediği cümleler `AssistantTexts`'tedir;
  kataloğa eklenen özelliğin cümlesi de oraya yazılır.

### Düğüm grafiği / materyal (kivilcim-nodegraph)

- Shader düğümleri bağlanarak materyal üretilir (Unity Shader Graph benzeri). Bağlantılar
  türlüdür: sayı, vektör, renk (`float3`). Sayı vektöre / renge bağlanabilir (üç bileşene
  kopyalanır), vektör ↔ renk serbesttir, vektör sayıya bağlanamaz. Bir girişe tek bağlantı
  girer; döngü kurulamaz (`NodeGraph::connect` denetler). Tek materyal çıkışı vardır
  (`cikis`: temel renk, ışıma, opaklık) ve silinemez.
- Düğüm kimlikleri ve port adları Türkçe karaktersizdir (`tronIzgara`, `karistir`);
  arayüz adı dile göredir (`NodeDefinition::name`). Katalogda her düğümün CUDA şablonu
  vardır (`{i0}` girişler, `{o0}` çıkışlar).
- Cihaz kütüphanesi `kernels/KnodeLibrary.cuh`: `kn_` önekli saf fonksiyonlar
  (Shaders.cuh'taki `s…` efektlerinin girdiyi değiştirmeyen, zincirlenebilir hali).
  NVRTC ve nvcc ortaktır: sistem başlıkları `#ifndef __CUDACC_RTC__` içindedir
  (graphics'teki `Shaders.cuh` / `ElementaryNodes.h` de aynı kurala uyar).
- `MaterialCodegen` grafiği topolojik sırayla `knodeEvaluate` fonksiyonuna çevirir.
  Bağlantısız girişler parametre tamponundan okunur: **değer değişince yeniden derleme
  yoktur**, yalnızca yapı (düğüm / bağlantı) değişince. Kaynak yalnızca yapıya bağlıdır
  (ad ve konumlar girmez); önbellek anahtarı kaynağın özetidir. Prob
  (`probeId(düğüm, çıkış)`) herhangi bir çıkışın değerini döndürür: düğüm önizlemeleri
  ek derleme gerektirmez.
- Bağlam çekirdekleri (`KnodeKernels.cuh`): `knodePreview` (küre / küp / düzlem, piksel başına 4 örnekle yumuşak kenar, üst satır
  önce), `knodeImage` (görsel katmanı; RGBA ve derinlik satır 0 alt kenar, ışık
  uygulanmaz, opaklık kadar karışır), `knodeSurface` (3D G-tamponu: `KnodeSurface` dizisi).
  Her bağlam `KnodeSurface`'in bütün alanlarını doldurur; anlamı olmayan girdi
  varsayılan verir.
- Derleme: `NvrtcCompiler` cihaz mimarisine CUBIN üretir; NVRTC mimariyi tanımıyorsa
  PTX'e düşer. NVRTC dinamik bağlıdır (`CUDA::nvrtc`): `nvrtc_static` /MT (statik CRT) ile derlendiği için /MD projeyle bağlanamaz. DLL'ler `knode_copy_runtime(hedef)` ile programın yanına kopyalanır.
  `MaterialCompiler` NVRTC'yi işçi iş parçacığında çalıştırır (yalnızca en son istek),
  modülü ana iş parçacığında yükler, derleme sürerken son başarılı materyali kullanır;
  en çok 16 program önbellekte.
- Editör (UI): Araçlar › Materyal grafiği `Kui::NodeGraphEditor`'ı açar
  (`ExclusiveEditor::NODE_GRAPH`). Solda arama kutulu düğüm kütüphanesi (tıklanan düğüm
  görünümün ortasına), ortada imgui-node-editor tuvali (`include/ImGUI/extras/node-editor`,
  thedmd, MIT, develop dalı; sağ tık: aramalı ekleme menüsü, Del: sil, F: sığdır), sağda
  canlı önizleme (küre / küp / düzlem, dama zemin) ve seçili düğümün girişleri (bağlı
  girişte kaynağın adı), seçim yoksa materyal adı ve kullanım yeri; altta durum.
  - Kimlikler: düğüm = `Node::id`, pin = düğüm × 64 + (çıkış ? 32 : 0) + port, bağlantı =
    hedef düğüm × 64 + giriş + 1 (bir girişe tek bağlantı).
  - Yeni bağlantı grafiğin bir kopyasında denenir; tür / döngü hatası imlecin yanında
    gösterilir ve bağlantı reddedilir. Çıkış düğümü silinemez.
  - Düğüm konumları editörde değil grafikte tutulur (`Config::SettingsName = nullptr`):
    her kare çizilen düğümlerin konumu grafiğe geri yazılır, kayıt dosyası onları taşır.
  - Her düğümün başlığında ilk çıkışının önizlemesi (prob) çizilir: düğümler 160×160
    yuvalarla tek bir düşey şerit dokusunda (`CudaDynamicTexture`), tek eşitlemeyle.
    Derleme sürerken yeni düğümün önizlemesi derlenince görünür.
  - Kaydedilmemiş değişiklikte yeni / aç / kapat önce sorar (Kaydet / Kaydetme / Vazgeç).
- Dosya `.kvlcm-materyal` (satır tabanlı): `MATERIAL 1`, `NAME`, `CONTEXT
  yuzey|gorsel|arayuz`, `NODE kimlik tür x y`, `VALUE kimlik port değerler`,
  `LINK kaynak çıkış hedef giriş`, `EXPOSE kimlik port` (dışarı açık giriş). Varsayılan
  değerler yazılmaz; bilinmeyen satır ve türler uyarıyla atlanır.

### Materyal katmanı (LayerType::MATERIAL)

- Materyal görüntüye `LayerType::MATERIAL` katmanı olarak uygulanır:
  `Kdata::Layer::material` (`MaterialLayerSettings`). Katman grafiğin **kopyasını**
  taşır (`graphText`, .kvlcm-materyal metni) ve dosya yolunu (`filePath`) hatırlar:
  dosya silinse de proje açılır; dosya değişince Özellikler panelinde "Dosyadan
  güncelle" görünür (yaklaşık saniyede bir karşılaştırılır).
- Oluşturma: Katman › Yeni › Materyal... (dosya seçilir) veya Materyal
  grafiği penceresinde "Katman olarak uygula". İstek `NodeGraphContext` üzerinden
  gelir, `MainUI::createMaterialLayer` karşılar: aktif seçim (ve yumuşatması) maske olur;
  fiziksel katman varsa izdüşüm derinliğe sarılıdır (ilk fiziksel katman).
- Maske: seçim şekilleri (`maskShapes`, `maskFeather`; ayar maskeleriyle aynı biçim).
  Boşsa materyal tüm görüntüyü kaplar.
- İzdüşüm: düz veya fiziksel katmanın derinliğine sarılı (`relief` kabartma). Desen
  görüntü merkezine göre ölçeklenir, döndürülür (derece; çekirdeğe radyan), kaydırılır.
  `time` zamana bağlı düğümlerin sabit anıdır.
- Dışarı açık değerler: grafikte bir girişin sağ tık menüsündeki "Dışarı aç" girişi
  işaretler (`NodeGraph::setExposed`, dosyada `EXPOSE`). Katman yalnızca bu girişler için
  değer tutar (`MaterialValue`: düğüm, port adı, xyz); Özellikler panelinde düzenlenir.
  Grafik değişince artık dışarı açık olmayan değerler atılır. Değer değişimi derleme
  gerektirmez.
- `Kui::MaterialPipeline`: katman başına grafiği ayrıştırır, değerleri uygular, kendi
  `MaterialCompiler`'ıyla derler (yapı değişmedikçe derlemez). update() her kare: sonucu
  etkileyen özet (değerler, yapı, etkin program, maske, izdüşüm, derinlik revizyonu)
  değişince `markContentChanged`. Birleştirmede (`AdjustmentPipeline`) o ana kadarki
  birleşimden `knodeImageLayer` ile RGBA8 katman üretilir (alfa = materyal opaklığı ×
  maske) ve katmanın opaklığı / karışım moduyla `compositeLayerRgba8` ile karışır.
  Program henüz yoksa katman atlanır.
- Katman satırı: renk geçişli küçük resim + materyal ikonu; çift tık / sağ tık
  "Materyal grafiğini düzenle" editörü katmana bağlı açar ("Katmana uygula" kopyayı
  günceller). Çoğaltılamaz, ayar eklenemez, taşınamaz / kopyalanamaz (pikseli yoktur).
  Betiğe çevrilmez (not düşülür).
- Kayıt (.kvlcm katman meta): `L_MAT_FILE`, `L_MAT_SETTINGS izdüşüm derinlikId kabartma
  ölçek döndürme kaydırX kaydırY zaman`, `L_MAT_MASK` (ayar maskesi biçimi), `L_MAT_VALUE
  düğüm port x y z`, `L_MAT_GRAPH` (tek satır; `\\` ve `\n` kaçışlı, ham satırdan okunur).

### Sanal Işık (kivilcim-lighting)

- Katman › Yeni › Sanal ışık veya ışık katmanına çift tık `Kui::LightingEditor`'ü
  açar (`ExclusiveEditor::LIGHTING`). Yeni açılışta seçili (yoksa ilk) fiziksel
  katmana bağlı bir `LayerType::LIGHT` katmanı oluşturulur; fiziksel katman yoksa
  editör onu oluşturmaya yönlendirir.
- Işık katmanı yerinde ve canlı düzenlenir: `Kdata::Layer::lighting`
  (`Klight::LightingSettings`) ve `lightDepthLayerId`. Editör açıkken geçmiş
  askıdadır; "Tamam" tüm oturumu tek adım yapar, "Vazgeç" açılıştaki hale döner
  (yeni katmanı siler).
- Işıklar: nokta (konum, yükseklik, erişim), güneş / yönlü (azimut, yükseklik
  açısı), spot (konum, hedef, koni açısı, kenar yumuşaklığı), ortam (renk,
  yoğunluk). Yüzey: kabartma (derinlik → yükseklik), parlama, parlaklık. Gölge:
  koyuluk ve yumuşaklık. Konumlar normalize, yükseklik / mesafe görüntü genişliği
  cinsindendir. En fazla 16 ışık.
- `Kui::LightingPipeline` ayarlar veya derinlik belgesinin revizyonu değişince
  `Klight::LightingRenderer`'ı çalıştırır (derinlik çözünürlüğünde gölgelendirme
  çarpanı + parlama). Birleştirmede ışık katmanı o ana kadarki birleşimi
  (altındaki her şeyi) `applyLightingRgba` ile aydınlatır: c · gölgelendirme +
  parlama, "Etki" (opaklık) kadar. Fiziksel katman silinirse ışık etkisizleşir.
- Portre (`LightingSettings::portrait`): Gauss yüz ayrıntısından geniştir (genişliğin %3'ü), eğim ~24°'de
  sınırlanır (siluette hale olmaz), ışık yüzeyin arkasına sarar, gölge en yumuşak halindedir.
- Yüzey: derinlik önce ayrılabilir Gauss ile yumuşatılır ("Yüzey yumuşatma",
  sigma genişliğin en çok %1.2'si); fiziksel katmanın Laplace dolgusunun hat
  üzerinde bıraktığı kırışıklar ve silüet sıçramaları ışıkta dalga / benek
  yapmaz. Normal eğimi tanh ile sınırlanır (~63°).
- Gölge: ışık yönünde yumuşatılmış yükseklik alanı üzerinde ışın yürütme
  (yumuşak yükseklik alanı gölgesi, uzaklaştıkça büyüyen adım).
- Kayıt: `L_LIGHT_DEPTH`, `L_LIGHTING`, `L_LIGHT_SOURCE` satırları; aydınlatma
  açılışta yeniden üretilir.

### Fiziksel Katman (kivilcim-depth)

- Performans kuralları: sentez piramidi ve GPU tamponları çağrılar arasında
  korunur, kaba seviyeler GPU'da indirgenir (`restrictLevel`); yalnızca en ince
  seviyenin kısıtları CPU'dan yüklenir. Alanlar tarama satırıyla doldurulur.
  Sürüklerken `setInteractive(true)` (az yineleme, 0,05 s aralık), bırakınca tam
  çözüm. Analizden sonra sentez yapılmaz (hatlar tabanın seviye eğrileridir).
  Yüzdelik normalizasyon seyreltilmiş örnekten yapılır. Analiz pencere açıldıktan
  sonraki karede çalışır ("analiz ediliyor"); editör son analiz ve güncelleme
  sürelerini gösterir.

- Amaç: sahnenin derinliğini sanal ışıklandırma ve grafik araçlarına vermek.
  Işıklandırmanın kendisi ayrı bir araçtır.
- Veri: çalışma çözünürlüğünde (uzun kenar ≤ 1024 px) tek kanallı derinlik
  haritası; 1 = yakın, 0 = uzak; satır 0 alt kenar (proxy ile aynı düzen).
- Otomatik mod: `DepthEstimator` arayüzü taban derinliği üretir. Bugün
  `HeuristicDepthEstimator` (Vision `Kernels/DepthAnalysis.cu`: odak, pus,
  dikey konum; sonra görüntü rehberli bilateral yumuşatma ile kenar koruma)
  kullanılır; yapay zekâ modeli aynı arayüzü uygulayıp
  `DepthLayerDocument::setEstimator` ile takılır.
- İzohipsler `ContourExtractor` ile haritadan çıkarılır (marching squares +
  Douglas-Peucker). Kullanıcı nokta sürükler, seviye değiştirir, yeni hat veya
  alan (tek derinlik / gradyan) çizer.
- **Hatlar birbirini kesemez; iç hat dış hattı iter.** Bu kural geometrik itmeyle
  değil alanın sürekliliğiyle sağlanır (`DepthLayerDocument::applyContourEdit`):
  düzenlenen hatla kesişen ya da ona 3 px'ten fazla yaklaşan hatlar kısıt
  olmaktan çıkarılır, derinlik yeniden üretilir ve bu hatlar yeni derinlikten
  aynı seviyede yeniden çıkarılır. Tek bir sürekli alanın eş seviye çizgileri
  kesişemez. Sürüklerken 0,15 sn aralıkla, bırakınca kesin olarak çalışır.
- `DepthSynthesizer`: sonuç = taban + Δ. Hat ve alan pikselleri kısıttır,
  aradaki Δ Laplace ile (kaba-ince Jacobi, GPU) doldurulur. Düzenlenmeyen
  hatlarda Δ ≈ 0 olduğu için değişiklik yereldir. Elle modda taban sabittir.
- Editör UI'dadır (`Tools/DepthLayerEditor`); "Katmanlara ekle" belgeyi
  `LayerStack`'e "Fiziksel Katman" adıyla taşır. Katmana çift tık editörü açar.
- Vision'daki birleştirme ve derinlik ipucu kernelleri zincirlenebilir görüntü
  işlemi olmadığı için yalnızca `OperationWrapper` katmanına kadar çıkar
  (`EngineFactory` metodu yoktur).

### Arayüz dili (Kcore::Locale)

- Anahtar, kaynak koddaki Türkçe metindir: `tr("Kaydet")`. Çeviriler `resources/dil/<dil>.kvlcm-dil` dosyasında
  `"Türkçe" = "English"` satırlarıdır. Çevirisi olmayan metin Türkçe görünür.
- Kullanıcıya görünen her yeni metin `tr()` ile yazılır ve sözlüğe eklenir; ardından `python tools/dil_denetle.py`
  çalıştırılır (eksik çeviri, `%d` / `%s` ve `{}` uyuşmazlığı hata sayılır).
- `"Aç##kimlik"`: yalnızca `##` öncesi çevrilir. `tr()` sonucu kareler arasında saklanmaz; statik tablolar Türkçe kalır,
  gösterilirken çevrilir (dil Ayarlar'dan canlı değişir).
- Motor modülleri iletiyi Türkçe üretir, `tr()` çağırmaz. Arayüz gösterirken `tr(std::string)` ile kalıptan çevirir:
  `"'{}' işlemi yok."`. İç iletiler de çevrilir; tırnak içindeki ad (`'{}'`) olduğu gibi kalır.
- Yeni katman, sayfa ve proje adları o anki dilde üretilir ve belgede veri olarak saklanır; sonradan çevrilmez.
- Eklenti, ayar ve geçiş adları manifestteki ikinci adı (`"Ad" "Name"`) kullanır. Hazır materyal ve sunum şablonu
  yazıları sözlüktedir. Konsol günlüğü Türkçe kalır.
- İlk açılışta dil Windows'tan alınır (Türkçe → `tr_TR`, diğerleri `en_US`).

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
| nodegraph | `Knode` |
| script | `Kscript` |
| headless | `Kheadless` |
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
