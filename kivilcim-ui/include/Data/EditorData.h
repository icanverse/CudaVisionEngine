#pragma once
#include "Data/LayerData.h"
#include "Export/ImageExporter.h"

#include <optional>
#include <string>
#include <vector>
// Gerekirse Node veya IsoLine yapılarını buraya include edebilirsin

namespace Kdata {

    // ==========================================
    // BAĞIMSIZ EDİTÖRLER VE MODALLAR
    // ==========================================
    enum class ExclusiveEditor {
        NONE,
        ISO_DEPTH,              // İzohips Derinlik Editörü
        LIGHTING,               // Sanal Işık Editörü
        NODE_GRAPH,             // Düğüm Grafiği Editörü
        MATERIAL_GALLERY,       // Materyal galerisi
        TEXT_EDITOR,            // Gelişmiş Metin Editörü
        SAVE_AS_DIALOG,         // Farklı Kaydet Modalı
        EXPORT_SETTINGS,        // Çıktı Ayarları Penceresi
        IMPORT_DIALOG,          // İçe Aktarma Modalı
        MERGE,                  // Dosya › Birleştir (EditorData::mergeKind)
        PRINT,                  // Dosya › Yazdır
        SUBJECT,                // Konuyu seç / Arka planı sil / Derinliği çıkar (EditorData::subjectAction)
        PREFERENCES             // Motor/Proje Ayarları
    };

    // Yapay zekâ işi (SubjectDialog): ne yapılacağı. SCENE_DEPTH: derinlik çıkarıp fiziksel katman olarak ekler.
    // Birleştirme penceresinin işi: farklı odak, farklı pozlama, yan yana kareler.
    enum class MergeKind { FOCUS, HDR, PANORAMA };

    enum class SubjectAction { SELECT, REMOVE_BACKGROUND, SCENE_DEPTH };

    // ==========================================
    // EDİTÖR BAĞLAMLARI (Gelecekte şişecek kısımlar)
    // ==========================================
    
    // İzohips editörünün kendi karmaşık verileri
    struct IsoDepthContext {
        // İleride std::vector<IsoLine> isoLines; gibi veriler buraya gelecek
        float currentDepthValue = 0.5f;

        // Düzenlenen fiziksel katmanın kimliği; -1 ise yeni katman oluşturulur.
        int editingLayerId = -1;
    };

    // Sanal ışık editörü: düzenlenen ışık katmanı (-1 = yeni katman)
    struct LightingContext {
        int editingLayerId = -1;
        std::string preset;          // yeni ışık katmanının hazır ayarı (Klight::LightingPresets); boş: tek nokta ışık
    };

    // Dışa aktarma (Dosya › Dışa aktar...). Klasör / ad boşsa pencere açılışta doldurur.
    // Dışa aktarma biçimi kivilcim-io'nundur (Kio::ImageExporter).
    using ExportFormat = Kio::ExportFormat;

    struct ExportContext {
        ExportFormat format = ExportFormat::PNG;
        int quality = 92;               // JPEG / WebP / PDF (1-100)
        bool lossless = false;          // WebP: kayıpsız (quality kullanılmaz)
        bool keepTransparency = true;   // PNG / TGA / TIFF / WebP; diğerlerinde beyaz zemine düzleştirilir
        int bitDepth = 8;               // PNG / TIFF: 8 ya da 16
        static constexpr int CMYK = 3;
        int outputProfile = 0;          // Krender::ColorManagement::OutputProfile (PNG / JPEG / TIFF / WebP; diğerleri sRGB) ya da CMYK (TIFF)
        float scale = 1.0f;             // proje boyutuna göre (customSize kapalıyken)
        bool customSize = false;
        int customWidth = 0;
        int customHeight = 0;
        bool lockAspect = true;
        bool allPages = false;          // çok sayfalı çalışma alanında: belge biçiminde tek dosya, görselde sayfa başına bir dosya
        std::string folder;
        std::string fileName;
        std::string pluginFormat;       // eklentinin DISA_AKTAR öğesi (UiItem kimliği; boş: yerleşik biçim)
    };

    // Görünüm › Baskı önizlemesi. Yalnızca ekranı etkiler; profil dışa aktarmadaki CMYK için de kullanılır.
    struct PrintProofState {
        bool enabled = false;
        bool warnGamut = false;         // basılamayan renkler gri
        bool paperColor = false;        // kâğıdın rengi, mürekkebin gerçek siyahı
        bool chooseProfile = false;     // istek: profil seçme penceresi
        std::string profileName;        // boş: kullanılabilir profil yok
    };

    // İçe aktar: seçilen görseller etkin sayfaya katman ya da belgeye yeni sayfa olur.
    struct ImportContext {
        static constexpr int AS_LAYER = 0;
        static constexpr int AS_PAGE = 1;
        std::vector<std::string> paths;
        int target = AS_LAYER;          // son seçim hatırlanır
        bool asSmartObject = false;     // AS_LAYER: özgün boyutuyla; görsel sayfadan büyükse seçili gelir
    };

    // Farklı kaydet: projenin kopyası (yeni kimlik) kütüphaneye eklenir.
    struct SaveAsContext {
        std::string name;
        std::string folder;
        bool continueWithCopy = true;   // çalışma alanı kopyaya geçer
    };

    // Node tabanlı sistem verileri
    // Materyal grafiği (Araçlar › Materyal grafiği) ve materyal katmanları arasındaki istekler.
    struct NodeGraphContext {
        // Pencere açılınca bu materyal katmanının grafiği düzenlenir (-1: bağımsız grafik).
        int editingMaterialLayerId = -1;

        // Yeni materyal katmanı isteği (MainUI karşılar: seçim maske olur).
        bool createLayerRequested = false;
        std::string createLayerGraph;      // .kvlcm-materyal metni
        std::string createLayerPath;       // UTF-8 dosya yolu (boş olabilir)
        std::string createLayerName;
        // Sonuç: isteği yapan pencere bir sonraki karede okur ve temizler.
        int createdLayerId = -1;
        std::string createLayerError;      // boş değilse katman eklenemedi

        // Düğüm editörü hangi işle açılsın (editör okuyunca NONE olur).
        enum class Request { NONE, MATERIAL, TRANSITION };
        Request request = Request::NONE;
        std::string transitionPluginId;    // TRANSITION: bu kullanıcı geçişi düzenlenir (boş: yeni geçiş)
        // TRANSITION: yeni geçiş bu tarifle başlar (kuşa yazılan istek).
        struct TransitionWish {
            std::string ready;             // hazır grafiğin dosya adı, sıra numarasız ("yanma"); boş: rastgele
            float speed = 1.0f;
            std::string color;             // ışıyan kenarın rengi ("#rrggbb"); boş: grafiğinki
        };
        std::optional<TransitionWish> transitionWish;

        // Galeri açılınca bu katmanın materyali değiştirilir (-1: yeni katman).
        int galleryLayerId = -1;

        // Seçili materyal katmanının derleme durumu (MainUI yazar, Özellikler paneli gösterir; boş: hazır).
        std::string activeLayerStatus;
    };

    // ==========================================
    // EDİTÖR YÖNETİCİSİ
    // ==========================================
    // Çalışma alanındaki araç çubuklarının görünürlüğü (Katmanlar › Araç Çubukları).
    struct ToolbarVisibility {
        bool baseBar = true;        // sol üst: geri al, döndür, yakınlaştır, aynala
        bool contextBar = true;     // Baz Bar'ın sağı: aktif araca göre bar
        bool leftPanel = true;      // Sol Araç Paneli
        bool rightPanel = true;     // Sağ Araç Paneli (ayarlar)
        bool properties = true;     // Özellikler
        bool layers = true;         // Katmanlar
        bool assistant = true;      // Kuş yardımcı (tuvalin sağ alt köşesi)

        void showAll() { *this = ToolbarVisibility{}; }
        bool allVisible() const {
            return baseBar && contextBar && leftPanel && rightPanel && properties && layers && assistant;
        }
    };

    // Betik paneli (Araçlar › Betik düzenleyici): Özellikler'in yerinde açılır,
    // aşağı doğru uzayıp Katmanlar'ı küçültür, sütunu genişletip tuvali daraltır.
    struct ScriptPanelData {
        bool open = false;
        bool generateRequested = false;   // açılışta çalışma alanından betik üret
        int language = 0;                 // Kscript::Language (Ayarlar'dan; MainUI her kare yazar)
    };

    // Işık efektleri paneli ile Kui::LightEffects arasındaki istekler (geçici).
    enum class LightEffectRequest { NONE, CHOOSE, CONFIGURE, ACCEPT, CANCEL, FOCUS, RIM, INVERT_SELECTION };
    struct LightEffectsContext {
        struct Entry {
            std::string id;                         // ContentItem kimliği
            std::string name;
            unsigned int thumbnail = 0;             // sahibi LightEffects; 0: henüz yok
            bool secondColor = false;
            bool needsSubject = false;
            float color[3] = {1.0f, 0.13f, 0.19f};  // paketin kendi renkleri
            float color2[3] = {0.05f, 0.8f, 1.0f};
        };
        std::vector<Entry> entries;
        LightEffectRequest request = LightEffectRequest::NONE;
        LightEffectTag wanted;                      // CHOOSE / CONFIGURE için istenen paket, renkler, güç
        int groupId = -1;                           // düzenlenen grup; -1: henüz seçilmedi
        bool previewing = false;                    // grup henüz kabul edilmedi (geçmiş askıda)
        bool hasSubject = false;
        float aspect = 1.5f;                        // küçük resimlerin en boy oranı
    };

    struct EditorData {
        LightEffectsContext lightEffects;
        ExclusiveEditor activeEditor = ExclusiveEditor::NONE;
        SubjectAction subjectAction = SubjectAction::SELECT;
        MergeKind mergeKind = MergeKind::FOCUS;
        PrintProofState printProof;
        bool modelDownloadRequested = false;    // onay verildi: köşe kartı (ModelDownloadCard) subjectAction'ın modelini indirsin
        bool modelDownloading = false;
        SubjectAction modelDownloadAction = SubjectAction::SELECT;      // inen modelin işi
        float modelDownloadProgress = 0.0f;     // 0-1
        bool depthWanted = false;               // derinlik kullanan ilk ayar / hareket eklendi: model kuruluysa derinlik çıkarılsın
        bool commandSearchRequested = false;    // Ctrl+K kutusunu aç
        ToolbarVisibility toolbars;
        ScriptPanelData script;

        IsoDepthContext isoDepthCtx;
        LightingContext lightingCtx;
        ExportContext exportCtx;
        SaveAsContext saveAsCtx;
        ImportContext importCtx;
        NodeGraphContext nodeGraphCtx;

        bool isEditorActive() const {
            return activeEditor != ExclusiveEditor::NONE;
        }
    };

}
