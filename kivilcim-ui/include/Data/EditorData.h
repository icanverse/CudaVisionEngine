#pragma once
#include <string>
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
        TEXT_EDITOR,            // Gelişmiş Metin Editörü
        SAVE_AS_DIALOG,         // Farklı Kaydet Modalı
        EXPORT_SETTINGS,        // Çıktı Ayarları Penceresi
        IMPORT_DIALOG,          // İçe Aktarma Modalı
        PREFERENCES             // Motor/Proje Ayarları
    };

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
    };

    // Çıktı ayarlarının verileri
    struct ExportContext {
        int format = 0;         // 0: PNG, 1: JPG, 2: KVLCM
        int quality = 100;
        std::string exportPath = "";
    };

    // Node tabanlı sistem verileri
    struct NodeGraphContext {
        // Node bağlantıları, aktif node vb.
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

        void showAll() { *this = ToolbarVisibility{}; }
        bool allVisible() const {
            return baseBar && contextBar && leftPanel && rightPanel && properties && layers;
        }
    };

    struct EditorData {
        ExclusiveEditor activeEditor = ExclusiveEditor::NONE;
        ToolbarVisibility toolbars;

        IsoDepthContext isoDepthCtx;
        LightingContext lightingCtx;
        ExportContext exportCtx;
        NodeGraphContext nodeGraphCtx;

        bool isEditorActive() const {
            return activeEditor != ExclusiveEditor::NONE;
        }
    };

}