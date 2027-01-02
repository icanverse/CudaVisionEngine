#ifndef KIVILCIM_UI_TOOLS_DEPTHLAYEREDITOR_H
#define KIVILCIM_UI_TOOLS_DEPTHLAYEREDITOR_H

#include "Cuda/CudaBuffer.cuh"
#include "Data/WorkspaceStateData.h"
#include "Depth/DepthLayerDocument.h"
#include "Depth/DepthPaint.h"
#include "Depth/DepthShapes.h"
#include "Processing/DepthJob.h"
#include "Roi/LiveWire.h"
#include "imgui.h"

#include <memory>
#include <vector>

class CudaDynamicTexture;

namespace Kui {

    class AdjustmentPipeline;
    class LayerStack;

    // Fiziksel Katman oluşturucu penceresi (Araçlar > Oluştur > Fiziksel derinlik katmanı).
    //
    // Görüntü üstünde derinlik önizlemesi (mavi uzak → kırmızı yakın) ve eş derinlik
    // hatlarını gösterir. Otomatik modda görüntü analiz edilir (yapay zekâ modeli kuruluysa onunla) ve hatlar çıkarılır;
    // kullanıcı fırçayla yaklaştırır / uzaklaştırır, kenara yapışan bir çizgiyle
    // alan çevirir ya da hatları tek tek düzenler. Elle modda boş haritadan başlanır. "Katmanlara ekle" ile sonuç
    // "Fiziksel Katman" adıyla katman listesine girer; tuvalde çizilmez.
    // Editörün kendi geri al / yinele geçmişi vardır (Ctrl+Z / Ctrl+Y); "Vazgeç"
    // belgeyi editör açıldığındaki haline döndürür. Hatlar birbirini kesemez:
    // sürüklenen hat yolundaki hatları iter (DepthLayerDocument::applyContourEdit).
    // Hesaplar kivilcim-depth modülündedir (Kdepth).
    class DepthLayerEditor {
    public:
        DepthLayerEditor();
        ~DepthLayerEditor();

        DepthLayerEditor(const DepthLayerEditor&) = delete;
        DepthLayerEditor& operator=(const DepthLayerEditor&) = delete;

        // state.editors.activeEditor == ISO_DEPTH iken pencereyi çizer.
        void render(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline, LayerStack& layerStack, ImGuiID viewportId = 0);

        // Pencereyi kapatır; katmanlara eklenmemiş yeni belge atılır.
        void close();

    private:
        enum class EditorTool { BRUSH, REGION, DRAW_LINE, SELECT };

        bool open(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline, LayerStack& layerStack);
        void refreshPreview();
        void rebuildDepth();

        void renderCanvas(const AdjustmentPipeline& pipeline);
        void renderSidePanel(Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        bool renderDepthPicker(const char* id, float& value, float height);   // değiştiyse true
        void renderFooter(Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        void renderDiscardPopup(Kdata::WorkspaceStateData& state);

        // Seçili hattın / alanın derinliği kaydırıcıyla canlı değişir: sürüklerken hızlı
        // sentez, bırakınca tam çözüm; bütün sürükleme tek geri alma adımıdır.
        void syncDepthFromSelection();
        void beginLevelEdit();
        void updateLevelEdit();

        // Yerel geçmiş: her düzenlemeden önce pushUndo() çağrılır.
        void pushUndo();
        void undo();
        void redo();
        void clampSelection();
        void cancelAndClose(Kdata::WorkspaceStateData& state);

        void handleSelectTool(bool hovered, const ImVec2& mouse);
        void handleDrawLineTool(bool hovered, const ImVec2& mouse);
        void handleRegionTool(bool hovered, const ImVec2& mouse);
        void handleBrushTool(bool hovered, const ImVec2& mouse);
        void drawBrushCursor(ImDrawList* drawList, const ImVec2& mouse) const;
        void renderBrushOptions();
        void endBrushStroke();
        // Son çapadan verilen noktaya yol: kenara yapışma açıksa görüntü kenarını izler.
        bool prepareEdges();
        // Yakındaki en güçlü kenar (yoksa noktanın kendisi): basılı tutarak çizerken el titremesi kenara çekilir.
        [[nodiscard]] Kutil::RoiPoint nearestEdge(const Kutil::RoiPoint& point) const;
        [[nodiscard]] std::vector<Kutil::RoiPoint> routeTo(const Kutil::RoiPoint& to);
        void finishDraft();
        void cancelDraft();

        // Derinlik piksel koordinatı (satır 0 alt kenar) ↔ ekran.
        [[nodiscard]] int contourAt(const ImVec2& mouse) const;   // yoksa -1
        [[nodiscard]] ImVec2 toScreen(const Kutil::RoiPoint& point) const;
        [[nodiscard]] Kutil::RoiPoint toDepth(const ImVec2& screen) const;

        Kdepth::DepthLayerDocument* document = nullptr;            // düzenlenen belge
        std::unique_ptr<Kdepth::DepthLayerDocument> pendingDocument; // henüz katman olmayan yeni belge
        int editingLayerId = -1;
        bool isOpen = false;
        bool openFailed = false;

        std::unique_ptr<CudaDynamicTexture> previewTexture;
        Kivilcim::Core::Cuda::CudaBuffer<float> previewColors;

        // Araç durumu
        EditorTool tool = EditorTool::BRUSH;
        Kdepth::DepthBrush brush;
        Kdepth::RegionFillMode regionFillMode = Kdepth::RegionFillMode::CONSTANT;
        float currentDepth = 0.6f;
        float gradientDepthA = 0.2f;
        float gradientDepthB = 0.8f;
        bool closeNewLines = false;

        // Çizim taslağı
        std::vector<Kutil::RoiPoint> draftPoints;
        std::vector<std::size_t> draftAnchors;   // alan çiziminde tıklanan / bırakılan yerler (Geri tuşu birini siler)
        bool snapToEdges = true;
        bool draftDragging = false;              // alan basılı tutularak çiziliyor
        ImVec2 lastDraftScreen = ImVec2(0.0f, 0.0f);
        Kutil::LiveWire liveWire;                // ilk alan çiziminde kurulur
        std::vector<float> edgeCosts;            // liveWire'ın haritası (düşük = güçlü kenar)
        int gradientStage = 0;                   // 1: başlangıç noktası, 2: bitiş noktası bekleniyor
        Kdepth::DepthRegion pendingRegion;

        // Seçim
        int selectedContour = -1;
        int selectedPoint = -1;
        int selectedRegion = -1;
        bool draggingPoint = false;

        // Geçmiş
        std::vector<Kdepth::DepthDocumentState> undoStack;
        std::vector<Kdepth::DepthDocumentState> redoStack;
        Kdepth::DepthDocumentState initialState;     // "Vazgeç" bu duruma döndürür
        double lastLiveEditTime = 0.0;               // sürüklerken itme en fazla bu aralıkla hesaplanır

        // Analiz bir sonraki karelerde çalışır; arada tuvalde "analiz ediliyor" görünür.
        int pendingAnalysisFrames = 0;
        bool analysisSetsInitialState = false;       // yeni belge: analizden sonra "Vazgeç" noktası alınır
        void requestAnalysis();
        void runPendingAnalysis();
        void finishAnalysis(bool analyzed);
        [[nodiscard]] bool isAnalyzing() const { return pendingAnalysisFrames > 0 || depthJob.isRunning(); }
        void renderModelRow(Kdata::WorkspaceStateData& state);
        DepthJob depthJob;                           // model kuruluysa "Otomatik" onunla çıkarılır, olmazsa klasik yöntemle
        bool analyzedWithModel = false;              // bu pencerede son analiz modelle yapıldı
        bool modelFailed = false;

        // Görünüm
        float overlayOpacity = 0.55f;
        bool showContours = false;                   // kapalıyken yalnızca seçili / üstünde durulan hat çizilir
        int hoveredContour = -1;
        bool levelEditing = false;
        bool discardRequested = false;
        ImVec2 imageMin = ImVec2(0.0f, 0.0f);
        ImVec2 imageSize = ImVec2(1.0f, 1.0f);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_DEPTHLAYEREDITOR_H
