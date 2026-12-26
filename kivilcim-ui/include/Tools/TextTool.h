#ifndef KIVILCIM_UI_TOOLS_TEXTTOOL_H
#define KIVILCIM_UI_TOOLS_TEXTTOOL_H

#include "imgui.h"

#include "Data/WorkspaceStateData.h"
#include "Layers/QuickTextToolbox.h"
#include "Text/TextRasterizer.h"
#include "Tools/TextCursor.h"
#include "Transform/CanvasTransform.h"

#include <cstdint>
#include <string>

namespace Kui {

    // Metin aracı. Yazı doğrudan tuvalde yazılır; imleç ve seçim katmanın dönüşümünü ve bükmesini izler.
    // - Boş yere tıklamak "Metin yazın" örneğiyle nokta metni açar, sürüklemek kutu metni çizer (satırlar sarılır).
    //   İlk harf örneğin yerine geçer; hiç yazılmazsa katman silinir.
    // - Var olan metne tıklamak onu düzenler, sürüklemek taşır. Taşıma aracında metne çift tık da düzenlemeyi açar;
    //   bitince o araca dönülür.
    // - Düzenlerken: içine tıklamak imleci koyar, sürüklemek seçer; kutunun kenarından tutmak taşır. Sol / sağ
    //   tutamak kutu genişliğini değiştirir (nokta metni kutuya dönüşür), köşeler yazı boyutunu karşı köşe sabit
    //   kalacak şekilde ölçekler.
    // - Esc, Ctrl+Enter ya da boş yere tıklamak yalnızca bitirir. Boş kalan metin katmanı silinir.
    // Metin Bar, Özellikler ve metnin yanındaki küçük araç çubuğu düzenlenen katmana uygulanır.
    class TextTool {
    public:
        void update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                    bool canvasHovered, bool canvasActivated, bool canvasActive, bool canvasReleased);

        // Farenin altındaki metni düzenlemeye açar (başka bir araçtan çift tık). Metin yoksa false.
        bool openAtMouse(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform);

        // Metin kutuları, seçim ve imleç (tuval çizim listesine).
        void draw(ImDrawList* drawList, const Kdata::WorkspaceStateData& state,
                  const Kutil::CanvasTransform& transform) const;

        // Düzenlenen metnin yanındaki küçük araç çubuğu (ImGui öğeleri; tuvalin kırpma bölgesi dışında çağrılır).
        void drawToolbar(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                         const ImVec2& areaMin, const ImVec2& areaMax);

    private:
        enum class DragMode { NONE, MOVE, SELECT, CREATE_BOX, RESIZE_LEFT, RESIZE_RIGHT, SCALE };

        // Tutamak sırası: 0-3 köşeler (sol üst, sağ üst, sağ alt, sol alt), 4 sol, 5 sağ kenar.
        static constexpr int HANDLE_COUNT = 6;

        DragMode dragMode = DragMode::NONE;
        int dragLayerId = -1;
        int dragHandle = -1;
        bool dragMoved = false;
        Kutil::RoiPoint dragStart;       // normalize
        Kutil::RoiPoint dragCurrent;     // normalize (kutu çizimi)
        float dragOriginX = 0.0f;
        float dragOriginY = 0.0f;
        float originBoxWidth = 0.0f;
        int originFontSize = 0;
        float originLeft = 0.0f;         // sürükleme başındaki sınır kutusu (normalize)
        float originTop = 0.0f;
        float originWidth = 0.0f;
        float originHeight = 0.0f;

        // Düzenleme oturumu
        int sessionLayerId = -1;
        TextCursor cursor;
        std::string knownText;           // en son görülen metin: dışarıdan değişince (geri al) imleç onu izler
        Kdata::TextStyle knownStyle;     // en son eşitlenen biçim: katman mı, bar mı değişti
        double lastEditTime = -1.0;      // son yazma (art arda yazılanlar tek geri alma adımı)
        double blinkStart = 0.0;
        bool typingAllowed = false;      // klavye tuvalde (başka bir alana yazılmıyor)
        Kdata::CanvasTool returnTool = Kdata::CanvasTool::TEXT;   // bitince seçilecek araç

        Kutil::TextRasterizer measurer;  // yalnızca yerleşim için
        Kutil::TextLayout layout;        // düzenlenen metin, proje pikseli
        std::uint64_t layoutKey = 0;

        QuickTextToolbox toolbar;
        ImVec2 toolbarSize;

        static Kdata::Layer* findLayer(Kdata::WorkspaceStateData& state, int layerId);
        static int hitTest(const Kdata::WorkspaceStateData& state, const Kutil::RoiPoint& normalized);
        static Kutil::RoiPoint handlePoint(const Kdata::TextContent& text, int handle);
        static int hitHandle(const Kdata::TextContent& text, const Kutil::TransformChain& chain, const Kutil::CanvasTransform& transform, const ImVec2& mouse);
        static ImGuiMouseCursor handleCursor(const Kdata::TextContent& text, const Kutil::TransformChain& chain,
                                              const Kutil::CanvasTransform& transform, int handle);
        void applyDrag(Kdata::WorkspaceStateData& state, Kdata::Layer& layer, const Kutil::RoiPoint& point,
                       const Kutil::CanvasTransform& transform);
        void beginEdit(Kdata::WorkspaceStateData& state, int layerId, const Kutil::RoiPoint* layerPoint, const Kutil::CanvasTransform& transform);
        void finish(Kdata::WorkspaceStateData& state);
        // Katman ile barın biçimini eşitler: hangisi değiştiyse öbürü onu izler. Katman değiştiyse true.
        bool syncStyle(Kdata::WorkspaceStateData& state, Kdata::Layer& layer);
        void updateLayout(Kdata::Layer& layer, const Kutil::CanvasTransform& transform);
        // Klavye; metin değiştiyse true. Düzenleme bittiyse state.textEdit.layerId -1 olur.
        bool handleKeyboard(Kdata::WorkspaceStateData& state, Kdata::Layer& layer);
        void placeCaret(const Kdata::Layer& layer, const Kutil::RoiPoint& layerPoint, const Kutil::CanvasTransform& transform, bool extend);
        // Fare düzenlenen kutunun dışında, kenarına yakın mı (taşıma)?
        static bool nearBorder(const Kdata::TextContent& text, const Kutil::TransformChain& chain,
                               const Kutil::CanvasTransform& transform, const ImVec2& mouse);
        static void drawFrame(ImDrawList* drawList, const Kdata::TextContent& text, const Kutil::TransformChain& chain,
                              const Kutil::CanvasTransform& transform, ImU32 color, float thickness);
        void drawCaret(ImDrawList* drawList, const Kutil::TransformChain& chain, const Kutil::CanvasTransform& transform, bool showCaret) const;
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_TEXTTOOL_H
