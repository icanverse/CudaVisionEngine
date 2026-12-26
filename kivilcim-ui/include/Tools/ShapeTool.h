#ifndef KIVILCIM_UI_TOOLS_SHAPETOOL_H
#define KIVILCIM_UI_TOOLS_SHAPETOOL_H

#include "imgui.h"

#include "Data/WorkspaceStateData.h"
#include "Transform/CanvasTransform.h"
#include "Transform/LayerTransform.h"

namespace Kui {

    // Şekil aracı. Her şekil ayrı bir katmandır ve sonradan düzenlenir.
    // - Daire, dikdörtgen ve çizgi sürüklenerek çizilir. Shift: eşit kenar / 45°, Alt: ortadan.
    // - Vektör yolu tıklanan noktalardan oluşur: başlangıca tıklamak kapatır, Enter ya da çift tık açık bitirir,
    //   Backspace ve Ctrl+Z son noktayı siler, Esc vazgeçer.
    // - Seçili şeklin tutamakları boyutunu (çizgide uçları, yolda noktaları) değiştirir, gövdesi taşır. Delete siler.
    //   Şekle tıklamak ya da katmanını seçmek onu seçer; boş yere tıklamak ve Esc bırakır.
    // Şekil Bar ve Özellikler seçili şekle, seçili şekil yoksa yeni çizilecek olana uygulanır.
    class ShapeTool {
    public:
        void update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                    bool canvasHovered, bool canvasActivated, bool canvasActive, bool canvasReleased);

        // Farenin altındaki şekli düzenlemeye açar (başka bir araçtan çift tık). Şekil yoksa false.
        bool openAtMouse(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform);

        void draw(ImDrawList* drawList, const Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) const;

    private:
        enum class DragMode { NONE, CREATE, MOVE, HANDLE };

        DragMode dragMode = DragMode::NONE;
        int dragHandle = -1;
        bool dragMoved = false;
        ImVec2 dragStartScreen;
        Kutil::RoiPoint dragStart;          // MOVE, HANDLE: katman uzayı; CREATE: tuval uzayı (normalize)
        Kutil::ShapeContent origin;         // sürükleme başındaki şekil
        Kutil::ShapeContent creating;       // çizilmekte olan şekil (tuval uzayı)

        int knownActive = -1;               // en son görülen seçili katman: değişince şekil seçimi onu izler
        int sessionLayerId = -1;
        Kutil::ShapeStyle knownStyle;       // en son eşitlenen ayarlar: katman mı, bar mı değişti

        void followSelection(Kdata::WorkspaceStateData& state);
        void syncStyle(Kdata::WorkspaceStateData& state);
        void handleKeyboard(Kdata::WorkspaceStateData& state, bool canvasActive);
        void beginDrag(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, const Kutil::RoiPoint& point);
        void applyDrag(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, const Kutil::RoiPoint& point);
        void addDraftPoint(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, const Kutil::RoiPoint& point);
        static void finishDraft(Kdata::WorkspaceStateData& state, bool closed);
        static void requestLayer(Kdata::WorkspaceStateData& state, Kutil::ShapeContent content);
        void cancel(Kdata::WorkspaceStateData& state);

        static Kdata::Layer* findLayer(Kdata::WorkspaceStateData& state, int layerId);
        static int hitTest(const Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, const Kutil::RoiPoint& canvasPoint);
        static int handleCount(const Kutil::ShapeContent& shape);
        static Kutil::RoiPoint handlePoint(const Kutil::ShapeContent& shape, int handle);
        static int hitHandle(const Kutil::ShapeContent& shape, const Kutil::TransformChain& chain, const Kutil::CanvasTransform& transform);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_SHAPETOOL_H
