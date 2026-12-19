#ifndef KIVILCIM_UI_TOOLS_SELECTIONTOOL_H
#define KIVILCIM_UI_TOOLS_SELECTIONTOOL_H

#include "imgui.h"

#include "Data/WorkspaceStateData.h"
#include "Mask/SelectionShape.h"
#include "Transform/CanvasTransform.h"

#include <vector>

namespace Kui {

    // Dikdörtgen ve serbest (kement) seçim. Sürükleme normalize görüntü
    // koordinatında tutulur; bırakınca şekil Kdata::SelectionData'ya eklenir.
    //
    // Birleştirme: seçim barındaki mod; basarken Shift = ekle, Alt = çıkar,
    // Shift+Alt = kesişim (bar modunu o sürükleme için ezer). "Yeni" modda
    // sürüklemeden tıklamak seçimi kaldırır.
    class SelectionTool {
    public:
        // canvasActivated / canvasActive / canvasReleased: tuvalin sol tuş durumu bu kare.
        void update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                    bool canvasActivated, bool canvasActive, bool canvasReleased);

        // Sürüklenen şeklin önizlemesi.
        void draw(ImDrawList* drawList, const Kutil::CanvasTransform& transform) const;

        void cancel();
        [[nodiscard]] bool isDragging() const { return dragging; }

        // Şekli seçime işler: "yeni" seçimi değiştirir; seçim yokken ekleme yeni seçim
        // olur, çıkarma ve kesişim boş kalır. Manyetik kement de bunu kullanır.
        static void commitShape(Kdata::WorkspaceStateData& state, Kutil::SelectionShape shape);

        // Bar modu + basılı tuşlardan o anki birleştirme işlemi.
        [[nodiscard]] static Kutil::SelectionOperation currentOperation(const Kdata::SelectionToolContext& context);

    private:
        bool dragging = false;
        Kdata::CanvasTool draggingTool = Kdata::CanvasTool::NONE;
        Kutil::SelectionOperation operation = Kutil::SelectionOperation::REPLACE;
        Kutil::RoiPoint startPoint;                 // normalize
        Kutil::RoiPoint currentPoint;               // normalize
        std::vector<Kutil::RoiPoint> lassoPoints;   // normalize
        Kutil::RoiPoint lastLassoScreen;

        void commit(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_SELECTIONTOOL_H
