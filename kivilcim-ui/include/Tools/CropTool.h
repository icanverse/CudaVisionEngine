#ifndef KIVILCIM_UI_TOOLS_CROPTOOL_H
#define KIVILCIM_UI_TOOLS_CROPTOOL_H

#include "imgui.h"

#include "Data/WorkspaceStateData.h"
#include "Transform/CanvasTransform.h"

namespace Kui {

    // Tahribatsız kırpma aracı. Araç açıkken tuval görüntünün tamamını gösterir;
    // kırpma çerçevesi kenar / köşe tutamaklarıyla boyutlanır, içinden sürüklenince
    // taşınır, dışından sürüklenince yeniden çizilir. Oran kilidi Kırpma Bar'dan
    // gelir. Onay (✓ / Enter) Kdata::CropData'ya yazar, vazgeç (✕ / Esc) bırakır.
    class CropTool {
    public:
        // transform: kırpılmamış tam görüntünün dönüşümü (araç açıkken tuval bunu çizer).
        void update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                    bool canvasHovered, bool canvasActivated, bool canvasActive);

        void draw(ImDrawList* drawList, const Kutil::CanvasTransform& transform,
                  const ImVec2& canvasMin, const ImVec2& canvasMax) const;

        [[nodiscard]] bool isEditing() const { return editing; }

    private:
        // Sürükleme türü: kenar bitleri birleşebilir (köşe = iki kenar).
        static constexpr int EDGE_LEFT = 1;
        static constexpr int EDGE_TOP = 2;
        static constexpr int EDGE_RIGHT = 4;
        static constexpr int EDGE_BOTTOM = 8;
        static constexpr int DRAG_MOVE = 16;
        static constexpr int DRAG_NEW = 32;

        struct PixelRect {
            float left = 0.0f;
            float top = 0.0f;
            float right = 0.0f;
            float bottom = 0.0f;
        };

        bool editing = false;
        PixelRect rect;                 // görüntü pikseli
        int dragMode = 0;
        PixelRect dragStartRect;
        Kutil::RoiPoint dragStartPoint;

        void begin(const Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform);
        void commit(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform);
        void finish(Kdata::WorkspaceStateData& state);

        [[nodiscard]] int hitTest(const Kutil::CanvasTransform& transform, const Kutil::RoiPoint& screen) const;
        void applyDrag(const Kdata::CropToolContext& context, const Kutil::CanvasTransform& transform,
                       const Kutil::RoiPoint& imagePoint);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_CROPTOOL_H
