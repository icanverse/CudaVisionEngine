#ifndef KIVILCIM_UI_TOOLS_TRANSFORMTOOL_H
#define KIVILCIM_UI_TOOLS_TRANSFORMTOOL_H

#include "imgui.h"

#include "Data/WorkspaceStateData.h"
#include "Tools/TransformEdit.h"
#include "Transform/CanvasTransform.h"

#include <array>

namespace Kui {

    // Katman dönüştürme aracı (Ctrl+T). Değişiklik hemen katmana yazılır (tahribatsız); Enter bitirir, Esc araç
    // açıldığındaki dönüşüme döner.
    //   - Tutamaklar: köşe ve kenarlar ölçekler (Shift: oranı koru / bırak, Alt: ortadan).
    //   - Kutunun dışı: döndürür (Shift: 15°). İçi: taşır (Shift: tek eksen).
    //   - Bükme kipi: 4×4 ağın noktaları; köşe komşularını birlikte taşır (Alt: tek nokta), içi tutulup çekilir.
    class TransformTool {
    public:
        void update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                    bool canvasHovered, bool canvasActivated, bool canvasActive);
        void draw(ImDrawList* drawList, Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) const;

    private:
        enum class Drag { NONE, MOVE, SCALE, ROTATE, WARP_POINT, WARP_SURFACE };
        struct Hit {
            Drag drag = Drag::NONE;
            int handle = -1;       // SCALE: 0-7 (sol üstten saat yönünde), WARP_POINT: 0-15
        };

        int layerId = -1;               // başlangıç dönüşümü alınan katman
        Kdata::Transform original;      // Esc

        Drag drag = Drag::NONE;
        int dragHandle = -1;
        Kdata::Transform dragStart;
        TransformEdit::Box dragBox;
        Kutil::RoiPoint dragPoint;      // grup uzayında başlangıç
        Kutil::RoiPoint dragWarpUv;     // tutulan yüzey noktası (0-1)

        static Kutil::TransformChain parentChain(const Kdata::WorkspaceStateData& state);
        static Kutil::RoiPoint handlePoint(const TransformEdit::Box& box, int handle);
        [[nodiscard]] Hit hitTest(const Kdata::WorkspaceStateData& state, const Kdata::Transform& layerTransform,
                                  const Kutil::CanvasTransform& transform, const ImVec2& mouse) const;
        void applyDrag(Kdata::WorkspaceStateData& state, Kdata::Transform& layerTransform, const Kutil::RoiPoint& point) const;
        void finish(Kdata::WorkspaceStateData& state);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_TRANSFORMTOOL_H
