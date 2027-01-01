#ifndef KIVILCIM_UI_TOOLS_GRADIENTTOOL_H
#define KIVILCIM_UI_TOOLS_GRADIENTTOOL_H

#include "Data/WorkspaceStateData.h"
#include "Transform/CanvasTransform.h"
#include "imgui.h"

namespace Kui {

    // Degrade aracı. Sürüklenen çizgi geçişin başını ve sonunu verir (Shift: 45°).
    // - Degrade katmanı seçiliyken onu değiştirir: uçları ve çizgisi sürüklenir, boş yerden sürüklemek yeniden kurar.
    //   Seçili değilken (ya da "Yeni katman" denince) yeni katman açar.
    // - Maske düzenlenirken geçiş maskeye yazılır; katman açılmaz.
    class GradientTool {
    public:
        void update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                    bool hovered, bool activated, bool active, bool released);
        void draw(ImDrawList* drawList, const Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) const;

        // Maskeye mi yazar?
        [[nodiscard]] static bool paintsMask(const Kdata::WorkspaceStateData& state);
        // Seçili degrade katmanı; yoksa nullptr.
        static Kdata::Layer* selected(Kdata::WorkspaceStateData& state);
        // Düzenlenen ayarlar: seçili katmanınki, yoksa sıradaki degradeninki.
        static Kdata::GradientStyle& style(Kdata::WorkspaceStateData& state);
        // Düzenleyici bir şeyi değiştirdi: sıradaki degrade de böyle başlar, geri alma adımı pikselleri bekler.
        static void changed(Kdata::WorkspaceStateData& state);

    private:
        enum class Drag { NONE, CREATE, START, END, LINE };

        Drag drag = Drag::NONE;
        bool moved = false;
        ImVec2 pressed;
        Kutil::RoiPoint from;           // sürüklemenin başı (tuval uzayı)
        Kutil::RoiPoint origin[2];      // sürükleme başında katmanın uçları
        Kutil::RoiPoint line[2];        // CREATE ve maske: çizilen geçiş

        [[nodiscard]] static int hitHandle(const Kdata::Layer& layer, const Kutil::CanvasTransform& transform, const ImVec2& mouse);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_GRADIENTTOOL_H
