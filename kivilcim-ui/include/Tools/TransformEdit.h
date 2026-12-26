#ifndef KIVILCIM_UI_TOOLS_TRANSFORMEDIT_H
#define KIVILCIM_UI_TOOLS_TRANSFORMEDIT_H

#include "Data/WorkspaceStateData.h"

namespace Kui {

    // Seçili katmanın dönüşümünü değiştiren ortak işlemler: tuval aracı, Dönüştürme Bar ve Özellikler paneli
    // aynı kuralları kullanır. Kutu ölçümü state.transformEdit'ten gelir (TransformPipeline).
    class TransformEdit {
    public:
        struct Box {
            float left = 0.0f;
            float top = 0.0f;
            float right = 1.0f;
            float bottom = 1.0f;
            [[nodiscard]] float width() const { return right - left; }
            [[nodiscard]] float height() const { return bottom - top; }
            [[nodiscard]] Kutil::RoiPoint center() const { return {(left + right) * 0.5f, (top + bottom) * 0.5f}; }
        };

        // Dönüştürülebilir seçili katman; yoksa (arka plan, kilitli, ışık, boş...) nullptr.
        static Kdata::Layer* target(Kdata::WorkspaceStateData& state);
        // target() nullptr iken nedeni (araçta ve panelde gösterilir).
        static const char* unavailableReason(const Kdata::WorkspaceStateData& state);

        static float aspect(const Kdata::WorkspaceStateData& state);
        // İçeriğin kutusu: ham ve bükmeden sonraki hali (ikisi de katman uzayında).
        static Box contentBox(const Kdata::WorkspaceStateData& state);
        static Box shapeBox(const Kdata::WorkspaceStateData& state, const Kdata::Transform& transform);

        // Yalnızca ölçek, döndürme ve kaydırma (bükmesiz) ile normalize nokta; tersi.
        static Kutil::RoiPoint affineMap(const Kdata::Transform& transform, const Kutil::RoiPoint& point, float aspect);
        static Kutil::RoiPoint affineUnmap(const Kdata::Transform& transform, const Kutil::RoiPoint& point, float aspect);

        // Ölçek ya da döndürme henüz yoksa dayanağı içeriğin ortasına alır (görüntü değişmez).
        static void centerPivot(const Kdata::WorkspaceStateData& state, Kdata::Transform& transform);
        // Ölçek ve döndürmeyi değiştirir; local noktası tuvalde yerinde kalır.
        static void setAround(Kdata::Transform& transform, const Kutil::RoiPoint& local, float scaleX, float scaleY,
                              float rotation, float aspect);

        static void flip(Kdata::WorkspaceStateData& state, bool horizontal);
        static void rotateBy(Kdata::WorkspaceStateData& state, float degrees);
        static void reset(Kdata::WorkspaceStateData& state);
        // Bükme ağını içeriğin kutusuna kurar (zaten varsa dokunmaz); açar.
        static void ensureWarp(const Kdata::WorkspaceStateData& state, Kdata::Transform& transform);
        static void applyWarpPreset(Kdata::WorkspaceStateData& state, int preset, float amount);
        static void removeWarp(Kdata::WorkspaceStateData& state);

        struct PresetInfo { const char* name; Kutil::WarpPreset preset; };
        static constexpr int PRESET_COUNT = 7;
        static const PresetInfo& preset(int index);

    private:
        static bool isAffineIdentity(const Kdata::Transform& transform);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_TRANSFORMEDIT_H
