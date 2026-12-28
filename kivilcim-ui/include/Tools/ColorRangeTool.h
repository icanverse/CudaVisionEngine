#ifndef KIVILCIM_UI_TOOLS_COLORRANGETOOL_H
#define KIVILCIM_UI_TOOLS_COLORRANGETOOL_H

#include "Data/WorkspaceStateData.h"
#include "Render/ColorRanges.h"
#include "Transform/CanvasTransform.h"
#include "imgui.h"

#include <array>
#include <string>

namespace Kui {

    // Renk aralıklarını görüntüden ayarlama (Özellikler › Görüntüden sürükle). Basılan noktanın rengi hangi
    // aralıklara düşüyorsa, sağa / sola sürüklemek açık gruptaki (ton, doygunluk, parlaklık) o kaydırıcıları
    // ağırlıkları kadar değiştirir. Renk, ayarın girişinden okunur (sürüklerken kaymaz).
    class ColorRangeTool {
    public:
        // Açıkken tuvalin sol sürüklemesi bu aracındır.
        [[nodiscard]] static bool enabled(const Kdata::WorkspaceStateData& state);
        void update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, bool hovered, bool activated, bool active);
        void draw(ImDrawList* drawList) const;

        // Renk parametresini görüntüden seçme (Özellikler'deki damlalık). Açıkken true: tıklama başka araca gitmez.
        static bool pickParameter(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform, bool hovered, bool activated);

    private:
        bool dragging = false;
        ImVec2 start;
        float color[3] = {0.0f, 0.0f, 0.0f};
        std::array<float, Krender::ColorRanges::COUNT> weights{};
        std::array<float, Krender::ColorRanges::COUNT> startValues{};
        std::string label;                 // sürüklerken imlecin yanında
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_COLORRANGETOOL_H
