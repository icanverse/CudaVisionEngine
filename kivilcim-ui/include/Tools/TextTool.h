#ifndef KIVILCIM_UI_TOOLS_TEXTTOOL_H
#define KIVILCIM_UI_TOOLS_TEXTTOOL_H

#include "imgui.h"

#include "Data/WorkspaceStateData.h"
#include "Transform/CanvasTransform.h"

namespace Kui {

    // Metin aracı.
    // - Boş yere tıklamak o noktada nokta metni açar (imleçte yazının boyunda bir
    //   önizleme çizgisi görünür); sürüklemek kutu metni çizer (satırlar sarılır).
    // - Var olan metne tıklamak onu düzenler, sürüklemek taşır.
    // - Düzenlenen metnin çevresinde tutamaklar: sol / sağ kenar kutu genişliğini
    //   değiştirir (nokta metni kutuya dönüşür), köşeler yazı boyutunu karşı köşe
    //   sabit kalacak şekilde orantılı ölçekler.
    // Yazı alanı metnin yanında açılır; Metin Bar / Özellikler düzenlenen katmana
    // uygulanır. Esc / "Bitti" bitirir; düzenlerken boş yere tıklamak bitirip
    // orada yeni metin açar. Boş kalan metin katmanı silinir.
    class TextTool {
    public:
        void update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                    bool canvasHovered, bool canvasActivated, bool canvasActive, bool canvasReleased);

        // Metin kutuları (tuval çizim listesine).
        void draw(ImDrawList* drawList, const Kdata::WorkspaceStateData& state,
                  const Kutil::CanvasTransform& transform) const;

        // Yazı alanı (ImGui öğesi; tuvalin kırpma bölgesi dışında çağrılır).
        void drawEditor(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                        const ImVec2& canvasMin, const ImVec2& canvasMax);

    private:
        static constexpr int BUFFER_SIZE = 4096;

        char buffer[BUFFER_SIZE] = {};
        int bufferLayerId = -1;          // buffer bu katmanın metnini tutuyor
        enum class DragMode { NONE, MOVE, CREATE_BOX, RESIZE_LEFT, RESIZE_RIGHT, SCALE };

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

        static Kdata::Layer* findLayer(Kdata::WorkspaceStateData& state, int layerId);
        static int hitTest(const Kdata::WorkspaceStateData& state, const Kutil::RoiPoint& normalized);
        static Kutil::RoiPoint handlePoint(const Kdata::TextContent& text, int handle);
        static int hitHandle(const Kdata::TextContent& text, const Kutil::TransformChain& chain, const Kutil::CanvasTransform& transform, const ImVec2& mouse);
        static ImGuiMouseCursor handleCursor(const Kdata::TextContent& text, const Kutil::TransformChain& chain,
                                              const Kutil::CanvasTransform& transform, int handle);
        void applyDrag(Kdata::WorkspaceStateData& state, Kdata::Layer& layer, const Kutil::RoiPoint& point,
                       const Kutil::CanvasTransform& transform);
        void beginEdit(Kdata::WorkspaceStateData& state, int layerId);
        void finish(Kdata::WorkspaceStateData& state);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_TEXTTOOL_H
