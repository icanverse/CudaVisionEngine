#ifndef KIVILCIM_UI_TOOLS_MAGNETICLASSOTOOL_H
#define KIVILCIM_UI_TOOLS_MAGNETICLASSOTOOL_H

#include "imgui.h"

#include "Data/WorkspaceStateData.h"
#include "Transform/CanvasTransform.h"

namespace Kui {

    // Manyetik kementin tuval girdisi ve çizimi. Tıklama çapa koyar; imleçle
    // kenara yapışan önizleme Kui::MagneticLassoPipeline'dan gelir. Başlangıç
    // çapasına tıklamak, çift tık veya Enter kapatır; Backspace son çapayı siler,
    // Esc vazgeçer. Birleştirme işlemi ilk tıklamadaki tuşlardan / bar modundan alınır.
    class MagneticLassoTool {
    public:
        void update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                    bool canvasHovered, bool canvasActivated);
        void draw(ImDrawList* drawList, const Kdata::WorkspaceStateData& state,
                  const Kutil::CanvasTransform& transform) const;

    private:
        static bool nearStart(const Kdata::MagneticLassoData& lasso, const Kutil::CanvasTransform& transform,
                              const ImVec2& mouse);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_MAGNETICLASSOTOOL_H
