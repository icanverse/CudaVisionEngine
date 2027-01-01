#pragma once

#include "imgui.h"

#include "Tools/ColorRangeTool.h"
#include "Tools/CropTool.h"
#include "Tools/MagneticLassoTool.h"
#include "Tools/SelectionTool.h"
#include "Tools/GradientTool.h"
#include "Tools/ShapeTool.h"
#include "Tools/TextTool.h"
#include "Tools/TransformTool.h"
#include "Transform/CanvasTransform.h"

#include "Data/ToolData.h"

namespace Kdata {
    struct WorkspaceStateData;
}

// Çalışma alanının tuvali: kenarsız, çalışma alanının tamamını kaplar; görüntü
// araç kutularının bıraktığı serbest alana sığdırılır. Görüntüyü Kutil::CanvasTransform ile çizer
// (yakınlaştırma, kaydırma, 90° döndürme, aynalama, kırpma) ve tuval
// araçlarına (seçim, kırpma) girdiyi dağıtır.
class CanvasPanel {
public:
    CanvasPanel();
    ~CanvasPanel();

    CanvasPanel(const CanvasPanel&) = delete;
    CanvasPanel& operator=(const CanvasPanel&) = delete;
    CanvasPanel(CanvasPanel&&) = delete;
    CanvasPanel& operator=(CanvasPanel&&) = delete;

    // Render artık doğrudan "State" (Veri) ve motorun birleştirdiği nihai dokuyu alıyor
    void render(
        Kdata::WorkspaceStateData* state,
        unsigned int compositeTextureId, // Motorun katmanları birleştirip ürettiği son doku
        float displayWidth,
        float displayHeight,
        float leftInset,
        float rightInset,
        float topInset,
        float bottomInset
    );

    // Etkin aracın ipucu (alttaki barda gösterilir).
    static const char* hintFor(Kdata::CanvasTool tool);

private:
    Kui::SelectionTool selectionTool;
    Kui::CropTool cropTool;
    Kui::TransformTool transformTool;
    Kui::TextTool textTool;
    Kui::ShapeTool shapeTool;
    Kui::GradientTool gradientTool;
    Kui::MagneticLassoTool magneticTool;
    Kui::ColorRangeTool rangeTool;

    // Taşıma: seçim varken sürüklemek seçili pikselleri taşır (Kdata::MoveInput).
    bool movingPixels = false;
    ImVec2 moveStartPoint;
    void handleMoveInput(Kdata::WorkspaceStateData* state, const Kutil::CanvasTransform& transform,
                         bool activated, bool active, bool released);

    // Fırça / silgi: tuval yalnızca noktaları Kdata::CanvasStroke'a yazar.
    bool painting = false;
    ImVec2 lastPaintPoint;
    void handlePaintInput(Kdata::WorkspaceStateData* state, const Kutil::CanvasTransform& transform,
                          bool activated, bool active, bool released);
    void drawBrushCursor(ImDrawList* drawList, const Kdata::WorkspaceStateData* state,
                         const Kutil::CanvasTransform& transform) const;
    // Renk seçici (ya da fırçada Alt): imlecin altındaki rengi okutur.
    bool pickingColor = false;
    void handleColorPick(Kdata::WorkspaceStateData* state, const Kutil::CanvasTransform& transform, bool hovered,
                         bool activated, bool active);
    static void drawColorPick(ImDrawList* drawList, const Kdata::WorkspaceStateData& state);
    static void pickColor(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform);

    // Baz Bar'ın görünüm eylemleri (döndür, yakınlaştır, aynala).
    static void handleViewActions(Kdata::WorkspaceStateData* state);

    static Kutil::CanvasTransform makeTransform(const Kdata::WorkspaceStateData* state,
                                                const ImVec2& canvasMin, const ImVec2& canvasSize,
                                                bool showFullImage);

    static void drawTexture(ImDrawList* drawList, unsigned int textureId, const Kutil::CanvasTransform& transform);

    static void drawStatus(ImDrawList* drawList, const Kdata::WorkspaceStateData* state,
                           const ImVec2& fitMin, const ImVec2& fitMax);

    void drawGrid(ImDrawList* drawList, const ImVec2& min, const ImVec2& max,
                  const ImVec2& fitMin, const ImVec2& fitMax, float panX, float panY) const;
};
