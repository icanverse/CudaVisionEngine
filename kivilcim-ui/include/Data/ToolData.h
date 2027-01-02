#pragma once

#include <string>

#include "Shape/ShapeStyle.h"
#include "Text/TextStyle.h"
#include "Transform/WarpField.h"

namespace Kdata {

    enum class CanvasTool {
        NONE,
        MOVE,
        SELECT_RECTANGLE,
        SELECT_FREE,
        CROP,
        BRUSH,
        ERASE,
        SHAPES,
        TEXT,
        COLOR_PICKER,

        // Yeni eklenen merkez panel araçları:
        SHAPE_CIRCLE,
        SHAPE_LINE,
        SHAPE_SQUARE,
        VECTOR_PATH,
        ERASER,
        TEXT_SIZE,
        TEXT_COLOR,

        SELECT_MAGNETIC,        // manyetik kement (kenarlara yapışan seçim)
        TRANSFORM,              // katman dönüştürme: ölçek, döndürme, bükme
        SELECT_WAND,            // sihirli değnek ve renk aralığı
        CLONE_STAMP,            // klonlama (rötuş katmanına)
        HEAL,                   // iyileştirme (rötuş katmanına)
        GRADIENT,               // degrade: renk geçişi katmanı; maske düzenlenirken maskeye geçiş
        LIQUIFY                 // sıvılaştırma: itme, şişirme, büzme, döndürme
    };

    enum class InstantAction {
        NONE, UNDO, REDO,
        COPY, ACTION_DELETE, // ÇAKIŞMA ÖNLENDİ: DELETE yerine ACTION_DELETE yapıldı
        ZOOM_IN, ZOOM_OUT,
        TURN_LEFT, TURN_RIGHT,
        MIRROR_HOR, MIRROR_VER,

        LAYER_ADD, LAYER_DOWN,
        LAYER_LOCK, LAYER_VIS,
        LAYER_UP, LAYER_DELETE, LAYER_DUPLICATE,
        LAYER_GROUP, LAYER_UNGROUP,
        LAYER_TO_SMART,         // piksel katmanı → akıllı nesne (Kui::SmartObjects)
        LAYER_REPLACE_CONTENT,  // akıllı nesnenin görselini değiştir (dosya penceresi)
        LAYER_ADD_ADJUSTMENT,   // boş ayar katmanı
        LAYER_RASTERIZE,        // yazı, şekil, akıllı nesne → piksel katmanı
        LAYER_MASK,             // katmanlar panelinin maske düğmesi (panel içinde işlenir)
        LAYER_ADD_TEXT,         // Kdata::TextEditData::pendingX/Y konumunda metin katmanı
        LAYER_ADD_SHAPE,        // Kdata::ShapeEditData::pending içeriğiyle şekil katmanı

        // Pano (seçim varsa yalnızca seçili alan; Kui::ClipboardPipeline işler)
        CUT, PASTE,
        COPY_TO_LAYER,          // Ctrl+J: seçimi yeni katmana kopyala
        CUT_TO_LAYER,           // Ctrl+Shift+J: seçimi yeni katmana taşı

        ACCEPT_ACTION, CANCEL_ACTION,

        // yeni
        CANVAS_TURN_LEFT,
        CANVAS_TURN_RIGHT,
        CANVAS_ZOOM_IN,
        CANVAS_ZOOM_OUT,
        MIRROR_HORIZONTAL,
        MIRROR_VERTICAL,
        CONTENT_FILL            // seçimi çevresindeki içerikle doldur (Kui::RetouchPipeline işler)
    };

    // Metin biçimi kivilcim-utility'dedir (betik ve başsız motor da kullanır).
    using TextAlignment = Kutil::TextAlignment;
    using TextStyle = Kutil::TextStyle;

    struct TextToolContext {
        TextStyle style;
        int suggestedSide = 0;          // yazı boyutunun önerildiği belgenin kısa kenarı (belge değişince yeniden önerilir)
    };

    struct BrushToolContext {
        float radius = 15.0f;
        float hardness = 0.5f;
        float color[4] = {1.0f, 0.45f, 0.0f, 1.0f};
        bool maskReveal = false;        // maske düzenlerken: true gösterir, false gizler (silgi tersini yapar)
        float maskOpacity = 1.0f;       // maske düzenlerken vuruşun gücü
    };

    struct EraseToolContext {
        float radius = 15.0f;
        float opacity = 1.0f;
    };

    using ShapeType = Kutil::ShapeType;
    using ShapeDrawMode = Kutil::ShapeDrawMode;
    using ShapeStyle = Kutil::ShapeStyle;
    using ShapeContent = Kutil::ShapeContent;

    // Yeni şeklin ayarları; bir şekil seçiliyken onun ayarlarıdır (Kui::ShapeTool eşitler).
    struct ShapeToolContext {
        ShapeType currentShape = ShapeType::SQUARE;
        ShapeStyle style;
        int suggestedSide = 0;          // kalınlığın önerildiği belgenin kısa kenarı
    };

    using GradientKind = Kutil::GradientKind;
    using GradientStyle = Kutil::GradientStyle;

    // Sıradaki degradenin ayarları; degrade katmanı seçiliyken düzenleyici katmanınkini değiştirir (Kui::GradientTool).
    struct GradientToolContext {
        GradientStyle style;
        GradientKind maskKind = GradientKind::LINEAR;
        bool maskReversed = false;      // false: başta görünür, sonda gizli
        bool maskMultiply = false;      // var olan maskeyi değiştirmez, onunla çarpılır
    };

    struct LiquifyToolContext {
        Kutil::WarpBrushMode mode = Kutil::WarpBrushMode::PUSH;
        float radius = 120.0f;          // proje pikseli
        float strength = 0.6f;
        int suggestedSide = 0;          // boyutun önerildiği belgenin kısa kenarı
    };

    struct ColorPickContext {
        int sampleSide = 1;             // okunan karenin kenarı (önizleme pikseli): 1, 3 ya da 5
    };

    struct AdjustmentContext {
        float brightness = 0.0f;
        float contrast = 1.0f;
        float temperature = 0.0f;
        float tint = 0.0f;
        float hue = 0.0f;
        float saturation = 1.0f;
        float lightness = 1.0f;
        float exposure = 0.0f;
        float gamma = 1.0f;
        float shadows = 0.0f;
        float highlights = 0.0f;
        float blur = 0.0f;
        float sharpen = 0.0f;
    };

    enum class SelectionMode { NEW, ADD, SUBTRACT, INTERSECT };

    struct SelectionToolContext {
        SelectionMode mode = SelectionMode::NEW;
        float feather = 0.0f;
    };

    // Renk okuyan araçların gördüğü görüntü.
    enum class SampleScope {
        ALL,                    // görünen her şey
        LAYER_AND_BELOW,        // seçili katman ve altındakiler (rötuşta varsayılan)
        LAYER                   // yalnızca seçili katman
    };

    struct ColorSelectContext {
        bool range = false;             // renk aralığı: örnek renkler görüntünün tamamında aranır
        float tolerance = 12.0f;        // 0-100
        bool contiguous = true;         // sihirli değnek: yalnızca tıklanan yere bağlı alan
        SampleScope scope = SampleScope::ALL;
        bool operator==(const ColorSelectContext&) const = default;
    };

    struct RetouchToolContext {
        float radius = 30.0f;
        float hardness = 0.6f;
        float opacity = 1.0f;
        SampleScope scope = SampleScope::LAYER_AND_BELOW;
        bool aligned = true;            // kaynak vuruşlar arasında fırçayla birlikte ilerler; değilse her vuruş aynı yerden başlar
        bool automaticSource = true;    // iyileştirme: kaynak çevreden bulunur (Alt+tık elle seçime geçirir)

        // Alt+tık ile seçilen kaynak ve ilk vuruşta oluşan kayma (normalize).
        bool hasSource = false;
        float sourceX = 0.0f;
        float sourceY = 0.0f;
        bool hasOffset = false;
        float offsetX = 0.0f;
        float offsetY = 0.0f;
    };

    struct ContentFillContext {
        float expand = 4.0f;            // seçim bu kadar proje pikseli büyütülür
        float colorAdaptation = 1.0f;
        int seed = 1;
    };

    struct CropToolContext {
        bool keepAspectRatio = false;
        float aspectRatioX = 1.0f;
        float aspectRatioY = 1.0f;
    };

    struct ToolData {
        CanvasTool activeCanvasTool = CanvasTool::NONE;
        std::string activeAdjustment;   // seçili ayarın kayıt defteri kimliği (boş: yok)
        bool layerStylePanel = false;   // Özellikler'de seçili katmanın stilleri açık
        bool lightEffectsPanel = false; // Özellikler'de ışık efektleri açık
        std::string activePluginPanel;  // Özellikler'de gösterilen eklenti paneli (UiItem kimliği; boş: yok)
        InstantAction lastFiredAction = InstantAction::NONE;

        TextToolContext textCtx;
        BrushToolContext brushCtx;
        EraseToolContext eraseCtx;
        ShapeToolContext shapeCtx;
        GradientToolContext gradientCtx;
        LiquifyToolContext liquifyCtx;
        ColorPickContext colorPickCtx;
        SelectionToolContext selectionCtx;
        ColorSelectContext colorSelectCtx;
        RetouchToolContext retouchCtx;
        ContentFillContext fillCtx;
        CropToolContext cropCtx;
        AdjustmentContext adjustmentCtx;   // eski (katmansız) kayıtların genel ayarları; yalnızca taşıma için okunur

        bool isAdjustmentActive() const {
            return !activeAdjustment.empty();
        }
    };

} // namespace Kdata