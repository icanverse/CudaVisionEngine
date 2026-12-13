#include "../include/Data/ToolRegistry.h"

namespace UIRegistry {

    // Sol Araç Paneli. Şekil ve çizim araçlarının alt seçimleri (daire, silgi...)
    // sol üstteki bağlam barında yapılır.
    const std::vector<ToolUI_Info>& ToolRegistry::getCanvasTools() {
        // static anahtar kelimesi sayesinde bu liste bellekte sadece 1 kez oluşturulur.
        static const std::vector<ToolUI_Info> canvasTools = {
            { Kdata::CanvasTool::MOVE,             "Kaydir##Left",       "Kaydır (El aracı)",            Icon::Move,                    "Çalışma alanında gezinmeyi sağlar." },
            { Kdata::CanvasTool::SELECT_RECTANGLE, "KareSecim##Left",    "Dikdörtgen seçim",             Icon::Select_Region_Rectangle, "Dikdörtgen şeklinde alan seçer." },
            { Kdata::CanvasTool::SELECT_FREE,      "SerbestSecim##Left", "Serbest seçim (Kement)",       Icon::Select_Region_Free,      "Tuvalde serbest biçimli alan seçer." },
            { Kdata::CanvasTool::SELECT_MAGNETIC,  "ManyetikSecim##Left","Manyetik kement",              Icon::Lasso_Polygon,           "Tıkladıkça kenarlara yapışan seçim çizer. Başlangıca tıkla, çift tıkla veya Enter: kapat." },
            { Kdata::CanvasTool::CROP,             "Kirp##Left",         "Kırp",                         Icon::Crop,                    "Tuvali seçilen alana göre kırpar." },
            { Kdata::CanvasTool::BRUSH,            "Firca##Left",        "Fırça ve silgi",               Icon::Brush,                   "Pikselleri serbestçe boyar veya siler." },
            { Kdata::CanvasTool::SHAPES,           "Sekil##Left",        "Şekiller",                     Icon::Square,                  "Daire, çizgi, dikdörtgen ve vektör yolu çizer." },
            { Kdata::CanvasTool::COLOR_PICKER,     "Renk##Left",         "Renk seçici",                  Icon::Color,                   "Fırça ve şekil rengini belirler." },
            { Kdata::CanvasTool::TEXT,             "Metin##Left",        "Metin",                        Icon::Text,                    "Tuvale yazı katmanı ekler." }
        };

        return canvasTools;
    }

    // Sağ Araç Paneli
    const std::vector<AdjustmentUI_Info>& ToolRegistry::getAdjustmentTools() {
        static const std::vector<AdjustmentUI_Info> adjustmentTools = {
            { Kdata::AdjustmentTool::BRIGHTNESS_CONTRAST, "Kontrast##QuickRight",   "Parlaklık / Kontrast", Icon::Contrast,           "Görüntünün parlaklığını ve kontrastını ayarlar." },
            { Kdata::AdjustmentTool::COLOR_BALANCE,       "Sicaklik##QuickRight",   "Sıcaklık / Ton",       Icon::Temperature,        "Renk sıcaklığını ve yeşil-macenta tonunu ayarlar." },
            { Kdata::AdjustmentTool::HUE_SATURATION,      "TonDoygun##QuickRight",  "Ton / Doygunluk",      Icon::Hue_Saturation,     "Renk tonunu, doygunluğu ve açıklığı ayarlar." },
            { Kdata::AdjustmentTool::EXPOSURE_GAMMA,      "Pozlama##QuickRight",    "Pozlama / Gama",       Icon::Exposure,           "Pozlamayı ve gama eğrisini ayarlar." },
            { Kdata::AdjustmentTool::SHADOWS_HIGHLIGHTS,  "GolgeIsik##QuickRight",  "Gölgeler / Işıklar",   Icon::Shadows_Highlights, "Koyu ve açık bölgeleri ayrı ayrı ayarlar." },
            { Kdata::AdjustmentTool::BLUR_SHARPEN,        "Bulaniklik##QuickRight", "Bulanıklık / Netlik",  Icon::Blur,               "Görüntüyü yumuşatır veya keskinleştirir." }
        };
        return adjustmentTools;
    }

    // Üst Araç Paneli - Baz Bar
    const std::vector<InstantActionUI_Info>& ToolRegistry::getBaseTools() {
        static const std::vector<InstantActionUI_Info> baseTools = {
            { Kdata::InstantAction::UNDO,              "GeriAl##Base",      "Geri al (Ctrl+Z)",     Icon::Undo,              "İşlem geçmişinde bir adım geriye gider." },
            { Kdata::InstantAction::REDO,              "Yinele##Base",      "Yinele (Ctrl+Y)",      Icon::Redo,              "İşlem geçmişinde bir adım ileri gider." },
            { Kdata::InstantAction::CANVAS_TURN_LEFT,  "SolaDondur##Base",  "90° sola döndür",      Icon::Turn_Left,         "Tuvali saat yönünün tersine çevirir." },
            { Kdata::InstantAction::CANVAS_TURN_RIGHT, "SagaDondur##Base",  "90° sağa döndür",      Icon::Turn_Right,        "Tuvali saat yönünde çevirir." },
            { Kdata::InstantAction::CANVAS_ZOOM_IN,    "Yakinlas##Base",    "Yakınlaştır (+)",      Icon::Zoom_In,           "Çalışma alanına yaklaşır." },
            { Kdata::InstantAction::CANVAS_ZOOM_OUT,   "Uzaklas##Base",     "Uzaklaştır (-)",       Icon::Zoom_Out,          "Çalışma alanından uzaklaşır." },
            { Kdata::InstantAction::MIRROR_HORIZONTAL, "YatayAyna##Base",   "Yatay aynala",         Icon::Mirror_Horizontal, "Görüntüyü yatay eksende çevirir." },
            { Kdata::InstantAction::MIRROR_VERTICAL,   "DikeyAyna##Base",   "Dikey aynala",         Icon::Mirror_Vertical,   "Görüntüyü dikey eksende çevirir." }
        };
        return baseTools;
    }

    // Üst Araç Paneli - Şekil Bar
    const std::vector<ShapeUI_Info>& ToolRegistry::getShapeTools() {
        static const std::vector<ShapeUI_Info> shapeTools = {
            { Kdata::ShapeType::CIRCLE, "Daire##Shape",      "Daire",       Icon::Circle },
            { Kdata::ShapeType::LINE,   "Cizgi##Shape",      "Çizgi",       Icon::Line },
            { Kdata::ShapeType::SQUARE, "Dikdortgen##Shape", "Dikdörtgen",  Icon::Square },
            { Kdata::ShapeType::VECTOR, "Vektor##Shape",     "Vektör yolu", Icon::Vector }
        };
        return shapeTools;
    }

    // Üst Araç Paneli - Seçim Bar
    const std::vector<SelectionModeUI_Info>& ToolRegistry::getSelectionModes() {
        static const std::vector<SelectionModeUI_Info> selectionModes = {
            { Kdata::SelectionMode::NEW,       "SecimYeni##Selection",     "Yeni seçim",          Icon::Select_New },
            { Kdata::SelectionMode::ADD,       "SecimEkle##Selection",     "Seçime ekle",         Icon::Select_Add },
            { Kdata::SelectionMode::SUBTRACT,  "SecimCikar##Selection",    "Seçimden çıkar",      Icon::Select_Subtract },
            { Kdata::SelectionMode::INTERSECT, "SecimKesisim##Selection",  "Seçimle kesiştir",    Icon::Select_Intersect }
        };
        return selectionModes;
    }

    const ToolUI_Info* ToolRegistry::findCanvasTool(Kdata::CanvasTool id) {
        for (const ToolUI_Info& tool : getCanvasTools()) {
            if (tool.id == id) return &tool;
        }
        return nullptr;
    }

    const AdjustmentUI_Info* ToolRegistry::findAdjustmentTool(Kdata::AdjustmentTool id) {
        for (const AdjustmentUI_Info& tool : getAdjustmentTools()) {
            if (tool.id == id) return &tool;
        }
        return nullptr;
    }

}
