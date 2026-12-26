#include "../include/Data/ToolRegistry.h"

#include "Render/AdjustmentRegistry.h"

#include <algorithm>
#include <map>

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
            { Kdata::CanvasTool::SELECT_WAND,      "Degnek##Left",       "Sihirli değnek ve renk aralığı", Icon::Magic_Wand,            "Tıklanan yere benzeyen renkleri seçer." },
            { Kdata::CanvasTool::CROP,             "Kirp##Left",         "Kırp",                         Icon::Crop,                    "Tuvali seçilen alana göre kırpar." },
            { Kdata::CanvasTool::TRANSFORM,        "Donustur##Left",     "Dönüştür (Ctrl+T)",            Icon::Transform,               "Katmanı bozmadan ölçekler, döndürür ve büker." },
            { Kdata::CanvasTool::BRUSH,            "Firca##Left",        "Fırça ve silgi",               Icon::Brush,                   "Pikselleri serbestçe boyar veya siler." },
            { Kdata::CanvasTool::HEAL,             "Rotus##Left",        "Rötuş: iyileştir ve klonla",   Icon::Healing,                 "Lekeleri giderir, bir yeri başka yere kopyalar. Ayrı katmana yazar." },
            { Kdata::CanvasTool::SHAPES,           "Sekil##Left",        "Şekiller",                     Icon::Square,                  "Sonradan düzenlenebilen daire, çizgi, dikdörtgen ve vektör yolu çizer." },
            { Kdata::CanvasTool::COLOR_PICKER,     "Renk##Left",         "Renk seçici",                  Icon::Color,                   "Görüntüden renk alır: fırça, şekil ve yeni metin bu rengi kullanır." },
            { Kdata::CanvasTool::TEXT,             "Metin##Left",        "Metin",                        Icon::Text,                    "Tuvale yazı katmanı ekler." }
        };

        return canvasTools;
    }

    // Sağ Araç Paneli: ayar kayıt defterinden üretilir (sıra: yerleşikler, sonra eklentiler).
    // Yerleşiklerin ikonu atlastan; eklenti ayarları paketin ikonunu (AYAR içindeki IKON, yoksa
    // eklentinin IKON'u), o da yoksa varsayılan ayar ikonunu kullanır.
    const std::vector<AdjustmentUI_Info>& ToolRegistry::getAdjustmentTools() {
        static const std::map<std::string, Icon> builtinIcons = {
            {Krender::AdjustmentIds::BRIGHTNESS_CONTRAST, Icon::Contrast},
            {Krender::AdjustmentIds::COLOR_BALANCE, Icon::Temperature},
            {Krender::AdjustmentIds::HUE_SATURATION, Icon::Hue_Saturation},
            {Krender::AdjustmentIds::EXPOSURE_GAMMA, Icon::Exposure},
            {Krender::AdjustmentIds::SHADOWS_HIGHLIGHTS, Icon::Shadows_Highlights},
            {Krender::AdjustmentIds::BLUR_SHARPEN, Icon::Blur},
            {Krender::AdjustmentIds::LEVELS, Icon::Levels},
            {Krender::AdjustmentIds::CURVES, Icon::Curves},
            {Krender::AdjustmentIds::HUE_CURVES, Icon::Color_Replace},
            {Krender::AdjustmentIds::COLOR_RANGES, Icon::Swatches},
            {Krender::AdjustmentIds::LUT, Icon::Lut_3D},
        };
        static std::vector<AdjustmentUI_Info> adjustmentTools;
        static std::size_t builtFrom = 0;

        // Kayıt defteri yalnızca açılışta büyür; boyut değişince liste yeniden kurulur.
        const std::vector<const Krender::AdjustmentDefinition*> definitions = Krender::AdjustmentRegistry::all();
        if (definitions.size() != builtFrom) {
            adjustmentTools.clear();
            for (const Krender::AdjustmentDefinition* definition : definitions) {
                const auto icon = builtinIcons.find(definition->id);
                AdjustmentUI_Info info;
                info.id = definition->id;
                info.name = "##QuickRight_" + definition->id;
                info.tooltip = definition->nameTr;
                info.icon = icon != builtinIcons.end() ? icon->second : Icon::Adjustment;
                info.info = definition->descriptionTr;
                // Renk paketi programın parçasıdır: yerleşiklerle birlikte listelenir.
                info.fromPlugin = !definition->isBuiltin() && definition->pluginId != Krender::AdjustmentIds::COLOR_PLUGIN;
                info.iconFile = definition->iconFile;
                adjustmentTools.push_back(std::move(info));
            }
            std::stable_partition(adjustmentTools.begin(), adjustmentTools.end(), [](const AdjustmentUI_Info& info) { return !info.fromPlugin; });
            builtFrom = definitions.size();
        }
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

    const AdjustmentUI_Info* ToolRegistry::findAdjustmentTool(const std::string& id) {
        for (const AdjustmentUI_Info& tool : getAdjustmentTools()) {
            if (tool.id == id) return &tool;
        }
        return nullptr;
    }

}
