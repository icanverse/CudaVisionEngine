#include "../include/Data/ToolRegistry.h"
#include "Platform/Locale.h"

#include "Render/AdjustmentRegistry.h"

#include <algorithm>
#include <map>

using Kcore::tr;

namespace UIRegistry {

namespace {

// Tablo dil başına bir kez kurulur; dönen başvurular dil değişince de geçerli kalır.
template <typename Build>
const auto& perLanguage(Build build) {
    static std::map<std::string, decltype(build())> built;
    const auto found = built.find(Kcore::Locale::language());
    return found != built.end() ? found->second : built.emplace(Kcore::Locale::language(), build()).first->second;
}

} // namespace

    // Sol Araç Paneli. Şekil ve çizim araçlarının alt seçimleri (daire, silgi...)
    // sol üstteki bağlam barında yapılır.
    const std::vector<ToolUI_Info>& ToolRegistry::getCanvasTools() {
        // static anahtar kelimesi sayesinde bu liste bellekte sadece 1 kez oluşturulur.
        return perLanguage([] { return std::vector<ToolUI_Info>{
            { Kdata::CanvasTool::MOVE,             "Kaydir##Left",       tr("Kaydır (El aracı)"),            Icon::Move,                    tr("Çalışma alanında gezinmeyi sağlar.") },
            { Kdata::CanvasTool::SELECT_RECTANGLE, "KareSecim##Left",    tr("Dikdörtgen seçim"),             Icon::Select_Region_Rectangle, tr("Dikdörtgen şeklinde alan seçer.") },
            { Kdata::CanvasTool::SELECT_FREE,      "SerbestSecim##Left", tr("Serbest seçim (Kement)"),       Icon::Select_Region_Free,      tr("Tuvalde serbest biçimli alan seçer.") },
            { Kdata::CanvasTool::SELECT_MAGNETIC,  "ManyetikSecim##Left",tr("Manyetik kement"),              Icon::Lasso_Polygon,           tr("Tıkladıkça kenarlara yapışan seçim çizer. Başlangıca tıkla, çift tıkla veya Enter: kapat.") },
            { Kdata::CanvasTool::SELECT_WAND,      "Degnek##Left",       tr("Sihirli değnek ve renk aralığı"), Icon::Magic_Wand,            tr("Tıklanan yere benzeyen renkleri seçer.") },
            { Kdata::CanvasTool::CROP,             "Kirp##Left",         tr("Kırp"),                         Icon::Crop,                    tr("Tuvali seçilen alana göre kırpar.") },
            { Kdata::CanvasTool::TRANSFORM,        "Donustur##Left",     tr("Dönüştür (Ctrl+T)"),            Icon::Transform,               tr("Katmanı bozmadan ölçekler, döndürür ve büker.") },
            { Kdata::CanvasTool::BRUSH,            "Firca##Left",        tr("Fırça ve silgi"),               Icon::Brush,                   tr("Pikselleri serbestçe boyar veya siler.") },
            { Kdata::CanvasTool::HEAL,             "Rotus##Left",        tr("Rötuş: iyileştir ve klonla"),   Icon::Healing,                 tr("Lekeleri giderir, bir yeri başka yere kopyalar. Ayrı katmana yazar.") },
            { Kdata::CanvasTool::LIQUIFY,          "Sivi##Left",         tr("Sıvılaştır"),                   Icon::Liquify,                 tr("Görüntüyü iter, şişirir, büzer ve döndürür; pikselleri bozmaz.") },
            { Kdata::CanvasTool::SHAPES,           "Sekil##Left",        tr("Şekiller"),                     Icon::Square,                  tr("Sonradan düzenlenebilen daire, çizgi, dikdörtgen ve vektör yolu çizer.") },
            { Kdata::CanvasTool::GRADIENT,         "Degrade##Left",      tr("Degrade"),                      Icon::Gradient,                tr("Renk geçişi katmanı çizer; maske düzenlenirken maskeye yumuşak geçiş yazar.") },
            { Kdata::CanvasTool::COLOR_PICKER,     "Renk##Left",         tr("Renk seçici"),                  Icon::Color,                   tr("Görüntüden renk alır: fırça, şekil ve yeni metin bu rengi kullanır.") },
            { Kdata::CanvasTool::TEXT,             "Metin##Left",        tr("Metin"),                        Icon::Text,                    tr("Tuvale yazı katmanı ekler.") }
        }; });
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
            {Krender::AdjustmentIds::DEPTH_BLUR, Icon::Depth_Map},
            {Krender::AdjustmentIds::FOG, Icon::Opacity},
            {"kivilcim.renk/renk_degistir", Icon::Paint_Bucket},
            {Krender::AdjustmentIds::SPLIT_TONING, Icon::Gradient},
            {Krender::AdjustmentIds::SELECTIVE_COLOR, Icon::Color_Isolate},
            {Krender::AdjustmentIds::FOCUS_ACCENT, Icon::Burn},
        };
        static std::vector<AdjustmentUI_Info> adjustmentTools;
        static std::size_t builtFrom = 0;
        static std::string builtLanguage;

        // Kayıt defteri yalnızca açılışta büyür; boyut ya da dil değişince liste yeniden kurulur.
        const std::vector<const Krender::AdjustmentDefinition*> definitions = Krender::AdjustmentRegistry::all();
        if (definitions.size() != builtFrom || builtLanguage != Kcore::Locale::language()) {
            adjustmentTools.clear();
            for (const Krender::AdjustmentDefinition* definition : definitions) {
                const auto icon = builtinIcons.find(definition->id);
                AdjustmentUI_Info info;
                info.id = definition->id;
                info.name = "##QuickRight_" + definition->id;
                info.tooltip = definition->displayName();
                info.icon = icon != builtinIcons.end() ? icon->second : Icon::Adjustment;
                info.info = definition->description();
                // Renk paketi programın parçasıdır: yerleşiklerle birlikte listelenir.
                info.fromPlugin = !definition->isBuiltin() && definition->pluginId != Krender::AdjustmentIds::COLOR_PLUGIN;
                info.iconFile = definition->iconFile;
                adjustmentTools.push_back(std::move(info));
            }
            std::stable_partition(adjustmentTools.begin(), adjustmentTools.end(), [](const AdjustmentUI_Info& info) { return !info.fromPlugin; });
            builtFrom = definitions.size();
            builtLanguage = Kcore::Locale::language();
        }
        return adjustmentTools;
    }

    // Üst Araç Paneli - Baz Bar
    const std::vector<InstantActionUI_Info>& ToolRegistry::getBaseTools() {
        return perLanguage([] { return std::vector<InstantActionUI_Info>{
            { Kdata::InstantAction::UNDO,              "GeriAl##Base",      tr("Geri al (Ctrl+Z)"),     Icon::Undo,              tr("İşlem geçmişinde bir adım geriye gider.") },
            { Kdata::InstantAction::REDO,              "Yinele##Base",      tr("Yinele (Ctrl+Y)"),      Icon::Redo,              tr("İşlem geçmişinde bir adım ileri gider.") },
            { Kdata::InstantAction::CANVAS_TURN_LEFT,  "SolaDondur##Base",  tr("90° sola döndür"),      Icon::Turn_Left,         tr("Tuvali saat yönünün tersine çevirir.") },
            { Kdata::InstantAction::CANVAS_TURN_RIGHT, "SagaDondur##Base",  tr("90° sağa döndür"),      Icon::Turn_Right,        tr("Tuvali saat yönünde çevirir.") },
            { Kdata::InstantAction::CANVAS_ZOOM_IN,    "Yakinlas##Base",    tr("Yakınlaştır (+)"),      Icon::Zoom_In,           tr("Çalışma alanına yaklaşır.") },
            { Kdata::InstantAction::CANVAS_ZOOM_OUT,   "Uzaklas##Base",     tr("Uzaklaştır (-)"),       Icon::Zoom_Out,          tr("Çalışma alanından uzaklaşır.") },
            { Kdata::InstantAction::MIRROR_HORIZONTAL, "YatayAyna##Base",   tr("Yatay aynala"),         Icon::Mirror_Horizontal, tr("Görüntüyü yatay eksende çevirir.") },
            { Kdata::InstantAction::MIRROR_VERTICAL,   "DikeyAyna##Base",   tr("Dikey aynala"),         Icon::Mirror_Vertical,   tr("Görüntüyü dikey eksende çevirir.") }
        }; });
    }

    // Üst Araç Paneli - Şekil Bar
    const std::vector<ShapeUI_Info>& ToolRegistry::getShapeTools() {
        return perLanguage([] { return std::vector<ShapeUI_Info>{
            { Kdata::ShapeType::CIRCLE, "Daire##Shape",      tr("Daire"),       Icon::Circle },
            { Kdata::ShapeType::LINE,   "Cizgi##Shape",      tr("Çizgi"),       Icon::Line },
            { Kdata::ShapeType::SQUARE, "Dikdortgen##Shape", tr("Dikdörtgen"),  Icon::Square },
            { Kdata::ShapeType::VECTOR, "Vektor##Shape",     tr("Vektör yolu"), Icon::Vector }
        }; });
    }

    // Üst Araç Paneli - Seçim Bar
    const std::vector<SelectionModeUI_Info>& ToolRegistry::getSelectionModes() {
        return perLanguage([] { return std::vector<SelectionModeUI_Info>{
            { Kdata::SelectionMode::NEW,       "SecimYeni##Selection",     tr("Yeni seçim"),          Icon::Select_New },
            { Kdata::SelectionMode::ADD,       "SecimEkle##Selection",     tr("Seçime ekle"),         Icon::Select_Add },
            { Kdata::SelectionMode::SUBTRACT,  "SecimCikar##Selection",    tr("Seçimden çıkar"),      Icon::Select_Subtract },
            { Kdata::SelectionMode::INTERSECT, "SecimKesisim##Selection",  tr("Seçimle kesiştir"),    Icon::Select_Intersect }
        }; });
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
