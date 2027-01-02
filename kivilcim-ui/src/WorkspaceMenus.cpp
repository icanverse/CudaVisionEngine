#include "WorkspaceMenus.h"

#include "Data/ToolRegistry.h"
#include "Layers/LayerStylePanel.h"
#include "Layers/MaskMenu.h"
#include "Processing/LightEffects.h"
#include "Layers/MenuCommands.h"
#include "Layers/PageStrip.h"
#include "Platform/Locale.h"
#include "Plugin/ContentRegistry.h"
#include "Plugins/PluginUi.h"
#include "PreferencesPanel.h"
#include "Dialogs/MergeDialog.h"
#include "Dialogs/SubjectDialog.h"
#include "Presentation/PageMotionPlayer.h"
#include "Presentation/PresentationFeature.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "Processing/SmartObjects.h"
#include "Theme/SircaTheme.h"
#include "imgui.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

using Kcore::tr;

namespace Kui::WorkspaceMenus {

namespace {

using Action = Kdata::InstantAction;

// Filtreler menüsünün alt menüleri. Burada geçmeyen ayarlar (kullanıcının eklentileri) Eklentiler alt menüsündedir.
struct FilterGroup {
    const char* label;
    std::vector<std::string> ids;
};

const std::vector<FilterGroup>& filterGroups() {
    namespace Ids = Krender::AdjustmentIds;
    static const std::vector<FilterGroup> groups = {
        {"Işık", {Ids::BRIGHTNESS_CONTRAST, Ids::EXPOSURE_GAMMA, Ids::SHADOWS_HIGHLIGHTS, Ids::LEVELS, Ids::CURVES}},
        {"Renk", {Ids::COLOR_BALANCE, Ids::HUE_SATURATION, Ids::HUE_CURVES, Ids::COLOR_RANGES,
                  "kivilcim.renk/renk_degistir", Ids::SELECTIVE_COLOR, Ids::SPLIT_TONING, Ids::LUT}},
        {"Netlik ve gürültü", {Ids::BLUR_SHARPEN, Ids::DENOISE}},
        {"Derinlik", {Ids::DEPTH_BLUR, Ids::FOG}},
        {"Lens ve geometri", {Ids::PERSPECTIVE, Ids::DISTORTION, Ids::LENS_PROFILE}},
        {"Film ve efekt", {"kivilcim.film/film_greni", "kivilcim.film/vinyet", Ids::FOCUS_ACCENT, "kivilcim.efekt/kabartma"}},
    };
    return groups;
}

bool grouped(const std::string& id) {
    return std::any_of(filterGroups().begin(), filterGroups().end(), [&](const FilterGroup& group) {
        return std::find(group.ids.begin(), group.ids.end(), id) != group.ids.end();
    });
}

void adjustmentItem(Kdata::WorkspaceStateData& state, const UIRegistry::AdjustmentUI_Info& tool, bool enabled = true) {
    const std::string label = tool.tooltip + "##Filter_" + tool.id;
    if (Menu::item(label.c_str(), nullptr, false, enabled)) LayerAdjustments::selectOrAdd(state, tool.id);
    if (!tool.info.empty()) Menu::tooltip("%s", tool.info.c_str());
}

void actionItem(Kdata::WorkspaceStateData& state, const char* label, const char* shortcut, Action action, bool enabled = true) {
    if (Menu::item(label, shortcut, false, enabled)) state.tools.lastFiredAction = action;
}

void openPluginsTab(Kdata::WorkspaceStateData& state) {
    Kivilcim::UI::PreferencesPanel::requestTab(Kivilcim::UI::PreferencesPanel::PLUGINS_TAB);
    state.showPreferences = true;
}

// Eklentilerin bu menüye kattıkları tek alt menüde toplanır.
void pluginMenu(Kplugin::MenuSlot slot) {
    if (!PluginUi::hasMenuItems(slot)) return;
    Menu::separator();
    if (Menu::begin(tr("Eklentiler"))) {
        PluginUi::menuItems(slot, true);
        Menu::end();
    }
}

void presentationMenu(Kdata::WorkspaceStateData& state) {
    Kdata::PagesData& pages = state.pages;
    if (!pages.presentation) {
        if (Menu::item(tr("Sunuma çevir"))) {
            pages.presentation = true;
            pages.stripOpen = true;
            pages.structureModified = true;
        }
        Menu::tooltip(tr("Sayfa şeridi ve sayfa araçları açılır; sayfa ekleyebilir, sunum olarak dışa aktarabilirsiniz."));
        return;
    }
    if (PresentationFeature::available()) {
        if (Menu::item(tr("Gösterimi başlat"), "F5")) {
            pages.showRequested = true;
            pages.showFromCurrent = false;
        }
        if (Menu::begin(tr("Hareketli fotoğraf"))) {
            PageMotionPlayer::menuItems(state, pages.activeIndex);
            Menu::end();
        }
        Menu::tooltip(tr("Bu sayfanın fotoğrafı gösterimde kamera oynuyormuş gibi canlanır."));
        if (Menu::item(tr("Sunum ayarları..."))) pages.settingsOpen = true;
        Menu::tooltip(tr("Slayt boyutu, arka plan müziği, sayfa sesleri, otomatik geçiş."));
    } else {
        if (Menu::item(tr("Sunum araçlarını ekle..."))) PresentationFeature::openPluginPage(state);
        Menu::tooltip(tr("Tam ekran gösterim, müzik, sayfa sesleri ve geçişler Sunum eklentisiyle gelir.\n"
                              "Eklentiler sayfasını açar."));
    }
    Menu::separator();
    if (Menu::item(tr("Sunumdan çık"), nullptr, false, pages.count() <= 1)) {
        pages.presentation = false;
        pages.gridView = false;
        pages.structureModified = true;
    }
    Menu::tooltip(pages.count() <= 1 ? tr("Belge tek görsel olarak düzenlenir; sayfa şeridi gizlenir.")
                                             : tr("Önce tek sayfa kalacak şekilde diğer sayfaları silin."));
}

} // namespace

bool file(Kdata::WorkspaceStateData& state) {
    if (Menu::item(tr("Kaydet"), "Ctrl+S")) state.saveRequested = true;
    if (Menu::item(tr("Farklı kaydet..."), "Ctrl+Shift+S")) state.editors.activeEditor = Kdata::ExclusiveEditor::SAVE_AS_DIALOG;
    Menu::separator();
    if (Menu::item(tr("İçe aktar..."))) state.editors.activeEditor = Kdata::ExclusiveEditor::IMPORT_DIALOG;
    if (Menu::item(tr("Dışa aktar..."), "Ctrl+Shift+E")) state.editors.activeEditor = Kdata::ExclusiveEditor::EXPORT_SETTINGS;
    if (Menu::item(tr("Yazdır..."), "Ctrl+P")) state.editors.activeEditor = Kdata::ExclusiveEditor::PRINT;
    Menu::separator();
    if (Menu::begin(tr("Sunum"))) {
        presentationMenu(state);
        Menu::end();
    }
    if (Menu::begin(tr("Birleştir"))) {
        if (MergeDialog::available()) {
            if (Menu::item(tr("Odak birleştirme..."))) MergeDialog::open(state, Kdata::MergeKind::FOCUS);
            Menu::tooltip(tr("Farklı yerlere odaklanmış karelerden her yeri net tek görüntü üretir."));
            if (Menu::item(tr("HDR birleştirme..."))) MergeDialog::open(state, Kdata::MergeKind::HDR);
            Menu::tooltip(tr("Farklı pozlanmış karelerden hem gölgesi hem ışığı görünen tek görüntü üretir."));
            if (Menu::item(tr("Panorama..."))) MergeDialog::open(state, Kdata::MergeKind::PANORAMA);
            Menu::tooltip(tr("Yan yana ya da alt alta çekilmiş kareleri tek geniş görüntüde birleştirir."));
        } else {
            if (Menu::item(tr("Birleştirme araçlarını ekle..."))) MergeDialog::openPluginPage(state);
            Menu::tooltip(tr("Odak birleştirme, HDR ve panorama Birleştirme eklentisiyle gelir. Eklentiler sayfasını açar."));
        }
        Menu::end();
    }
    pluginMenu(Kplugin::MenuSlot::FILE);
    Menu::separator();
    return Menu::item(tr("Çalışma alanını kapat"), tr("otomatik kaydedilir"));
}

void edit(Kdata::WorkspaceStateData& state) {
    const bool selected = state.selection.hasSelection();

    actionItem(state, tr("Geri al"), "Ctrl+Z", Action::UNDO, state.history.canUndo);
    actionItem(state, tr("Yinele"), "Ctrl+Y", Action::REDO, state.history.canRedo);
    Menu::separator();
    // Pano: seçim varsa yalnızca seçili alan; arka planda kes / taşı kopyala gibi davranır.
    actionItem(state, tr("Kes"), "Ctrl+X", Action::CUT);
    actionItem(state, tr("Kopyala"), "Ctrl+C", Action::COPY);
    actionItem(state, tr("Yapıştır (yeni katman)"), "Ctrl+V", Action::PASTE);
    Menu::separator();
    if (Menu::begin(tr("Seçim"))) {
        if (Menu::item(tr("Tümünü seç"), "Ctrl+A")) state.selection.shapes.assign(1, Kutil::makeFullShape());
        if (Menu::item(tr("Seçimi kaldır"), "Esc / Ctrl+D", false, selected)) state.selection.clear();
        if (Menu::item(tr("Konuyu seç"))) SubjectDialog::request(state, Kdata::SubjectAction::SELECT);
        Menu::tooltip(tr("Görüntünün ana konusunu (kişi, ürün, hayvan…) yapay zekâ ile seçer."));
        Menu::separator();
        actionItem(state, tr("Seçimi yeni katmana kopyala"), "Ctrl+J", Action::COPY_TO_LAYER);
        actionItem(state, tr("Seçimi yeni katmana taşı"), "Ctrl+Shift+J", Action::CUT_TO_LAYER);
        Menu::separator();
        // Seçim yoksa önce konu aranır.
        if (Menu::item(tr("Seçimi ters çevir"), "Ctrl+Shift+I", false, selected)) state.editors.lightEffects.request = Kdata::LightEffectRequest::INVERT_SELECTION;
        if (Menu::item(tr("Odak vurgusu"))) state.editors.lightEffects.request = Kdata::LightEffectRequest::FOCUS;
        Menu::tooltip(tr("Seçimin dışını karartan bir ayar katmanı ekler; karartma, renk ve maske sonradan değişir. Seçim yoksa konu bulunur."));
        if (Menu::item(tr("Kenar ışığı"))) state.editors.lightEffects.request = Kdata::LightEffectRequest::RIM;
        Menu::tooltip(tr("Seçimin kenarına renkli ışık düşürür; renk, yön ve güç sonradan değişir. Seçim yoksa konu bulunur."));
        Menu::separator();
        actionItem(state, tr("Seçili pikselleri sil"), "Delete", Action::ACTION_DELETE, selected);
        actionItem(state, tr("Seçimi içerikle doldur"), "Shift+Delete", Action::CONTENT_FILL, selected);
        Menu::end();
    }
    if (Menu::begin(tr("Kırpma"))) {
        if (Menu::item(tr("Kırp..."))) state.tools.activeCanvasTool = Kdata::CanvasTool::CROP;
        if (Menu::item(tr("Kırpmayı kaldır"), nullptr, false, state.crop.isCropped())) state.crop.reset();
        Menu::end();
    }
    if (Menu::item(tr("Katmanı dönüştür"), "Ctrl+T")) state.tools.activeCanvasTool = Kdata::CanvasTool::TRANSFORM;
    pluginMenu(Kplugin::MenuSlot::EDIT);
    Menu::separator();
    // Ayarlar penceresini MainUI çizer; burada yalnızca bayrak kaldırılır.
    if (Menu::item(tr("Ayarlar..."))) state.showPreferences = true;
    if (Menu::item(tr("Sırça hakkında"))) {
        Kivilcim::UI::PreferencesPanel::requestTab(Kivilcim::UI::PreferencesPanel::ABOUT_TAB);
        state.showPreferences = true;
    }
}

void view(Kdata::WorkspaceStateData& state) {
    Kdata::PagesData& pages = state.pages;

    // "##menu": aynı Türkçe sözcüğün başka yerdeki çevirisi farklıdır.
    actionItem(state, tr("Yakınlaştır##menu"), nullptr, Action::CANVAS_ZOOM_IN);
    actionItem(state, tr("Uzaklaştır"), nullptr, Action::CANVAS_ZOOM_OUT);
    if (Menu::item(tr("Sığdır"), tr("çift tık"))) {
        state.viewport.zoomLevel = 1.0f;
        state.viewport.cameraPosX = 0.0f;
        state.viewport.cameraPosY = 0.0f;
    }
    if (Menu::begin(tr("Döndür ve çevir"))) {
        actionItem(state, tr("Sola döndür"), nullptr, Action::CANVAS_TURN_LEFT);
        actionItem(state, tr("Sağa döndür"), nullptr, Action::CANVAS_TURN_RIGHT);
        Menu::separator();
        if (Menu::item(tr("Yatay çevir"), nullptr, state.viewport.mirrorHorizontal)) {
            state.tools.lastFiredAction = Action::MIRROR_HORIZONTAL;
        }
        if (Menu::item(tr("Dikey çevir"), nullptr, state.viewport.mirrorVertical)) {
            state.tools.lastFiredAction = Action::MIRROR_VERTICAL;
        }
        Menu::end();
    }
    Menu::separator();
    if (Menu::item(tr("Odak modu"), pages.focusMode ? "Esc" : nullptr, pages.focusMode)) PageStrip::toggleFocusMode(&state);
    if (pages.presentation) {
        if (Menu::item(tr("Sayfa şeridi"), nullptr, pages.stripOpen && !pages.gridView)) {
            pages.stripOpen = pages.gridView || !pages.stripOpen;
            pages.gridView = false;
        }
        if (Menu::item(tr("Tüm sayfalar"), nullptr, pages.gridView)) pages.gridView = !pages.gridView;
    }
    if (Menu::begin(tr("Baskı önizlemesi"))) {
        Kdata::PrintProofState& proof = state.editors.printProof;
        Menu::item(tr("Baskıda nasıl görünür"), nullptr, &proof.enabled);
        Menu::tooltip(tr("Görüntüyü CMYK baskıda çıkacağı renklerle gösterir. Yalnızca ekranı etkiler, görüntüyü değiştirmez."));
        if (Menu::item(tr("Basılamayan renkleri göster"), nullptr, proof.enabled && proof.warnGamut)) {
            proof.warnGamut = !(proof.enabled && proof.warnGamut);
            proof.enabled = true;
        }
        Menu::tooltip(tr("Mürekkeple elde edilemeyen, baskıda belirgin değişecek renkler gri boyanır."));
        if (Menu::item(tr("Kâğıt rengini göster"), nullptr, proof.enabled && proof.paperColor)) {
            proof.paperColor = !(proof.enabled && proof.paperColor);
            proof.enabled = true;
        }
        Menu::tooltip(tr("Kâğıdın tam beyaz, mürekkebin tam siyah olmadığını da gösterir; görüntü daha soluk görünür."));
        Menu::separator();
        if (Menu::item(tr("CMYK profili seç..."))) proof.chooseProfile = true;
        Menu::tooltip(proof.profileName.empty() ? tr("Matbaanızın verdiği ICC profilini seçin (.icc, .icm).") : proof.profileName.c_str());
        Menu::end();
    }
    // Gizlenen çubuk buradan yeniden açılır.
    if (Menu::begin(tr("Araç Çubukları"))) {
        Kdata::ToolbarVisibility& toolbars = state.editors.toolbars;
        Menu::item(tr("Baz Bar"), nullptr, &toolbars.baseBar);
        Menu::item(tr("Bağlam barı (aktif araç)"), nullptr, &toolbars.contextBar);
        Menu::item(tr("Sol Araç Paneli"), nullptr, &toolbars.leftPanel);
        Menu::item(tr("Sağ Araç Paneli"), nullptr, &toolbars.rightPanel);
        Menu::item(tr("Özellikler"), nullptr, &toolbars.properties);
        Menu::item(tr("Katmanlar"), nullptr, &toolbars.layers);
        Menu::item(tr("Sırça yardımcı"), nullptr, &toolbars.assistant);
        Menu::separator();
        if (Menu::item(tr("Tümünü göster"), nullptr, false, !toolbars.allVisible())) toolbars.showAll();
        Menu::end();
    }
    Menu::separator();
    if (Menu::item(SircaTheme::mode() == Kdata::UITheme::LIGHT ? tr("Koyu moda geç") : tr("Açık moda geç"))) {
        state.themeToggleRequested = true;
    }
}

void layer(Kdata::WorkspaceStateData& state) {
    const Kdata::LayerData& layers = state.layers;
    const Kdata::Layer* active = layers.hasActiveLayer() ? &layers.layers[layers.activeLayerIndex] : nullptr;
    const bool removable = active != nullptr && !active->isBackground && !active->isLocked;

    if (Menu::begin(tr("Yeni"))) {
        actionItem(state, tr("Boş katman"), nullptr, Action::LAYER_ADD);
        actionItem(state, tr("Ayar katmanı"), nullptr, Action::LAYER_ADD_ADJUSTMENT);
        Menu::tooltip(tr("Buna eklenen ayarlar altındaki bütün katmanlara uygulanır; maskesi ve opaklığı vardır."));
        Menu::separator();
        if (Menu::item(tr("Fiziksel derinlik katmanı"))) {
            state.editors.isoDepthCtx.editingLayerId = -1;
            state.editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
        }
        if (Menu::item(tr("Derinliği yapay zekâ ile çıkar"))) SubjectDialog::request(state, Kdata::SubjectAction::SCENE_DEPTH);
        Menu::tooltip(tr("Neyin yakın, neyin uzak olduğunu bulup fiziksel katman olarak ekler; bulanıklık, sis, ışık ve hareketli fotoğraf onu kullanır."));
        // Sanal ışık fiziksel katmanın derinliğini kullanır (editör yoksa bilgi verir).
        if (Menu::item(tr("Sanal ışık"))) {
            state.editors.lightingCtx.editingLayerId = -1;
            state.editors.lightingCtx.preset.clear();   // kuştan kalan istek menüden açılışa karışmasın
            state.editors.activeEditor = Kdata::ExclusiveEditor::LIGHTING;
        }
        Menu::tooltip(tr("Fiziksel katmanın derinliğiyle sahneyi yeniden aydınlatır (yeni Işık katmanı)."));
        if (Menu::item(tr("Materyal..."))) {
            state.editors.nodeGraphCtx.galleryLayerId = -1;
            state.editors.activeEditor = Kdata::ExclusiveEditor::MATERIAL_GALLERY;
        }
        Menu::tooltip(tr("Hazır materyalleri kendi görüntünüzde gösterir; tıklanan hemen uygulanır."));
        Menu::end();
    }
    actionItem(state, tr("Katmanı çoğalt"), nullptr, Action::LAYER_DUPLICATE, LayerStack::canDuplicate(layers));
    actionItem(state, tr("Katmanı sil"), "Delete", Action::LAYER_DELETE, removable);
    Menu::separator();
    if (Menu::begin(tr("Akıllı nesne"))) {
        actionItem(state, tr("Akıllı nesneye dönüştür"), nullptr, Action::LAYER_TO_SMART, SmartObjects::canConvert(layers));
        Menu::tooltip(tr("Katman şimdiki çözünürlüğünde saklanır; küçültüp büyütmek bozmaz."));
        actionItem(state, tr("İçeriğini değiştir..."), nullptr, Action::LAYER_REPLACE_CONTENT, SmartObjects::canReplace(layers));
        Menu::tooltip(tr("Yeri, maskesi ve ayarları kalır, yalnızca görsel değişir."));
        Menu::end();
    }
    if (Menu::begin(tr("Katman stilleri"))) {
        const bool stylable = active != nullptr && !active->isLocked && Kdata::canStyle(*active);
        if (Menu::item(tr("Stilleri düzenle..."), nullptr, false, stylable)) LayerStylePanel::open(state);
        Menu::tooltip(tr("Gölge, kontur, ışıma, kabartma ve neon; her an değiştirilebilir."));
        Menu::separator();
        if (Menu::item(tr("Gölge ekle"), nullptr, false, stylable)) LayerStylePanel::open(state, Kutil::StyleKind::SHADOW);
        if (Menu::item(tr("Kontur ekle"), nullptr, false, stylable)) LayerStylePanel::open(state, Kutil::StyleKind::STROKE);
        if (Menu::item(tr("Neon ekle"), nullptr, false, stylable)) LayerStylePanel::open(state, Kutil::StyleKind::NEON);
        Menu::separator();
        if (Menu::item(tr("Stilleri kopyala"), nullptr, false, stylable && active->styles.active())) LayerStylePanel::copy(*active);
        if (Menu::item(tr("Stilleri yapıştır"), nullptr, false, stylable && LayerStylePanel::canPaste())) LayerStylePanel::paste(state);
        if (Menu::item(tr("Stilleri kaldır"), nullptr, false, stylable && active->styles.active())) LayerStylePanel::clear(state);
        Menu::end();
    }
    actionItem(state, tr("Pikselleştir"), nullptr, Action::LAYER_RASTERIZE, SmartObjects::canRasterize(layers));
    Menu::tooltip(tr("Yazıyı, şekli ya da akıllı nesneyi boyanabilen piksel katmanına çevirir; yazısı ve ayarları artık düzenlenemez."));
    Menu::separator();
    if (Menu::begin(tr("Sırala"))) {
        actionItem(state, tr("Yukarı taşı"), nullptr, Action::LAYER_UP, LayerStack::canMove(layers, +1));
        actionItem(state, tr("Aşağı taşı"), nullptr, Action::LAYER_DOWN, LayerStack::canMove(layers, -1));
        Menu::end();
    }
    if (Menu::begin(tr("Grup"))) {
        actionItem(state, tr("Grupla"), "Ctrl+G", Action::LAYER_GROUP, active != nullptr && (active->isBackground || !active->isLocked));
        actionItem(state, tr("Grubu çöz"), "Ctrl+Shift+G", Action::LAYER_UNGROUP,
                   active != nullptr && active->type == Kdata::LayerType::GROUP && !active->isLocked);
        Menu::end();
    }
    if (Menu::item(tr("Arka planı sil"), nullptr, false, SubjectDialog::canRemoveBackground(layers))) {
        SubjectDialog::request(state, Kdata::SubjectAction::REMOVE_BACKGROUND);
    }
    Menu::tooltip(tr("Konuyu maskeli yeni bir katmana alır; özgün katman gizlenir, silinmez."));
    if (Menu::begin(tr("Maske"), state.layers.activeMask() != nullptr)) {
        MaskMenu::items(state);
        Menu::end();
    }
    pluginMenu(Kplugin::MenuSlot::LAYERS);
}

void filters(Kdata::WorkspaceStateData& state) {
    // Ayarlar seçili katmana alt öğe olarak eklenir; liste ayar kayıt defterinden gelir.
    const bool canAdjust = LayerAdjustments::canAdjust(state.layers);
    const std::vector<UIRegistry::AdjustmentUI_Info>& tools = UIRegistry::ToolRegistry::getAdjustmentTools();

    for (const FilterGroup& group : filterGroups()) {
        const bool any = std::any_of(tools.begin(), tools.end(), [&](const UIRegistry::AdjustmentUI_Info& tool) {
            return std::find(group.ids.begin(), group.ids.end(), tool.id) != group.ids.end();
        });
        if (!any) continue;   // paketi kapatılmış
        if (!Menu::begin(tr(group.label), canAdjust)) continue;
        for (const std::string& id : group.ids) {
            for (const UIRegistry::AdjustmentUI_Info& tool : tools) {
                if (tool.id == id) adjustmentItem(state, tool);
            }
        }
        Menu::end();
    }

    // Kullanıcının eklentileri: ayarları ve menü komutları.
    const bool pluginAdjustments = std::any_of(tools.begin(), tools.end(), [](const UIRegistry::AdjustmentUI_Info& tool) { return !grouped(tool.id); });
    const bool pluginItems = PluginUi::hasMenuItems(Kplugin::MenuSlot::FILTERS);
    if (pluginAdjustments || pluginItems) {
        if (Menu::begin(tr("Eklentiler"))) {
            for (const UIRegistry::AdjustmentUI_Info& tool : tools) {
                if (!grouped(tool.id)) adjustmentItem(state, tool, canAdjust);
            }
            if (pluginAdjustments && pluginItems) Menu::separator();
            PluginUi::menuItems(Kplugin::MenuSlot::FILTERS, true);
            Menu::end();
        }
    }
    Menu::separator();

    // Ön ayarlar: içerik paketlerinin (on_ayar) getirdiği ayar dizileri.
    const std::vector<Kplugin::ContentItem> presets = Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::PRESET);
    if (!presets.empty() && Menu::begin(tr("Ön ayarlar"), canAdjust)) {
        for (const Kplugin::ContentItem& item : presets) {
            const std::string label = item.displayName() + "##Preset_" + item.id;
            if (!Menu::item(label.c_str())) continue;
            Krender::AdjustmentPreset preset;
            std::string error;
            if (!Krender::AdjustmentPreset::load(item.file, preset, error)) {
                std::cerr << "[Ön ayar] " << item.id << " okunamadı: " << error << "\n";
            } else if (LayerAdjustments::applyPreset(state, preset) == 0) {
                std::cerr << "[Ön ayar] " << item.id << ": uygulanacak ayar yok (eklentisi eksik olabilir)\n";
            }
        }
        Menu::end();
    }
    const bool hasAdjustments = state.layers.hasActiveLayer() &&
                                LayerAdjustments::hasVisible(state.layers.layers[state.layers.activeLayerIndex].adjustments);
    if (Menu::item(tr("Ayarları LUT olarak kaydet..."), nullptr, false, hasAdjustments)) state.colorTools.exportRequested = true;
    Menu::tooltip(tr("Seçili katmanın ayarlarını .cube dosyasına yazar; başka programlarda da kullanılır."));
    if (!canAdjust && Menu::drawing()) {
        Menu::separator();
        ImGui::TextDisabled(tr("Seçili katmana ayar uygulanamaz"));
    }
}

void tools(Kdata::WorkspaceStateData& state) {
    if (Menu::item(tr("Sırça'ya Sor..."))) state.assistant.openRequested = true;
    Menu::tooltip(tr("Ne istediğini yaz, uygulasın: \"biraz aydınlat, renkleri canlandır\"."));
    if (Menu::drawing() && Menu::item(tr("Komut ara..."), "Ctrl+K")) state.editors.commandSearchRequested = true;
    Menu::separator();
    // Betik düzenleyici: çalışma alanındaki düzenlemeler betiğe çevrilir; klasöre toplu uygulanır.
    if (Menu::item(tr("Betik düzenleyici"), nullptr, state.editors.script.open)) {
        state.editors.script.open = !state.editors.script.open;
        if (state.editors.script.open) state.editors.script.generateRequested = true;
    }
    Menu::tooltip(tr("Düzenlemeleri Kıvılcım betiği olarak gösterir; bir klasördeki tüm görsellere uygulanabilir."));
    // Materyal grafiği: shader düğümlerini bağlayarak materyal üretir (kivilcim-nodegraph).
    if (Menu::item(tr("Materyal düğümleri (gelişmiş)"), nullptr, state.editors.activeEditor == Kdata::ExclusiveEditor::NODE_GRAPH)) {
        state.editors.activeEditor = Kdata::ExclusiveEditor::NODE_GRAPH;
        state.editors.nodeGraphCtx.request = Kdata::NodeGraphContext::Request::MATERIAL;
    }
    Menu::tooltip(tr("Düğümleri bağlayarak kendi materyalinizi üretirsiniz. Hazır olanlar: Katman › Yeni › Materyal..."));
    if (Kui::PresentationFeature::available()) {
        if (Menu::item(tr("Geçiş düğümleri"))) {
            state.editors.activeEditor = Kdata::ExclusiveEditor::NODE_GRAPH;
            state.editors.nodeGraphCtx.request = Kdata::NodeGraphContext::Request::TRANSITION;
            state.editors.nodeGraphCtx.transitionPluginId.clear();
        }
        Menu::tooltip(tr("Sayfalar arasında kendi geçişinizi üretirsiniz. Hazır bir geçişten başlayabilir ya da rastgele üretebilirsiniz."));
    }
    pluginMenu(Kplugin::MenuSlot::TOOLS);
    Menu::separator();
    if (Menu::item(tr("Eklentileri yönet..."))) openPluginsTab(state);
}

} // namespace Kui::WorkspaceMenus
