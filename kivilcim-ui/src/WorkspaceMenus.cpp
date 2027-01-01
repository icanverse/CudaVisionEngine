#include "WorkspaceMenus.h"

#include "Data/ToolRegistry.h"
#include "Layers/MaskMenu.h"
#include "Layers/PageStrip.h"
#include "Platform/Locale.h"
#include "Plugin/ContentRegistry.h"
#include "Plugins/PluginUi.h"
#include "PreferencesPanel.h"
#include "Dialogs/FocusStackDialog.h"
#include "Presentation/PageMotionPlayer.h"
#include "Presentation/PresentationFeature.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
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
                  "kivilcim.renk/renk_degistir", Ids::LUT}},
        {"Netlik ve gürültü", {Ids::BLUR_SHARPEN, Ids::DENOISE}},
        {"Derinlik", {Ids::DEPTH_BLUR, Ids::FOG}},
        {"Lens ve geometri", {Ids::PERSPECTIVE, Ids::DISTORTION, Ids::LENS_PROFILE}},
        {"Film ve efekt", {"kivilcim.film/film_greni", "kivilcim.film/vinyet", "kivilcim.efekt/kabartma"}},
    };
    return groups;
}

bool grouped(const std::string& id) {
    return std::any_of(filterGroups().begin(), filterGroups().end(), [&](const FilterGroup& group) {
        return std::find(group.ids.begin(), group.ids.end(), id) != group.ids.end();
    });
}

void adjustmentItem(Kdata::WorkspaceStateData& state, const UIRegistry::AdjustmentUI_Info& tool) {
    const std::string label = tool.tooltip + "##Filter_" + tool.id;
    if (ImGui::MenuItem(label.c_str())) LayerAdjustments::selectOrAdd(state, tool.id);
    if (!tool.info.empty()) ImGui::SetItemTooltip("%s", tool.info.c_str());
}

void actionItem(Kdata::WorkspaceStateData& state, const char* label, const char* shortcut, Action action, bool enabled = true) {
    if (ImGui::MenuItem(label, shortcut, false, enabled)) state.tools.lastFiredAction = action;
}

void openPluginsTab(Kdata::WorkspaceStateData& state) {
    Kivilcim::UI::PreferencesPanel::requestTab(Kivilcim::UI::PreferencesPanel::PLUGINS_TAB);
    state.showPreferences = true;
}

// Eklentilerin bu menüye kattıkları tek alt menüde toplanır.
void pluginMenu(Kplugin::MenuSlot slot) {
    if (!PluginUi::hasMenuItems(slot)) return;
    ImGui::Separator();
    if (ImGui::BeginMenu(tr("Eklentiler"))) {
        PluginUi::menuItems(slot, true);
        ImGui::EndMenu();
    }
}

void presentationMenu(Kdata::WorkspaceStateData& state) {
    Kdata::PagesData& pages = state.pages;
    if (!pages.presentation) {
        if (ImGui::MenuItem(tr("Sunuma çevir"))) {
            pages.presentation = true;
            pages.stripOpen = true;
            pages.structureModified = true;
        }
        ImGui::SetItemTooltip(tr("Sayfa şeridi ve sayfa araçları açılır; sayfa ekleyebilir, sunum olarak dışa aktarabilirsiniz."));
        return;
    }
    if (PresentationFeature::available()) {
        if (ImGui::MenuItem(tr("Gösterimi başlat"), "F5")) {
            pages.showRequested = true;
            pages.showFromCurrent = false;
        }
        if (ImGui::BeginMenu(tr("Hareketli fotoğraf"))) {
            PageMotionPlayer::menuItems(state, pages.activeIndex);
            ImGui::EndMenu();
        }
        ImGui::SetItemTooltip(tr("Bu sayfanın fotoğrafı gösterimde kamera oynuyormuş gibi canlanır."));
        if (ImGui::MenuItem(tr("Sunum ayarları..."))) pages.settingsOpen = true;
        ImGui::SetItemTooltip(tr("Slayt boyutu, arka plan müziği, sayfa sesleri, otomatik geçiş."));
    } else {
        if (ImGui::MenuItem(tr("Sunum araçlarını ekle..."))) PresentationFeature::openPluginPage(state);
        ImGui::SetItemTooltip(tr("Tam ekran gösterim, müzik, sayfa sesleri ve geçişler Sunum eklentisiyle gelir.\n"
                              "Eklentiler sayfasını açar."));
    }
    ImGui::Separator();
    if (ImGui::MenuItem(tr("Sunumdan çık"), nullptr, false, pages.count() <= 1)) {
        pages.presentation = false;
        pages.gridView = false;
        pages.structureModified = true;
    }
    ImGui::SetItemTooltip(pages.count() <= 1 ? tr("Belge tek görsel olarak düzenlenir; sayfa şeridi gizlenir.")
                                             : tr("Önce tek sayfa kalacak şekilde diğer sayfaları silin."));
}

} // namespace

bool file(Kdata::WorkspaceStateData& state) {
    if (ImGui::MenuItem(tr("Kaydet"), "Ctrl+S")) state.saveRequested = true;
    if (ImGui::MenuItem(tr("Farklı kaydet..."), "Ctrl+Shift+S")) state.editors.activeEditor = Kdata::ExclusiveEditor::SAVE_AS_DIALOG;
    ImGui::Separator();
    if (ImGui::MenuItem(tr("İçe aktar..."))) state.editors.activeEditor = Kdata::ExclusiveEditor::IMPORT_DIALOG;
    if (ImGui::MenuItem(tr("Dışa aktar..."), "Ctrl+Shift+E")) state.editors.activeEditor = Kdata::ExclusiveEditor::EXPORT_SETTINGS;
    if (ImGui::MenuItem(tr("Yazdır..."), "Ctrl+P")) state.editors.activeEditor = Kdata::ExclusiveEditor::PRINT;
    ImGui::Separator();
    if (ImGui::BeginMenu(tr("Sunum"))) {
        presentationMenu(state);
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu(tr("Birleştir"))) {
        if (FocusStackDialog::available()) {
            if (ImGui::MenuItem(tr("Odak birleştirme..."))) state.editors.activeEditor = Kdata::ExclusiveEditor::FOCUS_STACK;
            ImGui::SetItemTooltip(tr("Farklı yerlere odaklanmış karelerden her yeri net tek görüntü üretir."));
        } else {
            if (ImGui::MenuItem(tr("Birleştirme araçlarını ekle..."))) FocusStackDialog::openPluginPage(state);
            ImGui::SetItemTooltip(tr("Odak birleştirme, Birleştirme eklentisiyle gelir. Eklentiler sayfasını açar."));
        }
        ImGui::EndMenu();
    }
    pluginMenu(Kplugin::MenuSlot::FILE);
    ImGui::Separator();
    return ImGui::MenuItem(tr("Çalışma alanını kapat"), tr("otomatik kaydedilir"));
}

void edit(Kdata::WorkspaceStateData& state) {
    const bool selected = state.selection.hasSelection();

    actionItem(state, tr("Geri al"), "Ctrl+Z", Action::UNDO, state.history.canUndo);
    actionItem(state, tr("Yinele"), "Ctrl+Y", Action::REDO, state.history.canRedo);
    ImGui::Separator();
    // Pano: seçim varsa yalnızca seçili alan; arka planda kes / taşı kopyala gibi davranır.
    actionItem(state, tr("Kes"), "Ctrl+X", Action::CUT);
    actionItem(state, tr("Kopyala"), "Ctrl+C", Action::COPY);
    actionItem(state, tr("Yapıştır (yeni katman)"), "Ctrl+V", Action::PASTE);
    ImGui::Separator();
    if (ImGui::BeginMenu(tr("Seçim"))) {
        if (ImGui::MenuItem(tr("Tümünü seç"), "Ctrl+A")) state.selection.shapes.assign(1, Kutil::makeFullShape());
        if (ImGui::MenuItem(tr("Seçimi kaldır"), "Esc / Ctrl+D", false, selected)) state.selection.clear();
        ImGui::Separator();
        actionItem(state, tr("Seçimi yeni katmana kopyala"), "Ctrl+J", Action::COPY_TO_LAYER);
        actionItem(state, tr("Seçimi yeni katmana taşı"), "Ctrl+Shift+J", Action::CUT_TO_LAYER);
        ImGui::Separator();
        actionItem(state, tr("Seçili pikselleri sil"), "Delete", Action::ACTION_DELETE, selected);
        actionItem(state, tr("Seçimi içerikle doldur"), "Shift+Delete", Action::CONTENT_FILL, selected);
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu(tr("Kırpma"))) {
        if (ImGui::MenuItem(tr("Kırp..."))) state.tools.activeCanvasTool = Kdata::CanvasTool::CROP;
        if (ImGui::MenuItem(tr("Kırpmayı kaldır"), nullptr, false, state.crop.isCropped())) state.crop.reset();
        ImGui::EndMenu();
    }
    if (ImGui::MenuItem(tr("Katmanı dönüştür"), "Ctrl+T")) state.tools.activeCanvasTool = Kdata::CanvasTool::TRANSFORM;
    pluginMenu(Kplugin::MenuSlot::EDIT);
    ImGui::Separator();
    // Ayarlar penceresini MainUI çizer; burada yalnızca bayrak kaldırılır.
    if (ImGui::MenuItem(tr("Ayarlar..."))) state.showPreferences = true;
    if (ImGui::MenuItem(tr("Sırça hakkında"))) {
        Kivilcim::UI::PreferencesPanel::requestTab(Kivilcim::UI::PreferencesPanel::ABOUT_TAB);
        state.showPreferences = true;
    }
}

void view(Kdata::WorkspaceStateData& state) {
    Kdata::PagesData& pages = state.pages;

    // "##menu": aynı Türkçe sözcüğün başka yerdeki çevirisi farklıdır.
    actionItem(state, tr("Yakınlaştır##menu"), nullptr, Action::CANVAS_ZOOM_IN);
    actionItem(state, tr("Uzaklaştır"), nullptr, Action::CANVAS_ZOOM_OUT);
    if (ImGui::MenuItem(tr("Sığdır"), tr("çift tık"))) {
        state.viewport.zoomLevel = 1.0f;
        state.viewport.cameraPosX = 0.0f;
        state.viewport.cameraPosY = 0.0f;
    }
    if (ImGui::BeginMenu(tr("Döndür ve çevir"))) {
        actionItem(state, tr("Sola döndür"), nullptr, Action::CANVAS_TURN_LEFT);
        actionItem(state, tr("Sağa döndür"), nullptr, Action::CANVAS_TURN_RIGHT);
        ImGui::Separator();
        if (ImGui::MenuItem(tr("Yatay çevir"), nullptr, state.viewport.mirrorHorizontal)) {
            state.tools.lastFiredAction = Action::MIRROR_HORIZONTAL;
        }
        if (ImGui::MenuItem(tr("Dikey çevir"), nullptr, state.viewport.mirrorVertical)) {
            state.tools.lastFiredAction = Action::MIRROR_VERTICAL;
        }
        ImGui::EndMenu();
    }
    ImGui::Separator();
    if (ImGui::MenuItem(tr("Odak modu"), pages.focusMode ? "Esc" : nullptr, pages.focusMode)) PageStrip::toggleFocusMode(&state);
    if (pages.presentation) {
        if (ImGui::MenuItem(tr("Sayfa şeridi"), nullptr, pages.stripOpen && !pages.gridView)) {
            pages.stripOpen = pages.gridView || !pages.stripOpen;
            pages.gridView = false;
        }
        if (ImGui::MenuItem(tr("Tüm sayfalar"), nullptr, pages.gridView)) pages.gridView = !pages.gridView;
    }
    // Gizlenen çubuk buradan yeniden açılır.
    if (ImGui::BeginMenu(tr("Araç Çubukları"))) {
        Kdata::ToolbarVisibility& toolbars = state.editors.toolbars;
        ImGui::MenuItem(tr("Baz Bar"), nullptr, &toolbars.baseBar);
        ImGui::MenuItem(tr("Bağlam barı (aktif araç)"), nullptr, &toolbars.contextBar);
        ImGui::MenuItem(tr("Sol Araç Paneli"), nullptr, &toolbars.leftPanel);
        ImGui::MenuItem(tr("Sağ Araç Paneli"), nullptr, &toolbars.rightPanel);
        ImGui::MenuItem(tr("Özellikler"), nullptr, &toolbars.properties);
        ImGui::MenuItem(tr("Katmanlar"), nullptr, &toolbars.layers);
        ImGui::MenuItem(tr("Sırça yardımcı"), nullptr, &toolbars.assistant);
        ImGui::Separator();
        if (ImGui::MenuItem(tr("Tümünü göster"), nullptr, false, !toolbars.allVisible())) toolbars.showAll();
        ImGui::EndMenu();
    }
    ImGui::Separator();
    if (ImGui::MenuItem(SircaTheme::mode() == Kdata::UITheme::LIGHT ? tr("Koyu moda geç") : tr("Açık moda geç"))) {
        state.themeToggleRequested = true;
    }
}

void layer(Kdata::WorkspaceStateData& state) {
    const Kdata::LayerData& layers = state.layers;
    const Kdata::Layer* active = layers.hasActiveLayer() ? &layers.layers[layers.activeLayerIndex] : nullptr;
    const bool removable = active != nullptr && !active->isBackground && !active->isLocked;

    if (ImGui::BeginMenu(tr("Yeni"))) {
        actionItem(state, tr("Boş katman"), nullptr, Action::LAYER_ADD);
        ImGui::Separator();
        if (ImGui::MenuItem(tr("Fiziksel derinlik katmanı"))) {
            state.editors.isoDepthCtx.editingLayerId = -1;
            state.editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
        }
        // Sanal ışık fiziksel katmanın derinliğini kullanır (editör yoksa bilgi verir).
        if (ImGui::MenuItem(tr("Sanal ışık"))) {
            state.editors.lightingCtx.editingLayerId = -1;
            state.editors.lightingCtx.preset.clear();   // kuştan kalan istek menüden açılışa karışmasın
            state.editors.activeEditor = Kdata::ExclusiveEditor::LIGHTING;
        }
        ImGui::SetItemTooltip(tr("Fiziksel katmanın derinliğiyle sahneyi yeniden aydınlatır (yeni Işık katmanı)."));
        if (ImGui::MenuItem(tr("Materyal..."))) {
            state.editors.nodeGraphCtx.galleryLayerId = -1;
            state.editors.activeEditor = Kdata::ExclusiveEditor::MATERIAL_GALLERY;
        }
        ImGui::SetItemTooltip(tr("Hazır materyalleri kendi görüntünüzde gösterir; tıklanan hemen uygulanır."));
        ImGui::EndMenu();
    }
    actionItem(state, tr("Katmanı çoğalt"), nullptr, Action::LAYER_DUPLICATE, LayerStack::canDuplicate(layers));
    actionItem(state, tr("Katmanı sil"), "Delete", Action::LAYER_DELETE, removable);
    ImGui::Separator();
    if (ImGui::BeginMenu(tr("Sırala"))) {
        actionItem(state, tr("Yukarı taşı"), nullptr, Action::LAYER_UP, LayerStack::canMove(layers, +1));
        actionItem(state, tr("Aşağı taşı"), nullptr, Action::LAYER_DOWN, LayerStack::canMove(layers, -1));
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu(tr("Grup"))) {
        actionItem(state, tr("Grupla"), "Ctrl+G", Action::LAYER_GROUP, active != nullptr && (active->isBackground || !active->isLocked));
        actionItem(state, tr("Grubu çöz"), "Ctrl+Shift+G", Action::LAYER_UNGROUP,
                   active != nullptr && active->type == Kdata::LayerType::GROUP && !active->isLocked);
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu(tr("Maske"), state.layers.activeMask() != nullptr)) {
        MaskMenu::items(state);
        ImGui::EndMenu();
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
        if (!ImGui::BeginMenu(tr(group.label), canAdjust)) continue;
        for (const std::string& id : group.ids) {
            for (const UIRegistry::AdjustmentUI_Info& tool : tools) {
                if (tool.id == id) adjustmentItem(state, tool);
            }
        }
        ImGui::EndMenu();
    }

    // Kullanıcının eklentileri: ayarları ve menü komutları.
    const bool pluginAdjustments = std::any_of(tools.begin(), tools.end(), [](const UIRegistry::AdjustmentUI_Info& tool) { return !grouped(tool.id); });
    const bool pluginItems = PluginUi::hasMenuItems(Kplugin::MenuSlot::FILTERS);
    if (pluginAdjustments || pluginItems) {
        if (ImGui::BeginMenu(tr("Eklentiler"))) {
            ImGui::BeginDisabled(!canAdjust);
            for (const UIRegistry::AdjustmentUI_Info& tool : tools) {
                if (!grouped(tool.id)) adjustmentItem(state, tool);
            }
            ImGui::EndDisabled();
            if (pluginAdjustments && pluginItems) ImGui::Separator();
            PluginUi::menuItems(Kplugin::MenuSlot::FILTERS, true);
            ImGui::EndMenu();
        }
    }
    ImGui::Separator();

    // Ön ayarlar: içerik paketlerinin (on_ayar) getirdiği ayar dizileri.
    const std::vector<Kplugin::ContentItem> presets = Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::PRESET);
    if (!presets.empty() && ImGui::BeginMenu(tr("Ön ayarlar"), canAdjust)) {
        for (const Kplugin::ContentItem& item : presets) {
            const std::string label = item.displayName() + "##Preset_" + item.id;
            if (!ImGui::MenuItem(label.c_str())) continue;
            Krender::AdjustmentPreset preset;
            std::string error;
            if (!Krender::AdjustmentPreset::load(item.file, preset, error)) {
                std::cerr << "[Ön ayar] " << item.id << " okunamadı: " << error << "\n";
            } else if (LayerAdjustments::applyPreset(state, preset) == 0) {
                std::cerr << "[Ön ayar] " << item.id << ": uygulanacak ayar yok (eklentisi eksik olabilir)\n";
            }
        }
        ImGui::EndMenu();
    }
    const bool hasAdjustments = state.layers.hasActiveLayer() &&
                                LayerAdjustments::hasVisible(state.layers.layers[state.layers.activeLayerIndex].adjustments);
    if (ImGui::MenuItem(tr("Ayarları LUT olarak kaydet..."), nullptr, false, hasAdjustments)) state.colorTools.exportRequested = true;
    ImGui::SetItemTooltip(tr("Seçili katmanın ayarlarını .cube dosyasına yazar; başka programlarda da kullanılır."));
    if (!canAdjust) {
        ImGui::Separator();
        ImGui::TextDisabled(tr("Seçili katmana ayar uygulanamaz"));
    }
}

void tools(Kdata::WorkspaceStateData& state) {
    if (ImGui::MenuItem(tr("Sırça'ya Sor..."))) state.assistant.openRequested = true;
    ImGui::SetItemTooltip(tr("Ne istediğini yaz, uygulasın: \"biraz aydınlat, renkleri canlandır\"."));
    ImGui::Separator();
    // Betik düzenleyici: çalışma alanındaki düzenlemeler betiğe çevrilir; klasöre toplu uygulanır.
    if (ImGui::MenuItem(tr("Betik düzenleyici"), nullptr, state.editors.script.open)) {
        state.editors.script.open = !state.editors.script.open;
        if (state.editors.script.open) state.editors.script.generateRequested = true;
    }
    ImGui::SetItemTooltip(tr("Düzenlemeleri Kıvılcım betiği olarak gösterir; bir klasördeki tüm görsellere uygulanabilir."));
    // Materyal grafiği: shader düğümlerini bağlayarak materyal üretir (kivilcim-nodegraph).
    if (ImGui::MenuItem(tr("Materyal düğümleri (gelişmiş)"), nullptr, state.editors.activeEditor == Kdata::ExclusiveEditor::NODE_GRAPH)) {
        state.editors.activeEditor = Kdata::ExclusiveEditor::NODE_GRAPH;
    }
    ImGui::SetItemTooltip(tr("Düğümleri bağlayarak kendi materyalinizi üretirsiniz. Hazır olanlar: Katman › Yeni › Materyal..."));
    pluginMenu(Kplugin::MenuSlot::TOOLS);
    ImGui::Separator();
    if (ImGui::MenuItem(tr("Eklentileri yönet..."))) openPluginsTab(state);
}

} // namespace Kui::WorkspaceMenus
