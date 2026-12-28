#include "Layers/MaskMenu.h"
#include "Platform/Locale.h"
#include "Processing/LayerStack.h"
#include "WorkspaceTopPanel.h"
#include "Plugins/PluginUi.h"
#include "imgui.h"
#include "Layers/ToolboxIconButton.h"
#include "Theme/SircaTheme.h"
#include "Processing/LayerAdjustments.h"
#include "Data/ToolRegistry.h"
#include "Plugin/ContentRegistry.h"
#include "PreferencesPanel.h"
#include "Presentation/PresentationFeature.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"

#ifdef _WIN32
#include <windows.h>
#endif

#include <GLFW/glfw3.h>
#include <string>

using Kcore::tr;

namespace {
constexpr float WORKSPACE_PANEL_HEIGHT = 48.0f;
constexpr float WINDOW_BUTTON_WIDTH = 46.0f;
constexpr float SETTINGS_BUTTON_WIDTH = 42.0f;
constexpr float BAR_ICON_SIZE = 16.0f;
constexpr float MENU_HEIGHT = 32.0f;
constexpr float MENU_POPUP_GAP = 6.0f;   // açılır menü barın altından bu kadar aşağıda başlar

// Menü başlığı: metne göre genişleyen, saydam zeminli buton. Açılır menü barın
// tamamen altında açılır; barın gradyanını kesmez.
void menuButton(const char* label, const char* popupId) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.topBarHover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, Kui::SircaTheme::withAlpha(palette.accent, 0.35f));

    const float width = ImGui::CalcTextSize(label, nullptr, true).x + 22.0f;
    if (ImGui::Button(label, ImVec2(width, MENU_HEIGHT))) {
        ImGui::OpenPopup(popupId);
    }
    ImGui::PopStyleColor(3);

    const ImVec2 buttonMin = ImGui::GetItemRectMin();
    const float barBottom = ImGui::GetWindowPos().y + WORKSPACE_PANEL_HEIGHT;
    ImGui::SetNextWindowPos(ImVec2(buttonMin.x, barBottom + MENU_POPUP_GAP), ImGuiCond_Appearing);
}

// Açılır menülerin görünümü: yuvarlak köşe, ince kenar, ferah satırlar.
void pushMenuStyle() {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, 10.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_PopupBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6.0f, 6.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 4.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_SelectableTextAlign, ImVec2(0.0f, 0.5f));
    ImGui::PushStyleColor(ImGuiCol_PopupBg, palette.popupBg);
    ImGui::PushStyleColor(ImGuiCol_Border, palette.borderStrong);
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, Kui::SircaTheme::withAlpha(palette.accent, 0.22f));
    ImGui::PushStyleColor(ImGuiCol_Separator, palette.border);
}

void popMenuStyle() {
    ImGui::PopStyleColor(4);
    ImGui::PopStyleVar(5);
}

// Bar yüksekliğinin tamamını kaplayan, ikonu ortalanmış buton.
bool barButton(const char* id, Icon icon, float width, const ImVec4& tint) {
    ImGui::PushStyleVar(
        ImGuiStyleVar_FramePadding,
        ImVec2((width - BAR_ICON_SIZE) * 0.5f, (WORKSPACE_PANEL_HEIGHT - BAR_ICON_SIZE) * 0.5f)
    );
    ImGui::SetCursorPosY(0.0f);
    const bool pressed = ToolboxUI::iconButton(id, icon, ImVec2(BAR_ICON_SIZE, BAR_ICON_SIZE), tint);
    ImGui::PopStyleVar();
    return pressed;
}

// Büyütme kendimiz: Windows'un büyütmesi kenarlıksız pencereyi monitörün tamamına (görev çubuğunun üstüne de)
// açar; monitörle aynı boyuttaki kenarlıksız OpenGL penceresi sürücüde tam ekran sunuma geçer ve görüntü eski
// boyutta / bayat kalır (çevresi siyah). Pencere bunun yerine monitörün çalışma alanına (görev çubuğu hariç)
// yerleştirilir; çalışma alanı monitörün tamamıysa (gizlenen görev çubuğu) bir piksel kısa tutulur.
struct MaximizeState {
    bool active = false;
    int savedX = 0, savedY = 0, savedWidth = 0, savedHeight = 0;   // eski boyut
    int x = 0, y = 0, width = 0, height = 0;                       // büyütülmüş dikdörtgen
};
MaximizeState maximizeState;

GLFWmonitor* monitorOf(GLFWwindow* window) {
    int x = 0, y = 0, width = 0, height = 0;
    glfwGetWindowPos(window, &x, &y);
    glfwGetWindowSize(window, &width, &height);
    const int centerX = x + width / 2;
    const int centerY = y + height / 2;
    int count = 0;
    GLFWmonitor** monitors = glfwGetMonitors(&count);
    for (int i = 0; i < count; ++i) {
        int mx = 0, my = 0;
        glfwGetMonitorPos(monitors[i], &mx, &my);
        const GLFWvidmode* mode = glfwGetVideoMode(monitors[i]);
        if (mode == nullptr) continue;
        if (centerX >= mx && centerX < mx + mode->width && centerY >= my && centerY < my + mode->height) return monitors[i];
    }
    return glfwGetPrimaryMonitor();
}

bool isMaximized(GLFWwindow* window) {
    if (!maximizeState.active) return false;
    int x = 0, y = 0, width = 0, height = 0;
    glfwGetWindowPos(window, &x, &y);
    glfwGetWindowSize(window, &width, &height);
    // Pencere başka yoldan taşındı / boyutlandıysa artık büyütülmüş sayılmaz.
    if (x != maximizeState.x || y != maximizeState.y || width != maximizeState.width || height != maximizeState.height) {
        maximizeState.active = false;
    }
    return maximizeState.active;
}

void maximize(GLFWwindow* window) {
    GLFWmonitor* monitor = monitorOf(window);
    if (monitor == nullptr) return;
    int x = 0, y = 0, width = 0, height = 0;
    glfwGetMonitorWorkarea(monitor, &x, &y, &width, &height);
    const GLFWvidmode* mode = glfwGetVideoMode(monitor);
    if (mode != nullptr && width >= mode->width && height >= mode->height) height -= 1;
    if (width <= 0 || height <= 0) return;

    glfwGetWindowPos(window, &maximizeState.savedX, &maximizeState.savedY);
    glfwGetWindowSize(window, &maximizeState.savedWidth, &maximizeState.savedHeight);
    glfwSetWindowPos(window, x, y);
    glfwSetWindowSize(window, width, height);
    maximizeState = MaximizeState{true, maximizeState.savedX, maximizeState.savedY, maximizeState.savedWidth,
                                  maximizeState.savedHeight, x, y, width, height};
}

void restore(GLFWwindow* window) {
    maximizeState.active = false;
    if (maximizeState.savedWidth <= 0 || maximizeState.savedHeight <= 0) return;
    glfwSetWindowSize(window, maximizeState.savedWidth, maximizeState.savedHeight);
    glfwSetWindowPos(window, maximizeState.savedX, maximizeState.savedY);
}

void toggleMaximize(GLFWwindow* window) {
    if (isMaximized(window)) restore(window);
    else maximize(window);
}
} // namespace

void WorkspaceTopPanel::drawBottomFade(ImDrawList* drawList, float left, float right, float top) {
    if (drawList == nullptr) return;

    constexpr float FADE_HEIGHT = 56.0f;
    const ImVec4 warm = Kui::SircaTheme::palette().topBarTop;
    const ImU32 solid = Kui::SircaTheme::u32(Kui::SircaTheme::withAlpha(warm, 1.0f));
    const ImU32 middle = Kui::SircaTheme::u32(Kui::SircaTheme::withAlpha(warm, 0.28f));
    const ImU32 clear = Kui::SircaTheme::u32(Kui::SircaTheme::withAlpha(warm, 0.0f));

    // İki parçalı rampa: başta hızlı, sonda yavaş söner (doğrusal rampanın bant izi kalmaz).
    const float split = top + FADE_HEIGHT * 0.35f;
    drawList->AddRectFilledMultiColor(ImVec2(left, top), ImVec2(right, split), solid, solid, middle, middle);
    drawList->AddRectFilledMultiColor(ImVec2(left, split), ImVec2(right, top + FADE_HEIGHT), middle, middle, clear, clear);
}

bool WorkspaceTopPanel::render(
    Kdata::WorkspaceStateData* state,
    GLFWwindow* window,
    float displayWidth,
    unsigned int logoTextureId
) {
    // Güvenlik kontrolü
    if (window == nullptr || state == nullptr) return false;

    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    if (logoTextureId == 0) logoTextureId = sharedLogoTextureId;

    ImGui::SetCursorPos(ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 6.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, palette.topBarBottom);

    const ImGuiWindowFlags panelFlags =
        ImGuiWindowFlags_NoScrollbar |
        ImGuiWindowFlags_NoScrollWithMouse;

    ImGui::BeginChild("WorkspaceTopPanel", ImVec2(displayWidth, WORKSPACE_PANEL_HEIGHT), ImGuiChildFlags_None, panelFlags);

    const ImVec2 minPos = ImGui::GetWindowPos();
    const ImVec2 maxPos(minPos.x + ImGui::GetWindowWidth(), minPos.y + ImGui::GetWindowHeight());

    // Koyudan (üst) sıcak tona (alt); alt kenarda çizgi yok, ton içeriğe erir (drawBottomFade).
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImU32 colorTop = Kui::SircaTheme::u32(palette.topBarBottom);
    const ImU32 colorBottom = Kui::SircaTheme::u32(palette.topBarTop);
    drawList->AddRectFilledMultiColor(minPos, maxPos, colorTop, colorTop, colorBottom, colorBottom);

    float nextX = 12.0f;

    if (logoTextureId != 0) {
        constexpr float logoPadding = 14.0f;
        const float logoHeight = WORKSPACE_PANEL_HEIGHT - logoPadding;
        float logoWidth = logoHeight;

        glBindTexture(GL_TEXTURE_2D, logoTextureId);
        int textureWidth = 0;
        int textureHeight = 0;
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &textureWidth);
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &textureHeight);

        if (textureHeight > 0) {
            logoWidth = logoHeight * (static_cast<float>(textureWidth) / static_cast<float>(textureHeight));
        }

        ImGui::SetCursorPos(ImVec2(14.0f, logoPadding * 0.5f));
        ImGui::Image(
            (ImTextureID)(intptr_t)logoTextureId,
            ImVec2(logoWidth, logoHeight),
            ImVec2(0.0f, 1.0f),
            ImVec2(1.0f, 0.0f)
        );
        nextX = 14.0f + logoWidth + 14.0f;
    }

    const float menuY = (WORKSPACE_PANEL_HEIGHT - MENU_HEIGHT) * 0.5f;

    bool closeWorkspace = false;

    Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);

    ImGui::SetCursorPos(ImVec2(nextX, menuY));
    menuButton(tr("Dosya"), "WorkspaceFileMenu");
    pushMenuStyle();
    if (ImGui::BeginPopup("WorkspaceFileMenu")) {
        // İleride dosya modallarını tetikleyeceğin yerler
        if (ImGui::MenuItem(tr("Kaydet"), "Ctrl+S")) state->saveRequested = true;
        ImGui::Separator();
        if (ImGui::MenuItem(tr("İçe aktar..."))) state->editors.activeEditor = Kdata::ExclusiveEditor::IMPORT_DIALOG;
        ImGui::Separator();
        if (ImGui::MenuItem(tr("Farklı kaydet..."), "Ctrl+Shift+S")) state->editors.activeEditor = Kdata::ExclusiveEditor::SAVE_AS_DIALOG;
        if (ImGui::MenuItem(tr("Dışa aktar..."), "Ctrl+Shift+E")) state->editors.activeEditor = Kdata::ExclusiveEditor::EXPORT_SETTINGS;
        ImGui::Separator();
        Kdata::PagesData& pages = state->pages;
        if (!pages.presentation) {
            if (ImGui::MenuItem(tr("Sunuma çevir"))) {
                pages.presentation = true;
                pages.stripOpen = true;
                pages.structureModified = true;
            }
            ImGui::SetItemTooltip(tr("Sayfa şeridi ve sayfa araçları açılır; sayfa ekleyebilir, sunum olarak dışa aktarabilirsiniz."));
        } else {
            if (ImGui::MenuItem(tr("Sunumdan çık"), nullptr, false, pages.count() <= 1)) {
                pages.presentation = false;
                pages.gridView = false;
                pages.structureModified = true;
            }
            ImGui::SetItemTooltip(pages.count() <= 1 ? tr("Belge tek görsel olarak düzenlenir; sayfa şeridi gizlenir.")
                                                     : tr("Önce tek sayfa kalacak şekilde diğer sayfaları silin."));
            if (Kui::PresentationFeature::available()) {
                if (ImGui::MenuItem(tr("Sunum ayarları..."))) pages.settingsOpen = true;
                ImGui::SetItemTooltip(tr("Slayt boyutu, arka plan müziği, sayfa sesleri, otomatik geçiş."));
                if (ImGui::MenuItem(tr("Gösterimi başlat"), "F5")) {
                    pages.showRequested = true;
                    pages.showFromCurrent = false;
                }
            } else {
                if (ImGui::MenuItem(tr("Sunum araçlarını ekle..."))) Kui::PresentationFeature::openPluginPage(*state);
                ImGui::SetItemTooltip(tr("Tam ekran gösterim, müzik, sayfa sesleri ve geçişler Sunum eklentisiyle gelir.\n"
                                      "Eklentiler sayfasını açar."));
            }
        }
        Kui::PluginUi::menuItems(Kplugin::MenuSlot::FILE, true);   // eklenti katkıları
        ImGui::Separator();
        if (ImGui::MenuItem(tr("Çalışma alanını kapat"), tr("otomatik kaydedilir"))) closeWorkspace = true;
        ImGui::EndPopup();
    }
    popMenuStyle();

    ImGui::SameLine(0.0f, 2.0f);
    menuButton(tr("Düzen"), "WorkspaceEditMenu");
    pushMenuStyle();
    if (ImGui::BeginPopup("WorkspaceEditMenu")) {
        if (ImGui::MenuItem(tr("Geri al"), "Ctrl+Z", false, state->history.canUndo)) state->tools.lastFiredAction = Kdata::InstantAction::UNDO;
        if (ImGui::MenuItem(tr("Yinele"), "Ctrl+Y", false, state->history.canRedo)) state->tools.lastFiredAction = Kdata::InstantAction::REDO;

        ImGui::Separator();

        // Seçim ve kırpma (Kdata::SelectionData / CropData doğrudan değişir; geçmiş yakalar)
        // Pano (seçim varsa yalnızca seçili alan; arka planda kes / taşı kopyala gibi davranır)
        if (ImGui::MenuItem(tr("Kopyala"), "Ctrl+C")) state->tools.lastFiredAction = Kdata::InstantAction::COPY;
        if (ImGui::MenuItem(tr("Kes"), "Ctrl+X")) state->tools.lastFiredAction = Kdata::InstantAction::CUT;
        if (ImGui::MenuItem(tr("Yapıştır (yeni katman)"), "Ctrl+V")) state->tools.lastFiredAction = Kdata::InstantAction::PASTE;
        if (ImGui::MenuItem(tr("Seçimi yeni katmana kopyala"), "Ctrl+J")) state->tools.lastFiredAction = Kdata::InstantAction::COPY_TO_LAYER;
        if (ImGui::MenuItem(tr("Seçimi yeni katmana taşı"), "Ctrl+Shift+J")) state->tools.lastFiredAction = Kdata::InstantAction::CUT_TO_LAYER;
        if (ImGui::MenuItem(tr("Seçili pikselleri sil"), "Delete", false, state->selection.hasSelection())) {
            state->tools.lastFiredAction = Kdata::InstantAction::ACTION_DELETE;
        }
        if (ImGui::MenuItem(tr("Seçimi içerikle doldur"), "Shift+Delete", false, state->selection.hasSelection())) {
            state->tools.lastFiredAction = Kdata::InstantAction::CONTENT_FILL;
        }

        ImGui::Separator();

        if (ImGui::MenuItem(tr("Tümünü seç"), "Ctrl+A")) state->selection.shapes.assign(1, Kutil::makeFullShape());
        if (ImGui::MenuItem(tr("Seçimi kaldır"), "Ctrl+D", false, state->selection.hasSelection())) state->selection.clear();
        if (ImGui::MenuItem(tr("Kırp..."), nullptr, false)) state->tools.activeCanvasTool = Kdata::CanvasTool::CROP;
        if (ImGui::MenuItem(tr("Katmanı dönüştür"), "Ctrl+T")) state->tools.activeCanvasTool = Kdata::CanvasTool::TRANSFORM;
        if (ImGui::MenuItem(tr("Kırpmayı kaldır"), nullptr, false, state->crop.isCropped())) state->crop.reset();

        ImGui::Separator();

        // Ayarlar penceresini MainUI çizer; burada yalnızca bayrak kaldırılır.
        if (ImGui::MenuItem(tr("Motor tercihleri..."))) {
            state->showPreferences = true;
        }

        Kui::PluginUi::menuItems(Kplugin::MenuSlot::EDIT, true);   // eklenti katkıları
        ImGui::EndPopup();
    }
    popMenuStyle();

    ImGui::SameLine(0.0f, 2.0f);
    menuButton(tr("Katmanlar"), "WorkspaceLayersMenu");
    pushMenuStyle();
    if (ImGui::BeginPopup("WorkspaceLayersMenu")) {
        const Kdata::LayerData& layerData = state->layers;
        const bool hasActive = layerData.hasActiveLayer();
        const Kdata::Layer* active = hasActive ? &layerData.layers[layerData.activeLayerIndex] : nullptr;
        const bool activeMovable = active != nullptr && !active->isBackground && !active->isLocked;

        if (ImGui::MenuItem(tr("Yeni katman"))) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_ADD;
        }
        if (ImGui::MenuItem(tr("Katmanı çoğalt"), nullptr, false,
                            Kui::LayerStack::canDuplicate(layerData))) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_DUPLICATE;
        }
        if (ImGui::MenuItem(tr("Katmanı sil"), nullptr, false, activeMovable)) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_DELETE;
        }
        ImGui::Separator();
        if (ImGui::MenuItem(tr("Yukarı taşı"), nullptr, false,
                            Kui::LayerStack::canMove(layerData, +1))) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_UP;
        }
        if (ImGui::MenuItem(tr("Aşağı taşı"), nullptr, false, Kui::LayerStack::canMove(layerData, -1))) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_DOWN;
        }
        ImGui::Separator();
        if (ImGui::MenuItem(tr("Grupla"), "Ctrl+G", false, active != nullptr && (active->isBackground || !active->isLocked))) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_GROUP;
        }
        if (ImGui::MenuItem(tr("Grubu çöz"), "Ctrl+Shift+G", false,
                            active != nullptr && active->type == Kdata::LayerType::GROUP && !active->isLocked)) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_UNGROUP;
        }
        if (ImGui::BeginMenu(tr("Maske"), state->layers.activeMask() != nullptr)) {
            Kui::MaskMenu::items(*state);
            ImGui::EndMenu();
        }
        ImGui::Separator();
        if (ImGui::MenuItem(tr("Fiziksel katman oluştur..."))) {
            state->editors.isoDepthCtx.editingLayerId = -1;
            state->editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
        }

        ImGui::Separator();

        // Araç çubukları: gizlenen çubuk buradan yeniden açılır.
        if (ImGui::BeginMenu(tr("Araç Çubukları"))) {
            Kdata::ToolbarVisibility& toolbars = state->editors.toolbars;
            ImGui::MenuItem(tr("Baz Bar"), nullptr, &toolbars.baseBar);
            ImGui::MenuItem(tr("Bağlam barı (aktif araç)"), nullptr, &toolbars.contextBar);
            ImGui::MenuItem(tr("Sol Araç Paneli"), nullptr, &toolbars.leftPanel);
            ImGui::MenuItem(tr("Sağ Araç Paneli"), nullptr, &toolbars.rightPanel);
            ImGui::MenuItem(tr("Özellikler"), nullptr, &toolbars.properties);
            ImGui::MenuItem(tr("Katmanlar"), nullptr, &toolbars.layers);
            ImGui::Separator();
            if (ImGui::MenuItem(tr("Tümünü göster"), nullptr, false, !toolbars.allVisible())) toolbars.showAll();
            ImGui::EndMenu();
        }

        ImGui::Separator();

        // Katmanları doğrudan merkez (state) yapıdan çekiyoruz
        if (state->layers.layers.empty()) {
            ImGui::TextDisabled(tr("Gösterilecek katman yok"));
        } else {
            for (auto it = state->layers.layers.rbegin(); it != state->layers.layers.rend(); ++it) {
                auto& layer = *it;
                const std::string itemId = layer.name + "##WorkspaceLayer" + std::to_string(layer.id);
                // boolean değeri doğrudan layer.isVisible'a bağlandı
                ImGui::MenuItem(itemId.c_str(), nullptr, &layer.isVisible);
            }
        }
        Kui::PluginUi::menuItems(Kplugin::MenuSlot::LAYERS, true);   // eklenti katkıları
        ImGui::EndPopup();
    }
    popMenuStyle();

    ImGui::SameLine(0.0f, 2.0f);
    menuButton(tr("Filtreler"), "WorkspaceFiltersMenu");
    pushMenuStyle();
    if (ImGui::BeginPopup("WorkspaceFiltersMenu")) {
        // Ayarlar seçili katmana alt öğe olarak eklenir.
        // Liste ayar kayıt defterinden: önce yerleşikler, sonra eklentilerin ayarları.
        const bool canAdjust = Kui::LayerAdjustments::canAdjust(state->layers);
        bool pluginHeader = false;
        for (const UIRegistry::AdjustmentUI_Info& tool : UIRegistry::ToolRegistry::getAdjustmentTools()) {
            if (tool.fromPlugin && !pluginHeader) {
                ImGui::Separator();
                ImGui::TextDisabled(tr("Eklentiler"));
                pluginHeader = true;
            }
            const std::string label = tool.tooltip + "##Filter_" + tool.id;
            if (ImGui::MenuItem(label.c_str(), nullptr, false, canAdjust)) Kui::LayerAdjustments::selectOrAdd(*state, tool.id);
            if (!tool.info.empty()) ImGui::SetItemTooltip("%s", tool.info.c_str());
        }

        // Ön ayarlar: içerik paketlerinin (on_ayar) getirdiği ayar dizileri.
        const std::vector<Kplugin::ContentItem> presets = Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::PRESET);
        if (!presets.empty()) {
            ImGui::Separator();
            if (ImGui::BeginMenu(tr("Ön ayarlar"), canAdjust)) {
                for (const Kplugin::ContentItem& item : presets) {
                    const std::string label = item.displayName() + "##Preset_" + item.id;
                    if (!ImGui::MenuItem(label.c_str())) continue;
                    Krender::AdjustmentPreset preset;
                    std::string error;
                    if (!Krender::AdjustmentPreset::load(item.file, preset, error)) {
                        std::cerr << "[Ön ayar] " << item.id << " okunamadı: " << error << "\n";
                    } else if (Kui::LayerAdjustments::applyPreset(*state, preset) == 0) {
                        std::cerr << "[Ön ayar] " << item.id << ": uygulanacak ayar yok (eklentisi eksik olabilir)\n";
                    }
                }
                ImGui::EndMenu();
            }
        }
        ImGui::Separator();
        const bool hasAdjustments = state->layers.hasActiveLayer() &&
                                    Kui::LayerAdjustments::hasVisible(state->layers.layers[state->layers.activeLayerIndex].adjustments);
        if (ImGui::MenuItem(tr("Ayarları LUT olarak kaydet..."), nullptr, false, hasAdjustments)) state->colorTools.exportRequested = true;
        ImGui::SetItemTooltip(tr("Seçili katmanın ayarlarını .cube dosyasına yazar; başka programlarda da kullanılır."));
        if (ImGui::MenuItem(tr("Eklentileri yönet..."))) {
            Kivilcim::UI::PreferencesPanel::requestTab(Kivilcim::UI::PreferencesPanel::PLUGINS_TAB);
            state->showPreferences = true;
        }
        if (!canAdjust) {
            ImGui::Separator();
            ImGui::TextDisabled(tr("Seçili katmana ayar uygulanamaz"));
        }
        Kui::PluginUi::menuItems(Kplugin::MenuSlot::FILTERS, true);   // eklenti katkıları
        ImGui::EndPopup();
    }
    popMenuStyle();

    ImGui::SameLine(0.0f, 2.0f);
    menuButton(tr("Araçlar"), "WorkspaceToolsMenu");
    pushMenuStyle();
    if (ImGui::BeginPopup("WorkspaceToolsMenu")) {
        if (ImGui::BeginMenu(tr("Oluştur"))) {
            if (ImGui::MenuItem(tr("Fiziksel derinlik katmanı"))) {
                state->editors.isoDepthCtx.editingLayerId = -1;
                state->editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
            }
            // Sanal ışık fiziksel katmanın derinliğini kullanır (editör yoksa bilgi verir).
            if (ImGui::MenuItem(tr("Sanal ışık"))) {
                state->editors.lightingCtx.editingLayerId = -1;
                state->editors.activeEditor = Kdata::ExclusiveEditor::LIGHTING;
            }
            ImGui::SetItemTooltip(tr("Fiziksel katmanın derinliğiyle sahneyi yeniden aydınlatır (yeni Işık katmanı)."));
            if (ImGui::MenuItem(tr("Materyal..."))) {
                state->editors.nodeGraphCtx.galleryLayerId = -1;
                state->editors.activeEditor = Kdata::ExclusiveEditor::MATERIAL_GALLERY;
            }
            ImGui::SetItemTooltip(tr("Hazır materyalleri kendi görüntünüzde gösterir; tıklanan hemen uygulanır."));
            ImGui::EndMenu();
        }
        ImGui::Separator();
        // Betik düzenleyici: çalışma alanındaki düzenlemeler betiğe çevrilir; klasöre toplu uygulanır.
        if (ImGui::MenuItem(tr("Betik düzenleyici"), nullptr, state->editors.script.open)) {
            state->editors.script.open = !state->editors.script.open;
            if (state->editors.script.open) state->editors.script.generateRequested = true;
        }
        ImGui::SetItemTooltip(tr("Düzenlemeleri Kıvılcım betiği olarak gösterir; bir klasördeki tüm görsellere uygulanabilir."));
        // Materyal grafiği: shader düğümlerini bağlayarak materyal üretir (kivilcim-nodegraph).
        if (ImGui::MenuItem(tr("Materyal düğümleri (gelişmiş)"), nullptr, state->editors.activeEditor == Kdata::ExclusiveEditor::NODE_GRAPH)) {
            state->editors.activeEditor = Kdata::ExclusiveEditor::NODE_GRAPH;
        }
        ImGui::SetItemTooltip(tr("Düğümleri bağlayarak kendi materyalinizi üretirsiniz. Hazır olanlar: Oluştur › Materyal..."));
        Kui::PluginUi::menuItems(Kplugin::MenuSlot::TOOLS, true);   // eklenti katkıları
        ImGui::EndPopup();
    }
    popMenuStyle();

    ImGui::SameLine(0.0f, 8.0f);
    Kui::SircaTheme::popFont();

    // ------------------------------------------------ belge sekmeleri (yalnızca dosya adı)
    {
        const float controlsReserve = SETTINGS_BUTTON_WIDTH * 2.0f + 1.0f + WINDOW_BUTTON_WIDTH * 3.0f + 60.0f;
        float x = ImGui::GetCursorPosX() + 10.0f;
        const float limit = displayWidth - controlsReserve;
        const float tabHeight = WORKSPACE_PANEL_HEIGHT - 14.0f;
        const float tabY = (WORKSPACE_PANEL_HEIGHT - tabHeight) * 0.5f;
        const int activeId = state->project.id;
        Kdata::DocumentTabsData& documents = state->documents;
        Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
        for (std::size_t i = 0; i < documents.tabs.size(); ++i) {
            const Kdata::DocumentTab& tab = documents.tabs[i];
            const bool active = tab.projectId == activeId;
            const float textWidth = ImGui::CalcTextSize(tab.name.c_str()).x;
            const float width = std::clamp(textWidth + 44.0f, 96.0f, 210.0f);
            if (x + width > limit) break;   // sığmayanlar gösterilmez (sekme listesi ileride kayar olur)

            ImGui::SetCursorPos(ImVec2(x, tabY));
            ImGui::PushID(tab.projectId);
            ImGui::InvisibleButton("##DocumentTab", ImVec2(width, tabHeight));
            const bool hovered = ImGui::IsItemHovered();
            const ImVec2 tabMin = ImGui::GetItemRectMin();
            const ImVec2 tabMax = ImGui::GetItemRectMax();
            const ImVec2 closeCenter(tabMax.x - 14.0f, (tabMin.y + tabMax.y) * 0.5f);
            const ImVec2 mouse = ImGui::GetIO().MousePos;
            const bool overClose = hovered && std::fabs(mouse.x - closeCenter.x) <= 8.0f && std::fabs(mouse.y - closeCenter.y) <= 8.0f;
            if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
                if (overClose) documents.closeRequest = tab.projectId;
                else if (!active) documents.switchRequest = tab.projectId;
            }
            if (ImGui::IsItemClicked(ImGuiMouseButton_Middle)) documents.closeRequest = tab.projectId;
            if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                tabMenuProject = tab.projectId;
                openTabMenu = true;   // menü sekme kimliğinin dışında açılır
            }
            if (hovered && !overClose) ImGui::SetTooltip("%s", tab.name.c_str());

            const ImVec4 background = active ? Kui::SircaTheme::withAlpha(palette.topBarHover, palette.topBarHover.w * 2.2f)
                                    : hovered ? palette.topBarHover : ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
            drawList->AddRectFilled(tabMin, tabMax, Kui::SircaTheme::u32(background), 7.0f);
            if (active) {
                drawList->AddLine(ImVec2(tabMin.x + 10.0f, tabMax.y - 1.0f), ImVec2(tabMax.x - 10.0f, tabMax.y - 1.0f),
                                  Kui::SircaTheme::u32(palette.accent), 2.0f);
            }
            const ImVec4 textColor = active ? palette.text : palette.textMuted;
            ImGui::PushClipRect(tabMin, ImVec2(tabMax.x - 26.0f, tabMax.y), true);
            drawList->AddText(ImVec2(tabMin.x + 12.0f, (tabMin.y + tabMax.y - ImGui::GetTextLineHeight()) * 0.5f),
                              Kui::SircaTheme::u32(textColor), tab.name.c_str());
            ImGui::PopClipRect();
            if (active || hovered) {
                const ImU32 cross = Kui::SircaTheme::u32(overClose ? palette.text : palette.textMuted);
                if (overClose) drawList->AddCircleFilled(closeCenter, 8.0f, Kui::SircaTheme::u32(palette.topBarHover));
                drawList->AddLine(ImVec2(closeCenter.x - 3.5f, closeCenter.y - 3.5f), ImVec2(closeCenter.x + 3.5f, closeCenter.y + 3.5f), cross, 1.4f);
                drawList->AddLine(ImVec2(closeCenter.x + 3.5f, closeCenter.y - 3.5f), ImVec2(closeCenter.x - 3.5f, closeCenter.y + 3.5f), cross, 1.4f);
            }
            if (overClose) ImGui::SetTooltip(tr("Kapat (açık değişiklikler kaydedilir)"));
            ImGui::PopID();
            x += width + 4.0f;
        }
        if (openTabMenu) {
            ImGui::OpenPopup("Belge_Menusu");
            openTabMenu = false;
        }
        pushMenuStyle();
        if (ImGui::BeginPopup("Belge_Menusu")) {
            const auto tab = std::find_if(documents.tabs.begin(), documents.tabs.end(),
                                          [this](const Kdata::DocumentTab& item) { return item.projectId == tabMenuProject; });
            if (tab != documents.tabs.end()) {
                ImGui::TextDisabled("%s", tab->name.c_str());
                ImGui::Separator();
                const bool other = tab->projectId != activeId && state->pages.valid(state->pages.activeIndex);
                if (other) {
                    const int page = state->pages.activeIndex;
                    const auto item = [&](const char* label, bool asLayer, bool linked) {
                        if (ImGui::MenuItem(label)) documents.transfer = Kdata::TransferRequest{page, tab->projectId, asLayer, linked};
                    };
                    ImGui::TextDisabled(tr("Etkin sayfayı buraya aktar"));
                    item(tr("Yeni sayfa olarak"), false, false);
                    item(tr("Yeni sayfa olarak (bağlantılı)"), false, true);
                    item(tr("Katman olarak"), true, false);
                    item(tr("Katman olarak (bağlantılı)"), true, true);
                    ImGui::Separator();
                    if (ImGui::MenuItem(tr("Bu belgeye geç"))) documents.switchRequest = tab->projectId;
                }
                if (ImGui::MenuItem(tr("Kapat"))) documents.closeRequest = tab->projectId;
            }
            ImGui::EndPopup();
        }
        popMenuStyle();
        Kui::SircaTheme::popFont();
        ImGui::SetCursorPos(ImVec2(x + 6.0f, 0.0f));
    }
    const float dragAreaStartX = ImGui::GetCursorPosX();

    // ------------------------------------------------ sağdaki kontroller
    // Windows'un kendi büyütmesi (Win+Yukarı, ekranın üstüne sürükleme) bizim büyütmemize çevrilir.
    if (glfwGetWindowAttrib(window, GLFW_MAXIMIZED) != 0) {
        glfwRestoreWindow(window);
        maximize(window);
    }
    const bool maximized = isMaximized(window);
    const float controlsWidth = SETTINGS_BUTTON_WIDTH * 2.0f + 1.0f + WINDOW_BUTTON_WIDTH * 3.0f;
    const float controlsStartX = displayWidth - controlsWidth;

    const float availableDragWidth = controlsStartX - dragAreaStartX;
    const float dragAreaWidth = availableDragWidth > 10.0f ? availableDragWidth : 10.0f;

    ImGui::SetCursorPos(ImVec2(dragAreaStartX, 0.0f));
    ImGui::InvisibleButton("WorkspaceDragArea", ImVec2(dragAreaWidth, WORKSPACE_PANEL_HEIGHT));

    // Boş bar alanına çift tıklamak pencereyi büyütür / eski boyutuna getirir.
    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0)) {
        toggleMaximize(window);
        isDragging = false;
    } else if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(0) && !maximized) {
        isDragging = true;
        double mouseX = 0.0;
        double mouseY = 0.0;
        glfwGetCursorPos(window, &mouseX, &mouseY);
        dragOffsetX = static_cast<int>(mouseX);
        dragOffsetY = static_cast<int>(mouseY);
    }

    if (isDragging && ImGui::IsMouseDown(0)) {
#ifdef _WIN32
        POINT cursorPosition;
        GetCursorPos(&cursorPosition);
        glfwSetWindowPos(window, cursorPosition.x - dragOffsetX, cursorPosition.y - dragOffsetY);
#endif
    } else {
        isDragging = false;
    }

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.topBarHover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, Kui::SircaTheme::withAlpha(palette.topBarHover, palette.topBarHover.w * 2.0f));

    // --- Açık / koyu tema ---
    ImGui::SetCursorPos(ImVec2(controlsStartX, 0.0f));
    const bool isLight = Kui::SircaTheme::mode() == Kdata::UITheme::LIGHT;
    if (barButton("##WorkspaceTheme", Icon::Contrast, SETTINGS_BUTTON_WIDTH, palette.topBarIcon)) {
        state->themeToggleRequested = true;
    }
    ImGui::SetItemTooltip(isLight ? tr("Koyu moda geç") : tr("Açık moda geç"));

    // --- Ayarlar ---
    ImGui::SameLine(0.0f, 0.0f);
    const ImVec4 settingsTint = state->showPreferences ? palette.accent : palette.topBarIcon;
    if (barButton("##WorkspaceSettings", Icon::Settings, SETTINGS_BUTTON_WIDTH, settingsTint)) {
        state->showPreferences = !state->showPreferences;
    }
    ImGui::SetItemTooltip(tr("Ayarlar"));

    // Ayarlar ile pencere butonları arasındaki ince ayraç
    ImGui::SameLine(0.0f, 0.0f);
    const ImVec2 separatorPos = ImGui::GetCursorScreenPos();
    drawList->AddLine(
        ImVec2(separatorPos.x, minPos.y + 12.0f),
        ImVec2(separatorPos.x, minPos.y + WORKSPACE_PANEL_HEIGHT - 12.0f),
        Kui::SircaTheme::u32(palette.border)
    );
    ImGui::Dummy(ImVec2(1.0f, WORKSPACE_PANEL_HEIGHT));

    // --- Küçült / Büyüt / Kapat ---
    ImGui::SameLine(0.0f, 0.0f);
    if (barButton("##WorkspaceMinimize", Icon::Window_Minimize, WINDOW_BUTTON_WIDTH, palette.topBarIcon)) {
        glfwIconifyWindow(window);
    }
    ImGui::SetItemTooltip(tr("Küçült"));

    ImGui::SameLine(0.0f, 0.0f);
    if (barButton("##WorkspaceMaximize", maximized ? Icon::Window_Restore : Icon::Window_Maximize,
                  WINDOW_BUTTON_WIDTH, palette.topBarIcon)) {
        toggleMaximize(window);
    }
    ImGui::SetItemTooltip(maximized ? tr("Eski boyut") : tr("Büyüt"));

    ImGui::PopStyleColor(2);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.9f, 0.1f, 0.15f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.7f, 0.1f, 0.1f, 1.0f));

    ImGui::SameLine(0.0f, 0.0f);
    const bool closeButtonClicked = barButton("##WorkspaceClose", Icon::Window_Close, WINDOW_BUTTON_WIDTH, palette.topBarIcon);
    ImGui::SetItemTooltip(tr("Çalışma alanını kapat"));

    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar();

    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(5);

    return closeButtonClicked || closeWorkspace;
}

float WorkspaceTopPanel::getPanelHeight() {
    return WORKSPACE_PANEL_HEIGHT;
}
