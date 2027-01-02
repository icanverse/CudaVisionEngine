#include "Plugins/PluginUi.h"
#include "Layers/MenuCommands.h"

#include "Platform/Locale.h"
#include "Plugin/PluginRegistry.h"
#include "Plugin/ScriptHost.h"
#include "Plugins/PluginIcons.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"
#include "imgui.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>

namespace Kui {
namespace PluginUi {

namespace {

const std::pair<const char*, Icon> ICON_NAMES[] = {
    {"Copy", Icon::Copy},
    {"Delete", Icon::Delete},
    {"Folder", Icon::Folder},
    {"Download", Icon::Download},
    {"Export", Icon::Export},
    {"File", Icon::File},
    {"Horizontal_3_Dot", Icon::Horizontal_3_Dot},
    {"Import", Icon::Import},
    {"Recently", Icon::Recently},
    {"Save", Icon::Save},
    {"Oversave", Icon::Oversave},
    {"Share", Icon::Share},
    {"Star", Icon::Star},
    {"Upload", Icon::Upload},
    {"Vertical_3_Dot", Icon::Vertical_3_Dot},
    {"Undo", Icon::Undo},
    {"Redo", Icon::Redo},
    {"Turn_Left", Icon::Turn_Left},
    {"Turn_Right", Icon::Turn_Right},
    {"Zoom_In", Icon::Zoom_In},
    {"Zoom_Out", Icon::Zoom_Out},
    {"Mirror_Horizontal", Icon::Mirror_Horizontal},
    {"Mirror_Vertical", Icon::Mirror_Vertical},
    {"Circle", Icon::Circle},
    {"Line", Icon::Line},
    {"Square", Icon::Square},
    {"Vector", Icon::Vector},
    {"Erase", Icon::Erase},
    {"Text_Size", Icon::Text_Size},
    {"Text_Color", Icon::Text_Color},
    {"Brush", Icon::Brush},
    {"Color", Icon::Color},
    {"Crop", Icon::Crop},
    {"Move", Icon::Move},
    {"Select_Region_Free", Icon::Select_Region_Free},
    {"Select_Region_Rectangle", Icon::Select_Region_Rectangle},
    {"Text", Icon::Text},
    {"Contrast", Icon::Contrast},
    {"Temperature", Icon::Temperature},
    {"Layers_toDown", Icon::Layers_toDown},
    {"Layers", Icon::Layers},
    {"Layers_Add", Icon::Layers_Add},
    {"Lock", Icon::Lock},
    {"Union", Icon::Union},
    {"Visible", Icon::Visible},
    {"Hidden", Icon::Hidden},
    {"Unlock", Icon::Unlock},
    {"Accept", Icon::Accept},
    {"Cancel", Icon::Cancel},
    {"Adjustment", Icon::Adjustment},
    {"Hue_Saturation", Icon::Hue_Saturation},
    {"Exposure", Icon::Exposure},
    {"Shadows_Highlights", Icon::Shadows_Highlights},
    {"Blur", Icon::Blur},
    {"Sharpen", Icon::Sharpen},
    {"Select_New", Icon::Select_New},
    {"Select_Add", Icon::Select_Add},
    {"Select_Subtract", Icon::Select_Subtract},
    {"Select_Intersect", Icon::Select_Intersect},
    {"Align_Left", Icon::Align_Left},
    {"Align_Center", Icon::Align_Center},
    {"Align_Right", Icon::Align_Right},
    {"Bold", Icon::Bold},
    {"Italic", Icon::Italic},
    {"Shape_Stroke", Icon::Shape_Stroke},
    {"Shape_Fill", Icon::Shape_Fill},
    {"Magic_Wand", Icon::Magic_Wand},
    {"Scale", Icon::Scale},
    {"Window_Close", Icon::Window_Close},
    {"Window_Minimize", Icon::Window_Minimize},
    {"Window_Maximize", Icon::Window_Maximize},
    {"Window_Restore", Icon::Window_Restore},
    {"Settings", Icon::Settings},
    {"Menu", Icon::Menu},
    {"Home", Icon::Home},
    {"Search", Icon::Search},
    {"Info", Icon::Info},
    {"Help", Icon::Help},
    {"Warning", Icon::Warning},
    {"Error", Icon::Error},
    {"Notification", Icon::Notification},
    {"User", Icon::User},
    {"Fullscreen", Icon::Fullscreen},
    {"Fullscreen_Exit", Icon::Fullscreen_Exit},
    {"Pin", Icon::Pin},
    {"Panel_Left", Icon::Panel_Left},
    {"Panel_Right", Icon::Panel_Right},
    {"Keyboard", Icon::Keyboard},
    {"Globe", Icon::Globe},
    {"Add", Icon::Add},
    {"Remove", Icon::Remove},
    {"Chevron_Up", Icon::Chevron_Up},
    {"Chevron_Down", Icon::Chevron_Down},
    {"Chevron_Left", Icon::Chevron_Left},
    {"Chevron_Right", Icon::Chevron_Right},
    {"Arrow_Up", Icon::Arrow_Up},
    {"Arrow_Down", Icon::Arrow_Down},
    {"Arrow_Left", Icon::Arrow_Left},
    {"Arrow_Right", Icon::Arrow_Right},
    {"Refresh", Icon::Refresh},
    {"Filter", Icon::Filter},
    {"Sort", Icon::Sort},
    {"Link", Icon::Link},
    {"Unlink", Icon::Unlink},
    {"New_File", Icon::New_File},
    {"Open", Icon::Open},
    {"Print", Icon::Print},
    {"Duplicate", Icon::Duplicate},
    {"Rename", Icon::Rename},
    {"Image_File", Icon::Image_File},
    {"Video_File", Icon::Video_File},
    {"Scene_File", Icon::Scene_File},
    {"Project", Icon::Project},
    {"Cut", Icon::Cut},
    {"Paste", Icon::Paste},
    {"Select_All", Icon::Select_All},
    {"Deselect", Icon::Deselect},
    {"Invert_Selection", Icon::Invert_Selection},
    {"Lasso_Polygon", Icon::Lasso_Polygon},
    {"Quick_Select", Icon::Quick_Select},
    {"Transform", Icon::Transform},
    {"Rotate_Free", Icon::Rotate_Free},
    {"Group", Icon::Group},
    {"Ungroup", Icon::Ungroup},
    {"Bring_Front", Icon::Bring_Front},
    {"Send_Back", Icon::Send_Back},
    {"Align_Top", Icon::Align_Top},
    {"Align_Middle", Icon::Align_Middle},
    {"Align_Bottom", Icon::Align_Bottom},
    {"Grid", Icon::Grid},
    {"Ruler", Icon::Ruler},
    {"Guides", Icon::Guides},
    {"Snap", Icon::Snap},
    {"Zoom_Fit", Icon::Zoom_Fit},
    {"Zoom_Actual", Icon::Zoom_Actual},
    {"Hand", Icon::Hand},
    {"Compare", Icon::Compare},
    {"Histogram", Icon::Histogram},
    {"Navigator", Icon::Navigator},
    {"Crosshair", Icon::Crosshair},
    {"Pencil", Icon::Pencil},
    {"Pen", Icon::Pen},
    {"Swatches", Icon::Swatches},
    {"Paint_Bucket", Icon::Paint_Bucket},
    {"Gradient", Icon::Gradient},
    {"Clone_Stamp", Icon::Clone_Stamp},
    {"Healing", Icon::Healing},
    {"Smudge", Icon::Smudge},
    {"Dodge", Icon::Dodge},
    {"Burn", Icon::Burn},
    {"Sponge", Icon::Sponge},
    {"Liquify", Icon::Liquify},
    {"Perspective", Icon::Perspective},
    {"Measure", Icon::Measure},
    {"Straighten", Icon::Straighten},
    {"Red_Eye", Icon::Red_Eye},
    {"Brightness", Icon::Brightness},
    {"Saturation", Icon::Saturation},
    {"Vibrance", Icon::Vibrance},
    {"Levels", Icon::Levels},
    {"Curves", Icon::Curves},
    {"Color_Balance", Icon::Color_Balance},
    {"Gamma", Icon::Gamma},
    {"Invert", Icon::Invert},
    {"Grayscale", Icon::Grayscale},
    {"Threshold", Icon::Threshold},
    {"Posterize", Icon::Posterize},
    {"Vignette", Icon::Vignette},
    {"Noise", Icon::Noise},
    {"Denoise", Icon::Denoise},
    {"Edge_Detect", Icon::Edge_Detect},
    {"Emboss", Icon::Emboss},
    {"Retinex", Icon::Retinex},
    {"Lut_3D", Icon::Lut_3D},
    {"Color_Space", Icon::Color_Space},
    {"Color_Isolate", Icon::Color_Isolate},
    {"Color_Replace", Icon::Color_Replace},
    {"Lens_Flare", Icon::Lens_Flare},
    {"Layer_Up", Icon::Layer_Up},
    {"Layer_Delete", Icon::Layer_Delete},
    {"Layer_Duplicate", Icon::Layer_Duplicate},
    {"Layer_Merge", Icon::Layer_Merge},
    {"Mask", Icon::Mask},
    {"Blend_Mode", Icon::Blend_Mode},
    {"Opacity", Icon::Opacity},
    {"Adjustment_Layer", Icon::Adjustment_Layer},
    {"Optical_Flow", Icon::Optical_Flow},
    {"Depth_Map", Icon::Depth_Map},
    {"Scene_3D", Icon::Scene_3D},
    {"Material", Icon::Material},
    {"Light", Icon::Light},
    {"Camera", Icon::Camera},
    {"Particles", Icon::Particles},
    {"Node_Graph", Icon::Node_Graph},
    {"Shader", Icon::Shader},
    {"Play", Icon::Play},
    {"Pause", Icon::Pause},
    {"Stop", Icon::Stop},
    {"Record", Icon::Record},
    {"Gpu", Icon::Gpu},
    {"Text_Font", Icon::Text_Font},
    {"Text_Underline", Icon::Text_Underline},
    {"Text_Strike", Icon::Text_Strike},
    {"Text_Outline", Icon::Text_Outline},
    {"Text_Shadow", Icon::Text_Shadow},
    {"Text_Spacing", Icon::Text_Spacing}
};

std::string lower(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

// Kare başına önbellek: noktaya göre görünür öğeler.
struct Cache {
    int frame = -1;
    std::map<Kplugin::UiPoint, std::vector<Kplugin::UiItem>> byPoint;
    std::vector<Kplugin::UiItem> everything;
};

Cache& cache() {
    static Cache state;
    const int frame = ImGui::GetCurrentContext() != nullptr ? ImGui::GetFrameCount() : 0;
    if (state.frame != frame) {
        state.frame = frame;
        state.byPoint.clear();
        state.everything.clear();
        for (Kplugin::UiItem& item : Kplugin::UiContributionRegistry::all()) {
            if (!Kplugin::ScriptHost::isLoaded(item.pluginId)) continue;   // hatalı / yüklenmemiş eklenti gizlenir
            state.byPoint[item.point].push_back(item);
            state.everything.push_back(std::move(item));
        }
    }
    return state;
}

// Kaydırıcı sürüklenirken değer yalnızca ekranda değişir; fare bırakılınca kaydedilir ve işlem çağrılır.
struct PendingValue {
    std::string itemId;
    std::string key;
    double number = 0.0;
};
std::vector<PendingValue>& pendingValues() {
    static std::vector<PendingValue> values;
    return values;
}
std::map<std::string, std::string>& textBuffers() {
    static std::map<std::string, std::string> buffers;
    return buffers;
}

// Kaydırıcı değeri biçimin ondalık hassasiyetine yuvarlanır ("%.2f" → 2 basamak; float kalıntısı betiğe gitmesin).
double roundToFormat(double value, const std::string& format) {
    int decimals = 3;
    const std::size_t dot = format.find("%.");
    if (dot != std::string::npos && dot + 2 < format.size() && std::isdigit(static_cast<unsigned char>(format[dot + 2]))) {
        decimals = format[dot + 2] - '0';
    }
    const double scale = std::pow(10.0, decimals);
    return std::round(value * scale) / scale;
}

void commit(const Kplugin::UiItem& item, const Kplugin::PanelControl& control, double number, const std::string& text, bool isText) {
    Kplugin::ScriptHost::writeSetting(item.pluginId, control.key, number, text, isText, true);
    if (control.procedure.empty()) return;
    call(item, control.procedure, {isText ? Kscript::ScriptArgument::ofText(text) : Kscript::ScriptArgument::ofNumber(number)});
}

} // namespace

const std::vector<Kplugin::UiItem>& visible(Kplugin::UiPoint point) {
    static const std::vector<Kplugin::UiItem> empty;
    Cache& state = cache();
    const auto it = state.byPoint.find(point);
    return it == state.byPoint.end() ? empty : it->second;
}

const Kplugin::UiItem* find(const std::string& itemId) {
    if (itemId.empty()) return nullptr;
    for (const Kplugin::UiItem& item : cache().everything) {
        if (item.id == itemId) return &item;
    }
    return nullptr;
}

unsigned int texture(const Kplugin::UiItem& item) {
    return item.iconFile.empty() ? 0u : PluginIcons::texture(item.iconFile);
}

Icon icon(const Kplugin::UiItem& item) {
    const std::string wanted = lower(item.iconName);
    for (const auto& [name, value] : ICON_NAMES) {
        if (lower(name) == wanted) return value;
    }
    return Icon::Node_Graph;
}

bool isKnownIconName(const std::string& name) {
    const std::string wanted = lower(name);
    return std::any_of(std::begin(ICON_NAMES), std::end(ICON_NAMES), [&](const auto& entry) { return lower(entry.first) == wanted; });
}

std::string pluginName(const Kplugin::UiItem& item) {
    const auto plugin = Kplugin::PluginRegistry::find(item.pluginId);
    return plugin ? plugin->manifest.displayName() : item.pluginId;
}

bool call(const Kplugin::UiItem& item, const std::string& procedure, std::vector<Kscript::ScriptArgument> arguments,
          std::vector<std::string> allowedPaths) {
    if (procedure.empty()) return false;
    return Kplugin::ScriptHost::call(item.pluginId, procedure, std::move(arguments), std::move(allowedPaths));
}

bool hasMenuItems(Kplugin::MenuSlot slot) {
    const auto items = visible(Kplugin::UiPoint::MENU);
    return std::any_of(items.begin(), items.end(), [slot](const Kplugin::UiItem& item) { return item.menu == slot; });
}

void menuItems(Kplugin::MenuSlot slot, bool documentOpen) {
    for (const Kplugin::UiItem& item : visible(Kplugin::UiPoint::MENU)) {
        if (item.menu != slot) continue;
        const std::string label = item.displayName() + "##" + item.id;
        if (Menu::item(label.c_str(), nullptr, false, documentOpen)) call(item, item.procedure);
        if (const auto plugin = Kplugin::PluginRegistry::find(item.pluginId)) {
            Menu::tooltip(Kcore::tr("Eklenti: %s"), plugin->manifest.displayName().c_str());
        }
    }
}

void panel(const Kplugin::UiItem& item) {
    const ThemePalette& palette = SircaTheme::palette();

    // Başlık: ikon + ad + eklenti adı
    {
        const float side = 22.0f;
        const ImVec2 min = ImGui::GetCursorScreenPos();
        PluginIcons::draw(ImGui::GetWindowDrawList(), texture(item), icon(item), min, ImVec2(min.x + side, min.y + side),
                          SircaTheme::u32(palette.iconTint));
        ImGui::Dummy(ImVec2(side, side));
        ImGui::SameLine(0.0f, 8.0f);
        ImGui::BeginGroup();
        SircaTheme::pushFont(FontRole::MEDIUM);
        ImGui::TextUnformatted(item.displayName().c_str());
        SircaTheme::popFont();
        if (const auto plugin = Kplugin::PluginRegistry::find(item.pluginId)) {
            ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
            ImGui::Text(Kcore::tr("Eklenti: %s"), plugin->manifest.displayName().c_str());
            ImGui::PopStyleColor();
        }
        ImGui::EndGroup();
        ImGui::Dummy(ImVec2(0.0f, 6.0f));
    }

    // Bırakılmış kaydırıcılar
    std::vector<PendingValue>& pending = pendingValues();
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        for (const PendingValue& value : pending) {
            if (value.itemId != item.id) continue;
            for (const Kplugin::PanelControl& control : item.controls) {
                if (control.key == value.key) commit(item, control, roundToFormat(value.number, control.format), {}, false);
            }
        }
        pending.erase(std::remove_if(pending.begin(), pending.end(), [&](const PendingValue& value) { return value.itemId == item.id; }),
                      pending.end());
    }

    for (const Kplugin::PanelControl& control : item.controls) {
        ImGui::PushID(control.key.c_str());
        const std::string& name = control.displayName();
        double number = control.defaultNumber;
        std::string text = control.defaultText;
        bool isText = control.kind == Kplugin::ControlKind::TEXT;
        Kplugin::ScriptHost::readSetting(item.pluginId, control.key, number, text, isText);

        switch (control.kind) {
            case Kplugin::ControlKind::SLIDER: {
                const auto waiting = std::find_if(pending.begin(), pending.end(), [&](const PendingValue& value) {
                    return value.itemId == item.id && value.key == control.key;
                });
                float value = static_cast<float>(waiting != pending.end() ? waiting->number : number);
                SircaWidgets::SliderOptions options;
                options.resetValue = static_cast<float>(control.defaultNumber);
                if (SircaWidgets::propertySlider(name.c_str(), "##deger", &value, static_cast<float>(control.minimum),
                                                 static_cast<float>(control.maximum), control.format.c_str(), options)) {
                    if (waiting != pending.end()) waiting->number = value;
                    else pending.push_back({item.id, control.key, value});
                }
                break;
            }
            case Kplugin::ControlKind::TOGGLE: {
                bool on = number != 0.0;
                if (SircaWidgets::toggle(name.c_str(), &on)) commit(item, control, on ? 1.0 : 0.0, {}, false);
                break;
            }
            case Kplugin::ControlKind::TEXT: {
                ImGui::TextColored(palette.textMuted, "%s", name.c_str());
                const std::string bufferKey = item.id + "/" + control.key;
                std::map<std::string, std::string>& buffers = textBuffers();
                auto found = buffers.find(bufferKey);
                if (found == buffers.end()) found = buffers.emplace(bufferKey, text).first;
                char buffer[256];
                std::snprintf(buffer, sizeof(buffer), "%s", found->second.c_str());
                ImGui::SetNextItemWidth(-1.0f);
                if (ImGui::InputText("##metin", buffer, sizeof(buffer))) found->second = buffer;
                if (ImGui::IsItemDeactivatedAfterEdit()) commit(item, control, 0.0, found->second, true);
                if (!ImGui::IsItemActive() && found->second != text && !ImGui::IsItemDeactivatedAfterEdit()) found->second = text;
                break;
            }
            case Kplugin::ControlKind::BUTTON:
                if (ImGui::Button(name.c_str(), ImVec2(-1.0f, 0.0f))) call(item, control.procedure);
                break;
        }
        ImGui::PopID();
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
    }
}

} // namespace PluginUi
} // namespace Kui
