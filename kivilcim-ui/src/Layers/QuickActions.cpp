#include "Layers/QuickActions.h"

#include "Dialogs/SubjectDialog.h"
#include "Layers/LayerStylePanel.h"
#include "Layers/ToolboxIconButton.h"
#include "Platform/Locale.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "Theme/SircaTheme.h"
#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float TILE_HEIGHT = 74.0f;
constexpr float MIN_TILE_WIDTH = 92.0f;
constexpr float SPACING = 6.0f;
constexpr float ICON_SIDE = 22.0f;
constexpr float FIRST_BLUR = 16.0f;         // kuşun "arka planı bulanıklaştır"daki değeri

struct Tile {
    Icon icon;
    const char* label;
    const char* info;
    bool enabled;
    std::function<void()> action;
};

// Etiketi düğmenin altına ortalar; sığmazsa sözcükten bölüp iki satıra yazar.
void drawLabel(ImDrawList* drawList, const std::string& text, const ImVec2& min, const ImVec2& max, ImU32 color) {
    const float width = max.x - min.x - 8.0f;
    std::vector<std::string> lines(1);
    for (std::size_t at = 0; at < text.size();) {
        const std::size_t space = std::min(text.find(' ', at), text.size());
        const std::string word = text.substr(at, space - at);
        const std::string joined = lines.back().empty() ? word : lines.back() + " " + word;
        if (ImGui::CalcTextSize(joined.c_str()).x <= width || lines.back().empty()) lines.back() = joined;
        else lines.push_back(word);
        at = space + 1;
    }
    const float lineHeight = ImGui::GetTextLineHeight();
    float y = min.y + 9.0f + ICON_SIDE + 5.0f + (lines.size() == 1 ? lineHeight * 0.5f : 0.0f);
    ImGui::PushClipRect(min, max, true);
    for (const std::string& line : lines) {
        drawList->AddText(ImVec2(std::floor((min.x + max.x - ImGui::CalcTextSize(line.c_str()).x) * 0.5f), y), color, line.c_str());
        y += lineHeight;
    }
    ImGui::PopClipRect();
}

} // namespace

void QuickActions::render(Kdata::WorkspaceStateData& state) {
    const ThemePalette& palette = SircaTheme::palette();
    const Kdata::LayerData& layers = state.layers;
    std::vector<Tile> tiles;
    const auto tool = [&](Icon icon, const char* label, const char* info, Kdata::CanvasTool value) {
        tiles.push_back({icon, label, info, true, [&state, value] { state.tools.activeCanvasTool = value; }});
    };
    const auto fire = [&](Icon icon, const char* label, const char* info, Kdata::InstantAction value, bool enabled) {
        tiles.push_back({icon, label, info, enabled, [&state, value] { state.tools.lastFiredAction = value; }});
    };

    if (layers.hasActiveLayer()) {
        const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
        const bool image = layer.isBackground || layer.type == Kdata::LayerType::PIXEL;
        if (image) {
            const bool canAdjust = LayerAdjustments::canAdjust(layers);
            tiles.push_back({Icon::Erase, tr("Arka planı sil"), tr("Konuyu maskeli yeni bir katmana alır; özgün katman gizlenir, silinmez."),
                             SubjectDialog::canRemoveBackground(layers), [&state] { SubjectDialog::request(state, Kdata::SubjectAction::REMOVE_BACKGROUND); }});
            tiles.push_back({Icon::Select_Region_Free, tr("Konuyu seç"), tr("Görüntünün ana konusunu (kişi, ürün, hayvan…) yapay zekâ ile seçer."), true,
                             [&state] { SubjectDialog::request(state, Kdata::SubjectAction::SELECT); }});
            tiles.push_back({Icon::Magic_Wand, tr("Otomatik düzelt"), tr("Işığı ve rengi görüntünün ölçümüne göre düzeltir."), canAdjust, [&state] {
                                 state.assistant.featureRequest = "otomatik";
                                 state.assistant.openRequested = true;
                             }});
            tiles.push_back({Icon::Blur, tr("Arka planı bulanıklaştır"), tr("Uzaktaki yerleri derinliğe göre bulanıklaştırır; gücü ve odağı sonra seçilir."), canAdjust, [&state] {
                                 if (!LayerAdjustments::selectOrAdd(state, Krender::AdjustmentIds::DEPTH_BLUR)) return;
                                 Kdata::LayerAdjustment* adjustment = LayerAdjustments::findActive(state.layers);
                                 const Krender::AdjustmentDefinition* definition = adjustment != nullptr ? LayerAdjustments::definition(*adjustment) : nullptr;
                                 if (definition == nullptr || definition->parameters.empty()) return;
                                 const std::string& key = definition->parameters.front().key;
                                 if (adjustment->value(key, 0.0f) == 0.0f) adjustment->setValue(key, FIRST_BLUR);
                             }});
            tool(Icon::Healing, tr("Leke sil"), tr("Lekenin ya da istenmeyen küçük şeyin üstünden geçin."), Kdata::CanvasTool::HEAL);
            tool(Icon::Crop, tr("Kırp"), tr("Tuvali seçilen alana göre kırpar."), Kdata::CanvasTool::CROP);
        } else if (layer.type == Kdata::LayerType::TEXT) {
            tool(Icon::Text, tr("Yazıyı düzenle"), tr("Yazıya tıklayıp değiştirin; yazı tipi ve renk bu panelde açılır."), Kdata::CanvasTool::TEXT);
        } else if (layer.type == Kdata::LayerType::SHAPE) {
            tool(Icon::Square, tr("Şekli düzenle"), tr("Şeklin noktalarını, rengini ve çizgisini değiştirin."), Kdata::CanvasTool::SHAPES);
        } else if (layer.type == Kdata::LayerType::SMART) {
            fire(Icon::Import, tr("İçeriğini değiştir"), tr("Yeri, maskesi ve ayarları kalır, yalnızca görsel değişir."), Kdata::InstantAction::LAYER_REPLACE_CONTENT, !layer.isLocked);
            fire(Icon::Brush, tr("Pikselleştir"), tr("Üstüne boyanabilen piksel katmanına çevirir."), Kdata::InstantAction::LAYER_RASTERIZE, !layer.isLocked);
        } else if (layer.type == Kdata::LayerType::LIGHT) {
            const int id = layer.id;
            tiles.push_back({Icon::Light, tr("Işıkları düzenle"), tr("Işık düzenleyicisini açar."), !layer.isLocked, [&state, id] {
                                 state.editors.lightingCtx.editingLayerId = id;
                                 state.editors.lightingCtx.preset.clear();
                                 state.editors.activeEditor = Kdata::ExclusiveEditor::LIGHTING;
                             }});
        } else if (layer.type == Kdata::LayerType::GROUP) {
            fire(Icon::Layer_Delete, tr("Grubu çöz"), tr("Grubu kaldırır, katmanlar kalır."), Kdata::InstantAction::LAYER_UNGROUP, !layer.isLocked);
        }
        if (Kdata::canStyle(layer)) {
            tiles.push_back({Icon::Magic_Wand, tr("Stil ver"), tr("Gölge, kontur, ışıma, kabartma ve neon; her an değiştirilebilir."), !layer.isLocked,
                             [&state] { LayerStylePanel::open(state); }});
        }
        if (layer.type != Kdata::LayerType::LIGHT && layer.type != Kdata::LayerType::ADJUSTMENT) {
            tool(Icon::Transform, tr("Dönüştür"), tr("Büyütür, küçültür, döndürür ve büker (Ctrl+T)."), Kdata::CanvasTool::TRANSFORM);
        }
        if (image) tool(Icon::Text, tr("Yazı ekle"), tr("Yazmak için görüntüye tıklayın."), Kdata::CanvasTool::TEXT);
        else fire(Icon::Layer_Duplicate, tr("Katmanı çoğalt"), tr("Katmanın bir kopyasını üstüne ekler."), Kdata::InstantAction::LAYER_DUPLICATE, LayerStack::canDuplicate(layers));
    }
    tiles.push_back({Icon::Search, tr("Komut ara"), tr("Programdaki her şeyi adıyla bulur (Ctrl+K)."), true, [&state] { state.editors.commandSearchRequested = true; }});

    // Alçak pencerede panel içinde kayar.
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::BeginChild("QuickActions", ImVec2(0.0f, 0.0f));
    ImGui::PopStyleVar();
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(SPACING, SPACING));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 9.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
    const float available = ImGui::GetContentRegionAvail().x;
    const int columns = std::clamp(static_cast<int>((available + SPACING) / (MIN_TILE_WIDTH + SPACING)), 1, 3);
    const float width = std::floor((available - SPACING * static_cast<float>(columns - 1)) / static_cast<float>(columns));
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const Tile* pressed = nullptr;
    SircaTheme::pushFont(FontRole::SMALL);
    for (std::size_t i = 0; i < tiles.size(); ++i) {
        const Tile& tile = tiles[i];
        if (i % static_cast<std::size_t>(columns) != 0) ImGui::SameLine();
        ImGui::PushID(static_cast<int>(i));
        ImGui::BeginDisabled(!tile.enabled);
        if (ImGui::Button("##QuickAction", ImVec2(width, TILE_HEIGHT))) pressed = &tile;
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", tile.info);
        const ImVec2 min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
        const float left = std::floor((min.x + max.x - ICON_SIDE) * 0.5f);
        ToolboxUI::drawIcon(drawList, tile.icon, ImVec2(left, min.y + 9.0f), ImVec2(left + ICON_SIDE, min.y + 9.0f + ICON_SIDE),
                            SircaTheme::u32(tile.enabled ? palette.accent : palette.textFaint));
        drawLabel(drawList, tile.label, min, max, SircaTheme::u32(tile.enabled ? palette.text : palette.textFaint));
        ImGui::PopID();
    }
    SircaTheme::popFont();
    ImGui::PopStyleVar(3);
    ImGui::EndChild();
    if (pressed != nullptr) pressed->action();
}

} // namespace Kui
