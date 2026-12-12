#include "Layers/QuickLayersToolbox.h"
#include "Layers/QuickInspectorToolbox.h"
#include "Layers/ToolboxIconButton.h"
#include "Theme/SircaTheme.h"
#include "imgui.h"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr float ROW_HEIGHT = 44.0f;
constexpr float PROPERTIES_HEIGHT = 84.0f;

const char* BLEND_MODE_NAMES[] = { "Normal", "Çarp", "Ekran", "Kaplama" };

// Katman eylemlerinin geçerli olup olmadığı (LayerStack ile aynı kurallar).
bool canDelete(const Kdata::LayerData& layers) {
    if (!layers.hasActiveLayer()) return false;
    const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    return !layer.isBackground && !layer.isLocked;
}

bool canDuplicate(const Kdata::LayerData& layers) {
    return layers.hasActiveLayer() && layers.layers[layers.activeLayerIndex].type != Kdata::LayerType::DEPTH;
}

bool canMove(const Kdata::LayerData& layers, int direction) {
    if (!layers.hasActiveLayer()) return false;
    const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    if (layer.isBackground || layer.isLocked) return false;
    const int target = layers.activeLayerIndex + direction;
    return target >= 1 && target < static_cast<int>(layers.layers.size());
}

void openDepthEditor(Kdata::WorkspaceStateData* state, int layerId) {
    state->editors.isoDepthCtx.editingLayerId = layerId;
    state->editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
}

} // namespace

QuickLayersToolbox::QuickLayersToolbox() {
    availableTools = {
        {Kdata::InstantAction::LAYER_ADD,       "KatmanEkle##Layers",  Icon::Layers_Add,      "Yeni katman"},
        {Kdata::InstantAction::LAYER_DUPLICATE, "Cogalt##Layers",      Icon::Layer_Duplicate, "Katmanı çoğalt"},
        {Kdata::InstantAction::LAYER_UP,        "Yukari##Layers",      Icon::Layer_Up,        "Yukarı taşı"},
        {Kdata::InstantAction::LAYER_DOWN,      "Asagi##Layers",       Icon::Layers_toDown,   "Aşağı taşı"},
        {Kdata::InstantAction::LAYER_DELETE,    "Sil##Layers",         Icon::Layer_Delete,    "Katmanı sil"}
    };
}

QuickLayersToolbox::~QuickLayersToolbox() = default;

float QuickLayersToolbox::getPanelTop() {
    return QuickInspectorToolbox::getPanelTop() + QuickInspectorToolbox::getPanelHeight() + ToolboxUI::PANEL_MARGIN;
}

void QuickLayersToolbox::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    if (!state) return;

    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    const float panelWidth = getPanelWidth();
    const float panelTop = getPanelTop();
    const float requestedHeight = displayHeight - panelTop - ToolboxUI::PANEL_MARGIN;
    const float panelHeight = requestedHeight > 260.0f ? requestedHeight : 260.0f;
    const float iconSide = ToolboxUI::iconSide(displayHeight) - 2.0f;

    ImGui::SetCursorPos(ImVec2(displayWidth - panelWidth - ToolboxUI::PANEL_MARGIN, panelTop));
    ToolboxUI::pushDockedPanelStyle();

    ImGui::BeginChild(
        "LayersPanel",
        ImVec2(panelWidth, panelHeight),
        ImGuiChildFlags_Borders,
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse
    );

    // Başlık solda, araç çubuğu sağda
    Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::AlignTextToFramePadding();
    ImGui::Text("KATMANLAR  %d", static_cast<int>(state->layers.layers.size()));
    ImGui::PopStyleColor();
    Kui::SircaTheme::popFont();

    renderToolbar(state, iconSide);

    ImGui::Separator();
    ImGui::Dummy(ImVec2(0.0f, 2.0f));

    const float listHeight = ImGui::GetContentRegionAvail().y - PROPERTIES_HEIGHT;
    renderLayerList(state, listHeight > 80.0f ? listHeight : 80.0f);

    renderLayerProperties(state);

    ImGui::EndChild();
    ToolboxUI::popDockedPanelStyle();
}

void QuickLayersToolbox::renderToolbar(Kdata::WorkspaceStateData* state, float iconSide) {
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4.0f, 4.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, ToolboxUI::BUTTON_ROUNDING);

    const float spacing = ToolboxUI::ITEM_SPACING;
    const float buttonWidth = iconSide + 8.0f;
    const float totalWidth =
        buttonWidth * static_cast<float>(availableTools.size()) +
        spacing * static_cast<float>(availableTools.size() - 1);

    // Sağa yasla (başlık ile aynı satır)
    ImGui::SameLine(ImGui::GetContentRegionMax().x - totalWidth);

    const Kdata::LayerData& layers = state->layers;

    for (std::size_t i = 0; i < availableTools.size(); ++i) {
        const Tool& tool = availableTools[i];

        bool enabled = true;
        switch (tool.actionId) {
            case Kdata::InstantAction::LAYER_DUPLICATE: enabled = canDuplicate(layers); break;
            case Kdata::InstantAction::LAYER_DELETE:    enabled = canDelete(layers); break;
            case Kdata::InstantAction::LAYER_UP:        enabled = canMove(layers, +1); break;
            case Kdata::InstantAction::LAYER_DOWN:      enabled = canMove(layers, -1); break;
            default: break;
        }

        ImGui::BeginDisabled(!enabled);
        if (ToolboxUI::toolButton(tool.name.c_str(), tool.icon, iconSide, false, tool.tooltip.c_str())) {
            // Yapısal işlem LayerStack'e bırakılır (bir sonraki karede işlenir).
            state->tools.lastFiredAction = tool.actionId;
        }
        ImGui::EndDisabled();

        if (i + 1 < availableTools.size()) ImGui::SameLine(0.0f, spacing);
    }

    ImGui::PopStyleVar(3);
}

void QuickLayersToolbox::renderLayerList(Kdata::WorkspaceStateData* state, float listHeight) {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));

    ImGui::BeginChild("LayersScrollableList", ImVec2(0.0f, listHeight), ImGuiChildFlags_None, ImGuiWindowFlags_None);

    if (state->layers.layers.empty()) {
        ImGui::Dummy(ImVec2(0.0f, 12.0f));
        ImGui::TextDisabled("Henüz katman yok");
    } else {
        // En üstteki katman listede en üstte görünür.
        for (int i = static_cast<int>(state->layers.layers.size()) - 1; i >= 0; --i) {
            renderLayerRow(state, i);
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
}

void QuickLayersToolbox::beginRename(const Kdata::Layer& layer) {
    renamingLayerId = layer.id;
    focusRenameField = true;
    std::snprintf(renameBuffer, sizeof(renameBuffer), "%s", layer.name.c_str());
}

void QuickLayersToolbox::renderLayerRow(Kdata::WorkspaceStateData* state, int layerIndex) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    Kdata::Layer& layer = state->layers.layers[layerIndex];
    ImGui::PushID(layer.id);

    const bool selected = state->layers.activeLayerIndex == layerIndex;
    const bool isDepth = layer.type == Kdata::LayerType::DEPTH;

    const float rowWidth = ImGui::GetContentRegionAvail().x;
    const ImVec2 rowMin = ImGui::GetCursorScreenPos();
    const ImVec2 rowMax(rowMin.x + rowWidth, rowMin.y + ROW_HEIGHT);

    // Satırın tamamı seçim alanıdır; görünürlük ve kilit butonları üstüne biner.
    ImGui::SetNextItemAllowOverlap();
    if (ImGui::InvisibleButton("##LayerRowHit", ImVec2(rowWidth, ROW_HEIGHT))) {
        state->layers.activeLayerIndex = layerIndex;
    }
    const bool hovered = ImGui::IsItemHovered();

    // Çift tık: fiziksel katmanda editörü açar, diğerlerinde yeniden adlandırır.
    if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
        if (isDepth) {
            openDepthEditor(state, layer.id);
        } else {
            beginRename(layer);
        }
    }

    // Sağ tık menüsü
    if (ImGui::BeginPopupContextItem("##LayerContext")) {
        state->layers.activeLayerIndex = layerIndex;
        if (isDepth && ImGui::MenuItem("Derinliği düzenle...")) openDepthEditor(state, layer.id);
        if (ImGui::MenuItem("Yeniden adlandır")) beginRename(layer);
        if (ImGui::MenuItem("Çoğalt", nullptr, false, canDuplicate(state->layers))) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_DUPLICATE;
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Sil", nullptr, false, canDelete(state->layers))) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_DELETE;
        }
        ImGui::EndPopup();
    }

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec4 rowColor = selected ? palette.layerRowSelected
                          : (hovered ? palette.surfaceHover : palette.layerRow);
    drawList->AddRectFilled(rowMin, rowMax, Kui::SircaTheme::u32(rowColor), 6.0f);
    drawList->AddRect(rowMin, rowMax,
                      Kui::SircaTheme::u32(selected ? Kui::SircaTheme::withAlpha(palette.accent, 0.8f) : palette.border),
                      6.0f);

    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4.0f, 4.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 5.0f);

    // Görünürlük (fiziksel katman tuvalde çizilmez; göz yine de katmanı ışık hesabına açar/kapatır)
    const float smallIcon = 18.0f;
    const float smallButton = smallIcon + 8.0f;
    ImGui::SetCursorScreenPos(ImVec2(rowMin.x + 6.0f, rowMin.y + (ROW_HEIGHT - smallButton) * 0.5f));
    if (ToolboxUI::toolButton("Gorunur##LayerRow", layer.isVisible ? Icon::Visible : Icon::Hidden,
                              smallIcon, false, layer.isVisible ? "Gizle" : "Göster")) {
        layer.isVisible = !layer.isVisible;
    }

    // Küçük resim
    const float thumbSide = 30.0f;
    const ImVec2 thumbMin(rowMin.x + 6.0f + smallButton + 8.0f, rowMin.y + (ROW_HEIGHT - thumbSide) * 0.5f);
    const ImVec2 thumbMax(thumbMin.x + thumbSide, thumbMin.y + thumbSide);

    if (isDepth) {
        drawList->AddRectFilledMultiColor(thumbMin, thumbMax,
                                          IM_COL32(41, 97, 245, 255), IM_COL32(245, 56, 41, 255),
                                          IM_COL32(245, 56, 41, 255), IM_COL32(41, 97, 245, 255));
        ToolboxUI::drawIcon(drawList, Icon::Depth_Map,
                            ImVec2(thumbMin.x + 5.0f, thumbMin.y + 5.0f),
                            ImVec2(thumbMax.x - 5.0f, thumbMax.y - 5.0f), IM_COL32(255, 255, 255, 235));
    } else if (layer.thumbnailTextureID != 0) {
        drawList->AddImage(
            (ImTextureID)(intptr_t)layer.thumbnailTextureID,
            thumbMin, thumbMax,
            ImVec2(0.0f, 1.0f),
            ImVec2(1.0f, 0.0f)
        );
    } else {
        // Saydam katman: küçük dama deseni
        drawList->AddRectFilled(thumbMin, thumbMax, Kui::SircaTheme::u32(palette.thumbnailBg), 4.0f);
        const float cell = thumbSide / 4.0f;
        for (int y = 0; y < 4; ++y) {
            for (int x = (y % 2); x < 4; x += 2) {
                drawList->AddRectFilled(ImVec2(thumbMin.x + x * cell, thumbMin.y + y * cell),
                                        ImVec2(thumbMin.x + (x + 1) * cell, thumbMin.y + (y + 1) * cell),
                                        Kui::SircaTheme::u32(palette.border));
            }
        }
    }
    drawList->AddRect(thumbMin, thumbMax, Kui::SircaTheme::u32(palette.border), 4.0f);

    // Ad (kilit butonuna taşmasın diye kırpılır) veya yeniden adlandırma alanı
    const float nameLeft = thumbMax.x + 10.0f;
    const float nameRight = rowMax.x - smallButton - 12.0f;

    if (renamingLayerId == layer.id) {
        ImGui::SetCursorScreenPos(ImVec2(nameLeft, rowMin.y + (ROW_HEIGHT - ImGui::GetFrameHeight()) * 0.5f));
        ImGui::SetNextItemWidth(nameRight - nameLeft);
        if (focusRenameField) {
            ImGui::SetKeyboardFocusHere();
            focusRenameField = false;
        }
        const bool committed = ImGui::InputText("##RenameLayer", renameBuffer, sizeof(renameBuffer),
                                                ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
        if (committed || ImGui::IsItemDeactivated()) {
            if (!ImGui::IsKeyPressed(ImGuiKey_Escape) && std::strlen(renameBuffer) > 0) {
                layer.name = renameBuffer;
            }
            renamingLayerId = -1;
        }
    } else {
        Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
        const ImVec4 nameColor = layer.isVisible ? palette.text : palette.textFaint;
        const float textY = rowMin.y + (ROW_HEIGHT - ImGui::GetTextLineHeight()) * 0.5f - (isDepth ? 7.0f : 0.0f);
        drawList->PushClipRect(ImVec2(nameLeft, rowMin.y), ImVec2(nameRight, rowMax.y), true);
        drawList->AddText(ImVec2(nameLeft, textY), Kui::SircaTheme::u32(nameColor), layer.name.c_str());
        Kui::SircaTheme::popFont();

        if (isDepth) {
            Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
            drawList->AddText(ImVec2(nameLeft, textY + 18.0f), Kui::SircaTheme::u32(palette.textFaint),
                              "Işıklandırma verisi · çift tık: düzenle");
            Kui::SircaTheme::popFont();
        }
        drawList->PopClipRect();
    }

    // Kilit (arka planda da kullanılabilir)
    ImGui::SetCursorScreenPos(ImVec2(rowMax.x - smallButton - 6.0f, rowMin.y + (ROW_HEIGHT - smallButton) * 0.5f));
    if (ToolboxUI::toolButton("Kilit##LayerRow", layer.isLocked ? Icon::Lock : Icon::Unlock,
                              smallIcon, layer.isLocked, layer.isLocked ? "Kilidi aç" : "Kilitle")) {
        layer.isLocked = !layer.isLocked;
    }

    ImGui::PopStyleVar(3);

    // Bir sonraki satır
    ImGui::SetCursorScreenPos(ImVec2(rowMin.x, rowMax.y + 4.0f));
    ImGui::Dummy(ImVec2(0.0f, 0.0f));
    ImGui::PopID();
}

void QuickLayersToolbox::renderLayerProperties(Kdata::WorkspaceStateData* state) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    Kdata::LayerData& layers = state->layers;

    ImGui::Separator();
    ImGui::Dummy(ImVec2(0.0f, 2.0f));

    if (!layers.hasActiveLayer()) {
        ImGui::TextDisabled("Katman seçilmedi");
        return;
    }

    Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    const bool isDepth = layer.type == Kdata::LayerType::DEPTH;
    const float labelColumn = 92.0f;

    auto label = [&](const char* text) {
        ImGui::AlignTextToFramePadding();
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextUnformatted(text);
        ImGui::PopStyleColor();
        ImGui::SameLine(labelColumn);
    };

    // Fiziksel katman tuvalde birleştirilmediği için opaklık ve karışım modu yoktur.
    ImGui::BeginDisabled(isDepth);

    label("Opaklık");
    ImGui::SetNextItemWidth(-FLT_MIN);
    ToolboxUI::percentSlider("##LayerOpacity", layer.opacity, ImGui::GetContentRegionAvail().x);

    label("Karışım");
    ImGui::BeginDisabled(layer.isBackground);
    int blendIndex = static_cast<int>(layer.blendMode);
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::Combo("##LayerBlend", &blendIndex, BLEND_MODE_NAMES, IM_ARRAYSIZE(BLEND_MODE_NAMES))) {
        layer.blendMode = static_cast<Kdata::BlendMode>(blendIndex);
    }
    ImGui::EndDisabled();

    ImGui::EndDisabled();
}
