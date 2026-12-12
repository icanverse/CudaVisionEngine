#include "Layers/QuickLayersToolbox.h"
#include "Layers/QuickInspectorToolbox.h"
#include "Layers/ToolboxIconButton.h"
#include "Theme/SircaTheme.h"
#include "imgui.h"

#include <algorithm>
#include <cstdint>

QuickLayersToolbox::QuickLayersToolbox() {
    availableTools = {
        {Kdata::InstantAction::LAYER_DOWN,  "AltaTasi##Layers",   Icon::Layers_toDown, "Katmanı bir alta taşır"},
        // OPEN_LAYERS (Sadece arayüz odağı için, InstantAction'a map edilmedi)
        {Kdata::InstantAction::LAYER_ADD,   "KatmanEkle##Layers", Icon::Layers_Add,    "Yeni katman ekler"},
        {Kdata::InstantAction::LAYER_LOCK,  "Kilitle##Layers",    Icon::Lock,          "Seçili katmanı kilitler"},
        // UNION_LAYERS (Gelecekte eklenecek)
        {Kdata::InstantAction::LAYER_VIS,   "Gorunurluk##Layers", Icon::Visible,       "Seçili katmanın görünürlüğünü değiştirir"}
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
    const float panelHeight = requestedHeight > 220.0f ? requestedHeight : 220.0f;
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

    renderLayerList(state);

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

    for (std::size_t i = 0; i < availableTools.size(); ++i) {
        const Tool& tool = availableTools[i];

        if (ToolboxUI::toolButton(tool.name.c_str(), tool.icon, iconSide, false, tool.tooltip.c_str())) {
            // Araç çubuğuna tıklandığında motorun merkezine komut gönder
            state->tools.lastFiredAction = tool.actionId;

            // Anlık UI güncellemeleri (Opsiyonel, asıl işi motor da yapabilir)
            const int activeIndex = state->layers.activeLayerIndex;
            if (activeIndex >= 0 && activeIndex < static_cast<int>(state->layers.layers.size())) {
                auto& activeLayer = state->layers.layers[activeIndex];

                if (tool.actionId == Kdata::InstantAction::LAYER_LOCK) {
                    activeLayer.isLocked = !activeLayer.isLocked;
                } else if (tool.actionId == Kdata::InstantAction::LAYER_VIS) {
                    activeLayer.isVisible = !activeLayer.isVisible;
                }
            }
        }

        if (i + 1 < availableTools.size()) ImGui::SameLine(0.0f, spacing);
    }

    ImGui::PopStyleVar(3);
}

void QuickLayersToolbox::renderLayerList(Kdata::WorkspaceStateData* state) {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));

    ImGui::BeginChild(
        "LayersScrollableList",
        ImVec2(0.0f, 0.0f),
        ImGuiChildFlags_None,
        ImGuiWindowFlags_None
    );

    if (state->layers.layers.empty()) {
        ImGui::Dummy(ImVec2(0.0f, 12.0f));
        ImGui::TextDisabled("Henüz katman yok");
    } else {
        // En üstteki katman en üstte görünsün diye ters döngü
        for (auto it = state->layers.layers.rbegin(); it != state->layers.layers.rend(); ++it) {
            renderLayerRow(state, *it);
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();
}

void QuickLayersToolbox::renderLayerRow(Kdata::WorkspaceStateData* state, Kdata::Layer& layer) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    ImGui::PushID(layer.id);

    const int activeIndex = state->layers.activeLayerIndex;
    const bool selected = activeIndex >= 0 &&
                          activeIndex < static_cast<int>(state->layers.layers.size()) &&
                          state->layers.layers[activeIndex].id == layer.id;

    const float rowHeight = 44.0f;
    const float rowWidth = ImGui::GetContentRegionAvail().x;
    const ImVec2 rowMin = ImGui::GetCursorScreenPos();
    const ImVec2 rowMax(rowMin.x + rowWidth, rowMin.y + rowHeight);

    // Satırın tamamı seçim alanıdır; görünürlük ve kilit butonları üstüne biner.
    ImGui::SetNextItemAllowOverlap();
    if (ImGui::InvisibleButton("##LayerRowHit", ImVec2(rowWidth, rowHeight))) {
        for (int i = 0; i < static_cast<int>(state->layers.layers.size()); ++i) {
            if (state->layers.layers[i].id == layer.id) {
                state->layers.activeLayerIndex = i;
                break;
            }
        }
    }
    const bool hovered = ImGui::IsItemHovered();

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

    // Görünürlük
    const float smallIcon = 18.0f;
    const float smallButton = smallIcon + 8.0f;
    ImGui::SetCursorScreenPos(ImVec2(rowMin.x + 6.0f, rowMin.y + (rowHeight - smallButton) * 0.5f));
    if (ToolboxUI::toolButton("Gorunur##LayerRow", layer.isVisible ? Icon::Visible : Icon::Hidden,
                              smallIcon, false, layer.isVisible ? "Gizle" : "Göster")) {
        layer.isVisible = !layer.isVisible;
    }

    // Küçük resim
    const float thumbSide = 30.0f;
    const ImVec2 thumbMin(rowMin.x + 6.0f + smallButton + 8.0f, rowMin.y + (rowHeight - thumbSide) * 0.5f);
    const ImVec2 thumbMax(thumbMin.x + thumbSide, thumbMin.y + thumbSide);

    if (layer.thumbnailTextureID != 0) {
        drawList->AddImage(
            (ImTextureID)(intptr_t)layer.thumbnailTextureID,
            thumbMin, thumbMax,
            ImVec2(0.0f, 1.0f),
            ImVec2(1.0f, 0.0f)
        );
    } else {
        drawList->AddRectFilled(thumbMin, thumbMax, Kui::SircaTheme::u32(palette.thumbnailBg), 4.0f);
    }
    drawList->AddRect(thumbMin, thumbMax, Kui::SircaTheme::u32(palette.border), 4.0f);

    // Ad (kilit butonuna taşmasın diye kırpılır)
    const float nameLeft = thumbMax.x + 10.0f;
    const float nameRight = rowMax.x - smallButton - 12.0f;
    Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
    const ImVec4 nameColor = layer.isVisible ? palette.text : palette.textFaint;
    drawList->PushClipRect(ImVec2(nameLeft, rowMin.y), ImVec2(nameRight, rowMax.y), true);
    drawList->AddText(
        ImVec2(nameLeft, rowMin.y + (rowHeight - ImGui::GetTextLineHeight()) * 0.5f),
        Kui::SircaTheme::u32(nameColor),
        layer.name.c_str()
    );
    drawList->PopClipRect();
    Kui::SircaTheme::popFont();

    // Kilit
    ImGui::SetCursorScreenPos(ImVec2(rowMax.x - smallButton - 6.0f, rowMin.y + (rowHeight - smallButton) * 0.5f));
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
