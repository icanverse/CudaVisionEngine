#include "Layers/QuickLayersToolbox.h"
#include "Platform/Locale.h"
#include "Plugins/PluginIcons.h"
#include "Layers/QuickInspectorToolbox.h"
#include "Layers/WorkspaceLayout.h"
#include "Layers/ToolboxIconButton.h"
#include "Data/ToolRegistry.h"
#include "Dialogs/SubjectDialog.h"
#include "Kernels/BlendModes.cuh"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "Processing/MaskOperations.h"
#include "Layers/GradientEditor.h"
#include "Layers/LayerStylePanel.h"
#include "Layers/MaskMenu.h"
#include "Theme/SircaTheme.h"
#include "imgui.h"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstring>

using Kcore::tr;

namespace {

constexpr float ROW_HEIGHT = 44.0f;
constexpr float ADJUSTMENT_ROW_HEIGHT = 30.0f;
constexpr float ADJUSTMENT_INDENT = 28.0f;
constexpr float PROPERTIES_HEIGHT = 84.0f;

constexpr float GROUP_INDENT = 16.0f;       // grup düzeyi başına
constexpr float CLIP_INDENT = 14.0f;
constexpr float MASK_BADGE = 18.0f;
constexpr const char* LAYER_PAYLOAD = "KVLCM_KATMAN";
constexpr const char* PASS_THROUGH_NAME = "Geçirgen";

const char* blendName(Kdata::BlendMode mode) {
    if (mode == Kdata::BlendMode::PASS_THROUGH) return tr(PASS_THROUGH_NAME);
    for (const LayerBlendInfo& info : LAYER_BLEND_LIST) {
        if (info.id == static_cast<int>(mode)) return tr(info.name);
    }
    return tr(LAYER_BLEND_LIST[0].name);
}

// Karışım modu seçici: türlerine göre ayrılmış liste. Gruplarda en üstte "Geçirgen".
void blendCombo(Kdata::Layer& layer) {
    if (!ImGui::BeginCombo("##LayerBlend", blendName(layer.blendMode), ImGuiComboFlags_HeightLargest)) return;
    const auto item = [&](int id, const char* name) {
        const bool selected = static_cast<int>(layer.blendMode) == id;
        if (ImGui::Selectable(name, selected)) layer.blendMode = static_cast<Kdata::BlendMode>(id);
        if (selected) ImGui::SetItemDefaultFocus();
    };
    int group = 0;
    if (layer.type == Kdata::LayerType::GROUP) {
        item(LAYER_BLEND_PASS_THROUGH, tr(PASS_THROUGH_NAME));
        ImGui::SetItemTooltip(tr("Üyeler grup yokmuş gibi doğrudan alttakilerle karışır.\nGruba ayar eklenirse grup kendi içinde birleşir."));
        group = -1;
    }
    for (const LayerBlendInfo& info : LAYER_BLEND_LIST) {
        if (info.group != group) ImGui::Separator();
        group = info.group;
        item(info.id, info.name);
    }
    ImGui::EndCombo();
}

bool canClip(const Kdata::Layer& layer) {
    return !layer.isBackground && layer.type != Kdata::LayerType::DEPTH && layer.type != Kdata::LayerType::LIGHT;
}

// Katman eylemlerinin geçerli olup olmadığı (LayerStack ile aynı kurallar).
bool canDelete(const Kdata::LayerData& layers) {
    if (!layers.hasActiveLayer()) return false;
    const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    return !layer.isBackground && !layer.isLocked;
}

void openDepthEditor(Kdata::WorkspaceStateData* state, int layerId) {
    state->editors.isoDepthCtx.editingLayerId = layerId;
    state->editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
}

void openMaterialGraph(Kdata::WorkspaceStateData* state, int layerId) {
    state->editors.nodeGraphCtx.editingMaterialLayerId = layerId;
    state->editors.activeEditor = Kdata::ExclusiveEditor::NODE_GRAPH;
}

void openLightingEditor(Kdata::WorkspaceStateData* state, int layerId) {
    state->editors.lightingCtx.editingLayerId = layerId;
    state->editors.activeEditor = Kdata::ExclusiveEditor::LIGHTING;
}

} // namespace

QuickLayersToolbox::QuickLayersToolbox() {
    availableTools = {
        {Kdata::InstantAction::LAYER_ADD,       "KatmanEkle##Layers",  Icon::Layers_Add,      tr("Yeni katman")},
        {Kdata::InstantAction::LAYER_GROUP,     tr("Grupla##Layers"),      Icon::Group,           tr("Grupla (Ctrl+G)")},
        {Kdata::InstantAction::LAYER_MASK,      tr("Maske##Layers"),       Icon::Mask,            tr("Maske ekle ve fırçayla boya\nSeçim varsa maske seçimden kurulur")},
        {Kdata::InstantAction::LAYER_DUPLICATE, "Cogalt##Layers",      Icon::Layer_Duplicate, tr("Katmanı çoğalt")},
        {Kdata::InstantAction::LAYER_UP,        "Yukari##Layers",      Icon::Layer_Up,        tr("Yukarı taşı")},
        {Kdata::InstantAction::LAYER_DOWN,      "Asagi##Layers",       Icon::Layers_toDown,   tr("Aşağı taşı")},
        {Kdata::InstantAction::LAYER_DELETE,    tr("Sil##Layers"),         Icon::Layer_Delete,    tr("Katmanı sil")}
    };
}

QuickLayersToolbox::~QuickLayersToolbox() = default;

float QuickLayersToolbox::getPanelTop() {
    return QuickInspectorToolbox::getPanelTop() + QuickInspectorToolbox::getPanelHeight() + ToolboxUI::PANEL_MARGIN;
}

void QuickLayersToolbox::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    if (!state) return;

    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    // Sütun genişliği ve üst kenar: betik paneli açıkken panel geniş ve aşağıda,
    // Özellikler gizliyse katmanlar sütunun tamamını kullanır.
    const float panelWidth = WorkspaceLayout::columnWidth(*state);
    const float panelTop = WorkspaceLayout::layersTop(*state, displayHeight);
    const float requestedHeight = displayHeight - panelTop - ToolboxUI::PANEL_MARGIN;
    const float panelHeight = std::max(requestedHeight, WorkspaceLayout::MIN_LAYERS_HEIGHT);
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
    ImGui::Text(tr("KATMANLAR  %d"), static_cast<int>(state->layers.layers.size()));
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
            case Kdata::InstantAction::LAYER_DUPLICATE: enabled = Kui::LayerStack::canDuplicate(layers); break;
            case Kdata::InstantAction::LAYER_DELETE:    enabled = canDelete(layers); break;
            case Kdata::InstantAction::LAYER_GROUP:
                enabled = layers.hasActiveLayer() && (layers.layers[layers.activeLayerIndex].isBackground ||
                                                      !layers.layers[layers.activeLayerIndex].isLocked);
                break;
            case Kdata::InstantAction::LAYER_MASK:
                enabled = layers.activeMask() != nullptr && !layers.layers[layers.activeLayerIndex].isLocked;
                break;
            case Kdata::InstantAction::LAYER_UP:        enabled = Kui::LayerStack::canMove(layers, +1); break;
            case Kdata::InstantAction::LAYER_DOWN:      enabled = Kui::LayerStack::canMove(layers, -1); break;
            default: break;
        }

        ImGui::BeginDisabled(!enabled);
        if (ToolboxUI::toolButton(tool.name.c_str(), tool.icon, iconSide,
                                  tool.actionId == Kdata::InstantAction::LAYER_MASK && Kui::MaskOperations::editing(layers),
                                  tool.tooltip.c_str())) {
            if (tool.actionId == Kdata::InstantAction::LAYER_MASK) {   // maske katman verisindedir: hemen açılır / kapanır
                if (layers.maskEditing) state->layers.maskEditing = false;
                else Kui::MaskOperations::beginEditing(*state);
                ImGui::EndDisabled();
                if (i + 1 < availableTools.size()) ImGui::SameLine(0.0f, spacing);
                continue;
            }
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
        ImGui::TextDisabled(tr("Henüz katman yok"));
    } else {
        // En üstteki katman listede en üstte görünür.
        // Katmanın ayarları hemen altında, girintili alt öğe olarak listelenir.
        for (int i = static_cast<int>(state->layers.layers.size()) - 1; i >= 0; --i) {
            if (Kdata::LayerTree::isCollapsedAway(state->layers, i)) continue;   // kapalı grubun içinde
            renderLayerRow(state, i);
            if (i >= static_cast<int>(state->layers.layers.size())) continue;   // satır içinde silindiyse
            const int adjustmentCount = static_cast<int>(state->layers.layers[i].adjustments.size());
            for (int a = 0; a < adjustmentCount; ++a) {
                renderAdjustmentRow(state, i, a);
                if (static_cast<int>(state->layers.layers[i].adjustments.size()) != adjustmentCount) break;
            }
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();

    if (droppedLayerId >= 0) {
        Kdata::LayerTree::moveTo(state->layers, droppedLayerId, dropTarget);
        droppedLayerId = -1;
    }
}

void QuickLayersToolbox::handleRowDrag(Kdata::WorkspaceStateData* state, int layerIndex, const ImVec2& rowMin, const ImVec2& rowMax) {
    using Place = Kdata::LayerTree::Place;
    const Kdata::Layer& layer = state->layers.layers[layerIndex];
    if (!layer.isBackground && !layer.isLocked && ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceNoPreviewTooltip)) {
        ImGui::SetDragDropPayload(LAYER_PAYLOAD, &layer.id, sizeof(layer.id));
        ImGui::EndDragDropSource();
    }
    if (!ImGui::BeginDragDropTarget()) return;
    const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(
        LAYER_PAYLOAD, ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
    if (payload != nullptr) {
        const int movedId = *static_cast<const int*>(payload->Data);
        // Satırın üst parçası: üstüne; alt parçası: altına. Grupta orta (açıksa alt da) grubun içidir.
        const float ratio = (ImGui::GetIO().MousePos.y - rowMin.y) / (rowMax.y - rowMin.y);
        const bool group = layer.type == Kdata::LayerType::GROUP;
        Kdata::LayerTree::Target target{layer.id, ratio < 0.5f ? Place::ABOVE : Place::BELOW};
        if (group && ratio >= 0.3f && (ratio < 0.7f || layer.isExpanded)) target.place = Place::INSIDE_TOP;
        else if (group) target.place = ratio < 0.3f ? Place::ABOVE : Place::BELOW;
        if (layer.isBackground) target.place = Place::ABOVE;

        if (Kdata::LayerTree::canMoveTo(state->layers, movedId, target)) {
            const ImU32 color = Kui::SircaTheme::u32(Kui::SircaTheme::palette().accent);
            ImDrawList* drawList = ImGui::GetForegroundDrawList(ImGui::GetWindowViewport());
            if (target.place == Place::INSIDE_TOP) {
                drawList->AddRect(rowMin, rowMax, color, 6.0f, 0, 2.0f);
            } else {
                const float y = target.place == Place::ABOVE ? rowMin.y - 2.0f : rowMax.y + 2.0f;
                drawList->AddLine(ImVec2(rowMin.x, y), ImVec2(rowMax.x, y), color, 2.5f);
            }
            if (payload->IsDelivery()) {
                droppedLayerId = movedId;
                dropTarget = target;
            }
        }
    }
    ImGui::EndDragDropTarget();
}

bool QuickLayersToolbox::maskBadge(Kdata::WorkspaceStateData* state, int layerIndex, int adjustmentIndex, const ImVec2& min, float side) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    Kdata::Layer& layer = state->layers.layers[layerIndex];
    Kdata::PixelMask& mask = adjustmentIndex >= 0 ? layer.adjustments[adjustmentIndex].pixelMask : layer.pixelMask;
    if (!mask.exists()) return false;

    const int adjustmentId = adjustmentIndex >= 0 ? layer.adjustments[adjustmentIndex].id : -1;
    const bool edited = Kui::MaskOperations::editing(state->layers) && state->layers.activeLayerIndex == layerIndex &&
                        state->layers.activeAdjustmentId == adjustmentId;
    ImGui::SetCursorScreenPos(min);
    if (ImGui::InvisibleButton("##MaskeRozeti", ImVec2(side, side))) {
        if (ImGui::GetIO().KeyShift) {
            mask.enabled = !mask.enabled;
        } else if (edited) {
            state->layers.maskEditing = false;
        } else {
            if (adjustmentId >= 0) Kui::LayerAdjustments::select(*state, layerIndex, adjustmentId);
            else Kui::LayerAdjustments::selectLayer(*state, layerIndex);
            Kui::MaskOperations::beginEditing(*state);
        }
    }
    const bool hovered = ImGui::IsItemHovered();
    if (hovered) {
        ImGui::SetTooltip(tr("%s\nTıkla: fırçayla düzenle  ·  Shift+tık: %s"), mask.enabled ? tr("Maske") : tr("Maske (kapalı)"),
                          mask.enabled ? "kapat" : tr("aç"));
    }
    const ImVec2 max(min.x + side, min.y + side);
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    if (edited || hovered) {
        drawList->AddRectFilled(min, max, Kui::SircaTheme::u32(edited ? palette.accent : palette.buttonHovered), 4.0f);
    }
    const float inset = side * 0.14f;
    const ImU32 color = Kui::SircaTheme::u32(edited ? palette.onAccent : (mask.enabled ? palette.accent : palette.textFaint));
    ToolboxUI::drawIcon(drawList, Icon::Mask, ImVec2(min.x + inset, min.y + inset), ImVec2(max.x - inset, max.y - inset), color);
    if (!mask.enabled) drawList->AddLine(ImVec2(min.x + 2.0f, max.y - 2.0f), ImVec2(max.x - 2.0f, min.y + 2.0f), Kui::SircaTheme::u32(palette.danger), 1.5f);
    return true;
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

    // Katman, kendisi seçiliyse vurgulanır; ayarlarından biri seçiliyse daha hafif.
    const bool selected = state->layers.activeLayerIndex == layerIndex && state->layers.activeAdjustmentId < 0;
    const bool ownsSelection = state->layers.activeLayerIndex == layerIndex;
    const bool isDepth = layer.type == Kdata::LayerType::DEPTH;
    const bool isLight = layer.type == Kdata::LayerType::LIGHT;
    const bool isMaterial = layer.type == Kdata::LayerType::MATERIAL;
    const bool isGroup = layer.type == Kdata::LayerType::GROUP;
    const bool isClipped = Kdata::LayerTree::clipBase(state->layers, layerIndex) >= 0;
    const bool isAdjustmentLayer = layer.type == Kdata::LayerType::ADJUSTMENT;
    const bool hasSubtitle = isDepth || isLight || isMaterial || isAdjustmentLayer;

    // Grup üyeleri düzeyi kadar, kırpılmış katman bir adım daha içeriden başlar.
    const ImVec2 lineStart = ImGui::GetCursorScreenPos();
    const float indent = std::min(Kdata::LayerTree::depth(state->layers, layerIndex) * GROUP_INDENT, 96.0f) +
                         (isClipped ? CLIP_INDENT : 0.0f);
    const float rowWidth = ImGui::GetContentRegionAvail().x - indent;
    const ImVec2 rowMin(lineStart.x + indent, lineStart.y);
    ImGui::SetCursorScreenPos(rowMin);
    const ImVec2 rowMax(rowMin.x + rowWidth, rowMin.y + ROW_HEIGHT);

    // Satırın tamamı seçim alanıdır; görünürlük ve kilit butonları üstüne biner.
    ImGui::SetNextItemAllowOverlap();
    if (ImGui::InvisibleButton("##LayerRowHit", ImVec2(rowWidth, ROW_HEIGHT))) {
        Kui::LayerAdjustments::selectLayer(*state, layerIndex);
    }
    const bool hovered = ImGui::IsItemHovered();
    handleRowDrag(state, layerIndex, rowMin, rowMax);

    // Çift tık: fiziksel katmanda editörü açar, diğerlerinde yeniden adlandırır.
    if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
        if (isDepth) {
            openDepthEditor(state, layer.id);
        } else if (isLight) {
            openLightingEditor(state, layer.id);
        } else if (isMaterial) {
            openMaterialGraph(state, layer.id);
        } else {
            beginRename(layer);
        }
    }

    // Sağ tık menüsü
    if (ImGui::BeginPopupContextItem("##LayerContext")) {
        Kui::LayerAdjustments::selectLayer(*state, layerIndex);
        if (isDepth && ImGui::MenuItem(tr("Derinliği düzenle..."))) openDepthEditor(state, layer.id);
        if (isLight && ImGui::MenuItem(tr("Işıkları düzenle..."))) openLightingEditor(state, layer.id);
        if (isMaterial && ImGui::MenuItem(tr("Materyali değiştir..."))) {
            state->editors.nodeGraphCtx.galleryLayerId = layer.id;
            state->editors.activeEditor = Kdata::ExclusiveEditor::MATERIAL_GALLERY;
        }
        if (isMaterial && ImGui::MenuItem(tr("Materyal düğümlerini düzenle..."))) openMaterialGraph(state, layer.id);
        if (ImGui::MenuItem(tr("Yeniden adlandır"))) beginRename(layer);
        if (ImGui::MenuItem(tr("Çoğalt"), nullptr, false, Kui::LayerStack::canDuplicate(state->layers))) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_DUPLICATE;
        }
        ImGui::Separator();
        if ((layer.isBackground || layer.type == Kdata::LayerType::PIXEL) && ImGui::MenuItem(tr("Arka planı sil"), nullptr, false, Kui::SubjectDialog::canRemoveBackground(state->layers))) {
            Kui::SubjectDialog::request(*state, Kdata::SubjectAction::REMOVE_BACKGROUND);
        }
        if (ImGui::MenuItem(tr("Grupla"), "Ctrl+G", false, layer.isBackground || !layer.isLocked)) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_GROUP;
        }
        if (isGroup && ImGui::MenuItem(tr("Grubu çöz"), "Ctrl+Shift+G", false, !layer.isLocked)) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_UNGROUP;
        }
        if (layer.parentId >= 0 && ImGui::MenuItem(tr("Gruptan çıkar"), nullptr, false, !layer.isLocked)) {
            droppedLayerId = layer.id;
            dropTarget = {layer.parentId, Kdata::LayerTree::Place::ABOVE};
        }
        if (Kdata::canStyle(layer) && ImGui::MenuItem(tr("Katman stilleri..."), nullptr, false, !layer.isLocked)) Kui::LayerStylePanel::open(*state);
        if (ImGui::MenuItem(tr("Alttaki katmana kırp"), "Ctrl+Alt+G", layer.isClipped, canClip(layer))) layer.isClipped = !layer.isClipped;
        if (!isDepth) {
            ImGui::Separator();
            Kui::MaskMenu::items(*state);
        }
        ImGui::Separator();
        if (ImGui::MenuItem(isGroup ? tr("Grubu içindekilerle sil") : tr("Sil"), nullptr, false, canDelete(state->layers))) {
            state->tools.lastFiredAction = Kdata::InstantAction::LAYER_DELETE;
        }
        ImGui::EndPopup();
    }

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec4 rowColor = selected ? palette.layerRowSelected
                          : (hovered ? palette.surfaceHover : palette.layerRow);
    (void)ownsSelection;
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
                              smallIcon, false, layer.isVisible ? tr("Gizle") : tr("Göster"))) {
        layer.isVisible = !layer.isVisible;
    }

    // Kırpma oku: tabanına bağlar
    if (isClipped) {
        const float x = rowMin.x - CLIP_INDENT * 0.5f;
        const float top = rowMin.y + ROW_HEIGHT * 0.35f;
        const float bottom = rowMin.y + ROW_HEIGHT * 0.7f;
        const ImU32 color = Kui::SircaTheme::u32(palette.accent);
        drawList->AddLine(ImVec2(rowMin.x - 1.0f, top), ImVec2(x, top), color, 1.5f);
        drawList->AddLine(ImVec2(x, top), ImVec2(x, bottom), color, 1.5f);
        drawList->AddTriangleFilled(ImVec2(x - 4.0f, bottom), ImVec2(x + 4.0f, bottom), ImVec2(x, bottom + 5.0f), color);
    }

    // Küçük resim
    const float thumbSide = 30.0f;
    const ImVec2 thumbMin(rowMin.x + 6.0f + smallButton + 8.0f, rowMin.y + (ROW_HEIGHT - thumbSide) * 0.5f);
    const ImVec2 thumbMax(thumbMin.x + thumbSide, thumbMin.y + thumbSide);

    if (isGroup) {
        // Grubun küçük resmi açma / kapama düğmesidir.
        ImGui::SetCursorScreenPos(thumbMin);
        if (ImGui::InvisibleButton("##GrupAc", ImVec2(thumbSide, thumbSide))) layer.isExpanded = !layer.isExpanded;
        const bool arrowHovered = ImGui::IsItemHovered();
        ImGui::SetItemTooltip("%s", layer.isExpanded ? tr("Grubu kapat") : tr("Grubu aç"));
        drawList->AddRectFilled(thumbMin, thumbMax, Kui::SircaTheme::u32(arrowHovered ? palette.buttonHovered : palette.thumbnailBg), 4.0f);
        ToolboxUI::drawIcon(drawList, layer.isExpanded ? Icon::Chevron_Down : Icon::Chevron_Right,
                            ImVec2(thumbMin.x + 6.0f, thumbMin.y + 6.0f), ImVec2(thumbMax.x - 6.0f, thumbMax.y - 6.0f),
                            Kui::SircaTheme::u32(palette.accent));
    } else if (isDepth) {
        drawList->AddRectFilledMultiColor(thumbMin, thumbMax,
                                          IM_COL32(41, 97, 245, 255), IM_COL32(245, 56, 41, 255),
                                          IM_COL32(245, 56, 41, 255), IM_COL32(41, 97, 245, 255));
        ToolboxUI::drawIcon(drawList, Icon::Depth_Map,
                            ImVec2(thumbMin.x + 5.0f, thumbMin.y + 5.0f),
                            ImVec2(thumbMax.x - 5.0f, thumbMax.y - 5.0f), IM_COL32(255, 255, 255, 235));
    } else if (isLight) {
        drawList->AddRectFilledMultiColor(thumbMin, thumbMax,
                                          IM_COL32(255, 214, 140, 255), IM_COL32(255, 150, 60, 255),
                                          IM_COL32(60, 30, 10, 255), IM_COL32(120, 60, 20, 255));
        ToolboxUI::drawIcon(drawList, Icon::Light,
                            ImVec2(thumbMin.x + 5.0f, thumbMin.y + 5.0f),
                            ImVec2(thumbMax.x - 5.0f, thumbMax.y - 5.0f), IM_COL32(255, 255, 255, 240));
    } else if (isMaterial) {
        drawList->AddRectFilledMultiColor(thumbMin, thumbMax,
                                          IM_COL32(29, 158, 117, 255), IM_COL32(83, 74, 183, 255),
                                          IM_COL32(212, 83, 126, 255), IM_COL32(239, 159, 39, 255));
        ToolboxUI::drawIcon(drawList, Icon::Material,
                            ImVec2(thumbMin.x + 5.0f, thumbMin.y + 5.0f),
                            ImVec2(thumbMax.x - 5.0f, thumbMax.y - 5.0f), IM_COL32(255, 255, 255, 240));
    } else if (isAdjustmentLayer) {
        drawList->AddRectFilled(thumbMin, thumbMax, Kui::SircaTheme::u32(palette.thumbnailBg), 4.0f);
        ToolboxUI::drawIcon(drawList, Icon::Adjustment, ImVec2(thumbMin.x + 5.0f, thumbMin.y + 5.0f), ImVec2(thumbMax.x - 5.0f, thumbMax.y - 5.0f),
                            Kui::SircaTheme::u32(palette.accent));
    } else if (layer.type == Kdata::LayerType::SHAPE && layer.shape.type == Kdata::ShapeType::GRADIENT) {
        Kui::GradientEditor::strip(drawList, thumbMin, thumbMax, layer.shape.gradient);
    } else if (layer.type == Kdata::LayerType::SHAPE) {
        // Şekil: kendi renginde simgesi; açık renk koyu, koyu renk açık zeminde
        const float* color = layer.shape.style.color;
        const bool bright = 0.299f * color[0] + 0.587f * color[1] + 0.114f * color[2] > 0.5f;
        drawList->AddRectFilled(thumbMin, thumbMax, bright ? IM_COL32(45, 47, 56, 255) : IM_COL32(222, 224, 230, 255), 4.0f);
        const Icon icon = layer.shape.type == Kdata::ShapeType::CIRCLE ? Icon::Circle
                        : layer.shape.type == Kdata::ShapeType::LINE   ? Icon::Line
                        : layer.shape.type == Kdata::ShapeType::SQUARE ? Icon::Square : Icon::Vector;
        ToolboxUI::drawIcon(drawList, icon, ImVec2(thumbMin.x + 5.0f, thumbMin.y + 5.0f), ImVec2(thumbMax.x - 5.0f, thumbMax.y - 5.0f),
                            ImGui::ColorConvertFloat4ToU32(ImVec4(color[0], color[1], color[2], 1.0f)));
    } else if (layer.isBackground && layer.thumbnailTextureID != 0) {
        drawList->AddImage(
            (ImTextureID)(intptr_t)layer.thumbnailTextureID,
            thumbMin, thumbMax,
            ImVec2(0.0f, 1.0f),
            ImVec2(1.0f, 0.0f)
        );
    } else {
        // Dama deseninin üstünde katmanın kendisi (Kui::LayerThumbnails), belgenin en boy oranıyla
        drawList->AddRectFilled(thumbMin, thumbMax, Kui::SircaTheme::u32(palette.thumbnailBg), 4.0f);
        const float cell = thumbSide / 4.0f;
        for (int y = 0; y < 4; ++y) {
            for (int x = (y % 2); x < 4; x += 2) {
                drawList->AddRectFilled(ImVec2(thumbMin.x + x * cell, thumbMin.y + y * cell),
                                        ImVec2(thumbMin.x + (x + 1) * cell, thumbMin.y + (y + 1) * cell),
                                        Kui::SircaTheme::u32(palette.border));
            }
        }
        if (layer.thumbnailTextureID != 0) {
            const float width = static_cast<float>(std::max(state->project.projectWidth, 1));
            const float height = static_cast<float>(std::max(state->project.projectHeight, 1));
            const float scale = thumbSide / std::max(width, height);
            const ImVec2 inset((thumbSide - width * scale) * 0.5f, (thumbSide - height * scale) * 0.5f);
            drawList->AddImage((ImTextureID)(intptr_t)layer.thumbnailTextureID,
                               ImVec2(thumbMin.x + inset.x, thumbMin.y + inset.y), ImVec2(thumbMax.x - inset.x, thumbMax.y - inset.y),
                               ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
        }
        if (layer.type == Kdata::LayerType::SMART) {   // akıllı nesne işareti: sağ altta küçük belge
            const ImVec2 corner(thumbMax.x - 13.0f, thumbMax.y - 13.0f);
            drawList->AddRectFilled(corner, thumbMax, Kui::SircaTheme::u32(palette.accent), 4.0f);
            ToolboxUI::drawIcon(drawList, Icon::File, ImVec2(corner.x + 2.0f, corner.y + 2.0f), ImVec2(thumbMax.x - 2.0f, thumbMax.y - 2.0f),
                                IM_COL32(255, 255, 255, 255));
        }
    }
    drawList->AddRect(thumbMin, thumbMax, Kui::SircaTheme::u32(palette.border), 4.0f);

    // Ad (kilit butonuna taşmasın diye kırpılır) veya yeniden adlandırma alanı
    const float nameLeft = thumbMax.x + 10.0f;
    float nameRight = rowMax.x - smallButton - 12.0f;
    if (maskBadge(state, layerIndex, -1, ImVec2(nameRight - MASK_BADGE, rowMin.y + (ROW_HEIGHT - MASK_BADGE) * 0.5f), MASK_BADGE)) {
        nameRight -= MASK_BADGE + 6.0f;
    }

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
        const ImVec4 nameColor = Kdata::LayerTree::isShown(state->layers, layerIndex) ? palette.text : palette.textFaint;
        const float textY = rowMin.y + (ROW_HEIGHT - ImGui::GetTextLineHeight()) * 0.5f - (hasSubtitle ? 7.0f : 0.0f);
        drawList->PushClipRect(ImVec2(nameLeft, rowMin.y), ImVec2(nameRight, rowMax.y), true);
        drawList->AddText(ImVec2(nameLeft, textY), Kui::SircaTheme::u32(nameColor), layer.name.c_str());
        Kui::SircaTheme::popFont();

        if (isDepth) {
            Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
            drawList->AddText(ImVec2(nameLeft, textY + 18.0f), Kui::SircaTheme::u32(palette.textFaint),
                              tr("Işıklandırma verisi · çift tık: düzenle"));
            Kui::SircaTheme::popFont();
        } else if (isLight) {
            Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
            const std::string subtitle = std::to_string(layer.lighting.lights.size()) + tr(" ışık · çift tık: düzenle");
            drawList->AddText(ImVec2(nameLeft, textY + 18.0f), Kui::SircaTheme::u32(palette.textFaint), subtitle.c_str());
            Kui::SircaTheme::popFont();
        } else if (isAdjustmentLayer) {
            Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
            drawList->AddText(ImVec2(nameLeft, textY + 18.0f), Kui::SircaTheme::u32(palette.textFaint),
                              layer.adjustments.empty() ? tr("Boş · sağdaki şeritten ayar ekleyin") : tr("Altındaki her şeye uygulanır"));
            Kui::SircaTheme::popFont();
        } else if (isMaterial) {
            Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
            const char* subtitle = layer.material.projection == Kdata::MaterialProjection::DEPTH ? tr("Derinliğe sarılı · çift tık: grafik")
                                                                                                 : tr("Düz · çift tık: grafik");
            drawList->AddText(ImVec2(nameLeft, textY + 18.0f), Kui::SircaTheme::u32(palette.textFaint), subtitle);
            Kui::SircaTheme::popFont();
        }
        drawList->PopClipRect();
    }

    // Kilit (arka planda da kullanılabilir)
    ImGui::SetCursorScreenPos(ImVec2(rowMax.x - smallButton - 6.0f, rowMin.y + (ROW_HEIGHT - smallButton) * 0.5f));
    if (ToolboxUI::toolButton("Kilit##LayerRow", layer.isLocked ? Icon::Lock : Icon::Unlock,
                              smallIcon, layer.isLocked, layer.isLocked ? tr("Kilidi aç") : tr("Kilitle"))) {
        layer.isLocked = !layer.isLocked;
    }

    ImGui::PopStyleVar(3);

    // Bir sonraki satır
    ImGui::SetCursorScreenPos(ImVec2(lineStart.x, rowMax.y + 4.0f));
    ImGui::Dummy(ImVec2(0.0f, 0.0f));
    ImGui::PopID();
}

void QuickLayersToolbox::renderAdjustmentRow(Kdata::WorkspaceStateData* state, int layerIndex, int adjustmentIndex) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    Kdata::Layer& layer = state->layers.layers[layerIndex];
    Kdata::LayerAdjustment& adjustment = layer.adjustments[adjustmentIndex];
    ImGui::PushID(layer.id);
    ImGui::PushID(adjustment.id + 100000);

    const bool selected = state->layers.activeLayerIndex == layerIndex &&
                          state->layers.activeAdjustmentId == adjustment.id;

    const ImVec2 rowStart = ImGui::GetCursorScreenPos();
    const float indent = std::min(Kdata::LayerTree::depth(state->layers, layerIndex) * GROUP_INDENT, 96.0f) +
                         (Kdata::LayerTree::clipBase(state->layers, layerIndex) >= 0 ? CLIP_INDENT : 0.0f);
    const float fullWidth = ImGui::GetContentRegionAvail().x - indent;
    const ImVec2 lineStart(rowStart.x + indent, rowStart.y);
    const ImVec2 rowMin(lineStart.x + ADJUSTMENT_INDENT, lineStart.y - 2.0f);
    const ImVec2 rowMax(lineStart.x + fullWidth, rowMin.y + ADJUSTMENT_ROW_HEIGHT);

    ImGui::SetCursorScreenPos(rowMin);
    ImGui::SetNextItemAllowOverlap();
    if (ImGui::InvisibleButton("##AdjustmentRowHit", ImVec2(rowMax.x - rowMin.x, ADJUSTMENT_ROW_HEIGHT))) {
        Kui::LayerAdjustments::select(*state, layerIndex, adjustment.id);
    }
    const bool hovered = ImGui::IsItemHovered();

    if (ImGui::BeginPopupContextItem("##AdjustmentContext")) {
        Kui::LayerAdjustments::select(*state, layerIndex, adjustment.id);
        if (ImGui::MenuItem(adjustment.isVisible ? tr("Gizle") : tr("Göster"))) adjustment.isVisible = !adjustment.isVisible;
        if (ImGui::MenuItem(tr("Sıfırla"))) Kui::LayerAdjustments::reset(adjustment);
        ImGui::Separator();
        Kui::MaskMenu::items(*state);
        ImGui::Separator();
        const bool remove = ImGui::MenuItem(tr("Sil"), nullptr, false, !layer.isLocked);
        ImGui::EndPopup();
        if (remove) {
            Kui::LayerAdjustments::removeActive(*state);
            ImGui::PopID();
            ImGui::PopID();
            return;
        }
    }

    ImDrawList* drawList = ImGui::GetWindowDrawList();

    // Katmana bağlayan ağaç çizgisi
    const float connectorX = lineStart.x + ADJUSTMENT_INDENT * 0.5f;
    drawList->AddLine(ImVec2(connectorX, rowMin.y - 4.0f), ImVec2(connectorX, rowMin.y + ADJUSTMENT_ROW_HEIGHT * 0.5f),
                      Kui::SircaTheme::u32(palette.borderStrong));
    drawList->AddLine(ImVec2(connectorX, rowMin.y + ADJUSTMENT_ROW_HEIGHT * 0.5f),
                      ImVec2(rowMin.x - 2.0f, rowMin.y + ADJUSTMENT_ROW_HEIGHT * 0.5f),
                      Kui::SircaTheme::u32(palette.borderStrong));

    const ImVec4 rowColor = selected ? palette.layerRowSelected : (hovered ? palette.surfaceHover : palette.layerRow);
    drawList->AddRectFilled(rowMin, rowMax, Kui::SircaTheme::u32(rowColor), 5.0f);
    drawList->AddRect(rowMin, rowMax,
                      Kui::SircaTheme::u32(selected ? Kui::SircaTheme::withAlpha(palette.accent, 0.8f) : palette.border), 5.0f);

    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3.0f, 3.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 4.0f);

    // Görünürlük
    const float smallIcon = 15.0f;
    const float smallButton = smallIcon + 6.0f;
    ImGui::SetCursorScreenPos(ImVec2(rowMin.x + 4.0f, rowMin.y + (ADJUSTMENT_ROW_HEIGHT - smallButton) * 0.5f));
    if (ToolboxUI::toolButton("AdjVisible##Adj", adjustment.isVisible ? Icon::Visible : Icon::Hidden,
                              smallIcon, false, adjustment.isVisible ? tr("Ayarı gizle") : tr("Ayarı göster"))) {
        adjustment.isVisible = !adjustment.isVisible;
    }

    // Tür ikonu ve adı
    // Eklentisi kurulu olmayan ayar: kimliğiyle ve rozetle gösterilir, etkisiz geçer, kaydederken korunur.
    const UIRegistry::AdjustmentUI_Info* info = UIRegistry::ToolRegistry::findAdjustmentTool(adjustment.kind);
    const std::string missingName = info == nullptr ? adjustment.kind + tr(" (eklenti bulunamadı)") : std::string();
    const float iconLeft = rowMin.x + 4.0f + smallButton + 6.0f;
    const float iconSide = 16.0f;
    {
        const ImVec2 iconMin(iconLeft, rowMin.y + (ADJUSTMENT_ROW_HEIGHT - iconSide) * 0.5f);
        const ImVec2 iconMax(iconLeft + iconSide, rowMin.y + (ADJUSTMENT_ROW_HEIGHT + iconSide) * 0.5f);
        const ImVec4 iconColor = info == nullptr ? palette.danger : (adjustment.isVisible ? palette.accent : palette.textFaint);
        Kui::PluginIcons::draw(drawList, info != nullptr ? Kui::PluginIcons::texture(info->iconFile) : 0,
                               info != nullptr ? info->icon : Icon::Adjustment, iconMin, iconMax, Kui::SircaTheme::u32(iconColor));
        if (info == nullptr && ImGui::IsMouseHoveringRect(iconMin, iconMax)) {
            ImGui::SetTooltip(tr("Bu ayarın eklentisi kurulu değil: etkisiz geçer, değerleri kayıtta korunur."));
        }
    }

    const float nameLeft = iconLeft + iconSide + 8.0f;
    float nameRight = rowMax.x - smallButton - 10.0f;

    // Maskeli ayar (yalnızca seçimde etkili): sil butonunun solunda maske rozeti
    if (maskBadge(state, layerIndex, adjustmentIndex, ImVec2(nameRight - MASK_BADGE, rowMin.y + (ADJUSTMENT_ROW_HEIGHT - MASK_BADGE) * 0.5f), MASK_BADGE)) {
        nameRight -= MASK_BADGE + 6.0f;
    } else if (adjustment.hasMask()) {
        const float maskSide = 14.0f;
        const float maskLeft = nameRight - maskSide;
        const ImVec2 maskMin(maskLeft, rowMin.y + (ADJUSTMENT_ROW_HEIGHT - maskSide) * 0.5f);
        const ImVec2 maskMax(maskLeft + maskSide, maskMin.y + maskSide);
        ToolboxUI::drawIcon(drawList, Icon::Mask, maskMin, maskMax, Kui::SircaTheme::u32(palette.textMuted));
        if (ImGui::IsMouseHoveringRect(maskMin, maskMax)) ImGui::SetTooltip(tr("Seçimle maskeli: yalnızca seçili alanda etkili"));
        nameRight = maskLeft - 6.0f;
    }
    drawList->PushClipRect(ImVec2(nameLeft, rowMin.y), ImVec2(nameRight, rowMax.y), true);
    drawList->AddText(ImVec2(nameLeft, rowMin.y + (ADJUSTMENT_ROW_HEIGHT - ImGui::GetTextLineHeight()) * 0.5f),
                      Kui::SircaTheme::u32(adjustment.isVisible ? palette.text : palette.textFaint),
                      info != nullptr ? info->tooltip.c_str() : missingName.c_str());
    drawList->PopClipRect();

    // Sil
    bool removed = false;
    ImGui::SetCursorScreenPos(ImVec2(rowMax.x - smallButton - 4.0f, rowMin.y + (ADJUSTMENT_ROW_HEIGHT - smallButton) * 0.5f));
    ImGui::BeginDisabled(layer.isLocked);
    if (ToolboxUI::toolButton("AdjRemove##Adj", Icon::Remove, smallIcon, false, tr("Ayarı sil"))) {
        Kui::LayerAdjustments::select(*state, layerIndex, adjustment.id);
        removed = Kui::LayerAdjustments::removeActive(*state);
    }
    ImGui::EndDisabled();

    ImGui::PopStyleVar(3);

    ImGui::SetCursorScreenPos(ImVec2(rowStart.x, rowMax.y + 4.0f));
    ImGui::Dummy(ImVec2(0.0f, 0.0f));
    ImGui::PopID();
    ImGui::PopID();
    (void)removed;
}

void QuickLayersToolbox::renderLayerProperties(Kdata::WorkspaceStateData* state) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    Kdata::LayerData& layers = state->layers;

    ImGui::Separator();
    ImGui::Dummy(ImVec2(0.0f, 2.0f));

    if (!layers.hasActiveLayer()) {
        ImGui::TextDisabled(tr("Katman seçilmedi"));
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

    label(tr("Opaklık"));
    ImGui::SetNextItemWidth(-FLT_MIN);
    ToolboxUI::percentSlider("##LayerOpacity", layer.opacity, ImGui::GetContentRegionAvail().x);

    label(tr("Karışım"));
    ImGui::BeginDisabled(layer.isBackground);
    ImGui::SetNextItemWidth(-FLT_MIN);
    blendCombo(layer);
    ImGui::EndDisabled();

    ImGui::EndDisabled();
}
