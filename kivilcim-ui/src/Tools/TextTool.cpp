#include "Tools/TextTool.h"

#include "Data/LayerTree.h"
#include "Processing/LayerAdjustments.h"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace Kui {

namespace {

constexpr float DRAG_THRESHOLD_PIXELS = 3.0f;
constexpr float HANDLE_HIT_RADIUS = 9.0f;
constexpr float EDITOR_WIDTH = 300.0f;
constexpr float EDITOR_HEIGHT = 96.0f;

// Metin katmanının dönüşümü: kutular ve sürükleme katmanın kendi uzayındadır, ekrana bu zincirle taşınır.
Kutil::TransformChain chainOf(const Kdata::WorkspaceStateData& state, int layerId) {
    const float aspect = static_cast<float>(std::max(state.project.projectWidth, 1)) / static_cast<float>(std::max(state.project.projectHeight, 1));
    return Kdata::LayerTree::transformChain(state.layers, Kdata::LayerTree::indexOf(state.layers, layerId), aspect);
}

// Kutunun ekrandaki eksen hizalı sınırı.
void screenBox(const Kdata::TextContent& text, const Kutil::TransformChain& chain, const Kutil::CanvasTransform& transform, ImVec2& min, ImVec2& max) {
    const Kutil::RoiPoint corners[4] = {
        transform.normalizedToScreen(chain.map({text.boundsX, text.boundsY})),
        transform.normalizedToScreen(chain.map({text.boundsX + text.boundsWidth, text.boundsY})),
        transform.normalizedToScreen(chain.map({text.boundsX + text.boundsWidth, text.boundsY + text.boundsHeight})),
        transform.normalizedToScreen(chain.map({text.boundsX, text.boundsY + text.boundsHeight}))
    };
    min = ImVec2(corners[0].x, corners[0].y);
    max = min;
    for (const Kutil::RoiPoint& corner : corners) {
        min.x = std::min(min.x, corner.x);
        min.y = std::min(min.y, corner.y);
        max.x = std::max(max.x, corner.x);
        max.y = std::max(max.y, corner.y);
    }
    min.x -= 4.0f; min.y -= 3.0f;
    max.x += 4.0f; max.y += 3.0f;
}

} // namespace

Kdata::Layer* TextTool::findLayer(Kdata::WorkspaceStateData& state, int layerId) {
    if (layerId < 0) return nullptr;
    for (Kdata::Layer& layer : state.layers.layers) {
        if (layer.id == layerId && layer.type == Kdata::LayerType::TEXT) return &layer;
    }
    return nullptr;
}

int TextTool::hitTest(const Kdata::WorkspaceStateData& state, const Kutil::RoiPoint& canvasPoint) {
    const auto& layers = state.layers.layers;
    for (int i = static_cast<int>(layers.size()) - 1; i >= 0; --i) {   // en üstteki önce
        const Kdata::Layer& layer = layers[i];
        if (layer.type != Kdata::LayerType::TEXT || !layer.isVisible || layer.isLocked) continue;
        const Kdata::TextContent& text = layer.text;
        const Kutil::RoiPoint point = chainOf(state, layer.id).unmap(canvasPoint);
        if (point.x >= text.boundsX && point.x <= text.boundsX + text.boundsWidth &&
            point.y >= text.boundsY && point.y <= text.boundsY + text.boundsHeight) {
            return i;
        }
    }
    return -1;
}

void TextTool::beginEdit(Kdata::WorkspaceStateData& state, int layerId) {
    Kdata::Layer* layer = findLayer(state, layerId);
    if (layer == nullptr) return;

    // Metin Bar düzenlenen katmanın ayarlarını gösterir.
    state.tools.textCtx.style = layer->text.style;

    state.textEdit.layerId = layerId;
    state.textEdit.focusRequested = true;
    bufferLayerId = -1;   // yazı alanı katmandan yeniden yüklenir
}

void TextTool::finish(Kdata::WorkspaceStateData& state) {
    Kdata::Layer* layer = findLayer(state, state.textEdit.layerId);
    if (layer != nullptr && layer->text.text.empty()) {
        // Boş metin katmanı bırakılmaz.
        const auto& layers = state.layers.layers;
        for (int i = 0; i < static_cast<int>(layers.size()); ++i) {
            if (layers[i].id == layer->id) LayerAdjustments::selectLayer(state, i);
        }
        state.tools.lastFiredAction = Kdata::InstantAction::LAYER_DELETE;
    }
    state.textEdit.layerId = -1;
    state.textEdit.focusRequested = false;
    bufferLayerId = -1;
}

Kutil::RoiPoint TextTool::handlePoint(const Kdata::TextContent& text, int handle) {
    const float left = text.boundsX;
    const float top = text.boundsY;
    const float right = text.boundsX + text.boundsWidth;
    const float bottom = text.boundsY + text.boundsHeight;
    switch (handle) {
        case 0: return {left, top};
        case 1: return {right, top};
        case 2: return {right, bottom};
        case 3: return {left, bottom};
        case 4: return {left, (top + bottom) * 0.5f};
        default: return {right, (top + bottom) * 0.5f};
    }
}

int TextTool::hitHandle(const Kdata::TextContent& text, const Kutil::TransformChain& chain, const Kutil::CanvasTransform& transform, const ImVec2& mouse) {
    int best = -1;
    float bestDistance = HANDLE_HIT_RADIUS;
    for (int handle = 0; handle < HANDLE_COUNT; ++handle) {
        const Kutil::RoiPoint screen = transform.normalizedToScreen(chain.map(handlePoint(text, handle)));
        const float distance = std::hypot(mouse.x - screen.x, mouse.y - screen.y);
        if (distance <= bestDistance) {
            bestDistance = distance;
            best = handle;
        }
    }
    return best;
}

// İmleç ekrandaki yöne göre seçilir (görünüm döndürülmüş / aynalanmış olabilir).
ImGuiMouseCursor TextTool::handleCursor(const Kdata::TextContent& text, const Kutil::TransformChain& chain,
                                        const Kutil::CanvasTransform& transform, int handle) {
    const Kutil::RoiPoint center = transform.normalizedToScreen(
        chain.map({text.boundsX + text.boundsWidth * 0.5f, text.boundsY + text.boundsHeight * 0.5f}));
    const Kutil::RoiPoint point = transform.normalizedToScreen(chain.map(handlePoint(text, handle)));
    const float dx = point.x - center.x;
    const float dy = point.y - center.y;
    if (handle >= 4) return std::fabs(dx) >= std::fabs(dy) ? ImGuiMouseCursor_ResizeEW : ImGuiMouseCursor_ResizeNS;
    return (dx * dy > 0.0f) ? ImGuiMouseCursor_ResizeNWSE : ImGuiMouseCursor_ResizeNESW;
}

void TextTool::applyDrag(Kdata::WorkspaceStateData& state, Kdata::Layer& layer, const Kutil::RoiPoint& point,
                         const Kutil::CanvasTransform& transform) {
    Kdata::TextContent& text = layer.text;
    const float projectWidth = std::max(1.0f, transform.imageWidth());
    const float aspect = transform.imageHeight() / projectWidth;   // normalize y birimi → x birimi
    const float minimumWidth = std::max(originFontSize, 8) * 1.2f / projectWidth;

    switch (dragMode) {
        case DragMode::MOVE:
            text.x = dragOriginX + point.x - dragStart.x;
            text.y = dragOriginY + point.y - dragStart.y;
            break;

        case DragMode::RESIZE_LEFT:
        case DragMode::RESIZE_RIGHT: {
            // Kutu genişliği: karşı kenar sabit. Nokta metni burada kutuya dönüşür (x = sol kenar).
            const float right = originLeft + originWidth;
            if (dragMode == DragMode::RESIZE_RIGHT) {
                text.x = originLeft;
                text.boxWidth = std::max(minimumWidth, point.x - originLeft);
            } else {
                const float left = std::min(point.x, right - minimumWidth);
                text.x = left;
                text.boxWidth = right - left;
            }
            break;
        }

        case DragMode::SCALE: {
            // Karşı köşe sabit; ölçek fare ile karşı köşe arasındaki uzaklığın başlangıca oranı.
            const Kutil::RoiPoint fixed = [&]() -> Kutil::RoiPoint {
                const float left = originLeft, top = originTop;
                const float right = originLeft + originWidth, bottom = originTop + originHeight;
                switch (dragHandle) {
                    case 0: return {right, bottom};
                    case 1: return {left, bottom};
                    case 2: return {left, top};
                    default: return {right, top};
                }
            }();
            const float originDiagonal = std::hypot(originWidth, originHeight * aspect);
            const float diagonal = std::hypot(point.x - fixed.x, (point.y - fixed.y) * aspect);
            const float scale = originDiagonal > 1e-6f ? diagonal / originDiagonal : 1.0f;

            const int fontSize = std::clamp(static_cast<int>(std::lround(originFontSize * scale)), 4, 2000);
            const float applied = static_cast<float>(fontSize) / static_cast<float>(std::max(originFontSize, 1));
            const float width = originWidth * applied;
            const float height = originHeight * applied;
            const bool fixedRight = dragHandle == 0 || dragHandle == 3;
            const bool fixedBottom = dragHandle == 0 || dragHandle == 1;
            const float left = fixedRight ? fixed.x - width : fixed.x;
            const float top = fixedBottom ? fixed.y - height : fixed.y;

            text.style.fontSize = fontSize;
            state.tools.textCtx.style.fontSize = fontSize;   // Metin Bar da izler
            text.y = top;
            if (originBoxWidth > 0.0f) {
                text.boxWidth = originBoxWidth * applied;
                text.x = left;
            } else if (text.style.alignment == Kdata::TextAlignment::CENTER) {
                text.x = left + width * 0.5f;
            } else if (text.style.alignment == Kdata::TextAlignment::RIGHT) {
                text.x = left + width;
            } else {
                text.x = left;
            }
            // Sınır kutusu bir sonraki rasterleştirmeye kadar tahminle güncellenir (tutamaklar fareyi izlesin).
            text.boundsX = left;
            text.boundsY = top;
            text.boundsWidth = width;
            text.boundsHeight = height;
            break;
        }

        default:
            break;
    }
}

void TextTool::update(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                      bool canvasHovered, bool canvasActivated, bool canvasActive, bool canvasReleased) {
    Kdata::Layer* editing = findLayer(state, state.textEdit.layerId);
    if (editing == nullptr) state.textEdit.layerId = -1;

    if (state.tools.activeCanvasTool != Kdata::CanvasTool::TEXT) {
        if (editing != nullptr) finish(state);
        dragMode = DragMode::NONE;
        dragLayerId = -1;
        return;
    }

    // Düzenlenen katman Metin Bar / Özellikler ayarlarını izler.
    if (editing != nullptr) {
        if (!(editing->text.style == state.tools.textCtx.style)) editing->text.style = state.tools.textCtx.style;
    }

    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const Kutil::RoiPoint point = transform.screenToNormalized({mouse.x, mouse.y});
    const int hoveredHandle = (editing != nullptr && !editing->isLocked) ? hitHandle(editing->text, chainOf(state, editing->id), transform, mouse) : -1;

    if (canvasActivated) {
        dragStart = point;
        dragCurrent = point;
        dragMoved = false;
        const int hit = hoveredHandle < 0 ? hitTest(state, point) : -1;

        if (hoveredHandle >= 0) {
            dragMode = hoveredHandle >= 4 ? (hoveredHandle == 4 ? DragMode::RESIZE_LEFT : DragMode::RESIZE_RIGHT)
                                          : DragMode::SCALE;
            dragHandle = hoveredHandle;
            dragLayerId = editing->id;
        } else if (hit >= 0) {
            LayerAdjustments::selectLayer(state, hit);
            dragMode = DragMode::MOVE;
            dragLayerId = state.layers.layers[hit].id;
        } else if (editing != nullptr && editing->text.text.empty()) {
            finish(state);                          // boş metin: yalnızca bitir (katman silinir)
        } else {
            if (editing != nullptr) finish(state);  // bitir ve burada yeni metin aç (bırakınca)
            dragMode = DragMode::CREATE_BOX;
            dragLayerId = -1;
        }

        if (Kdata::Layer* layer = findLayer(state, dragLayerId)) {
            const Kdata::TextContent& text = layer->text;
            dragStart = chainOf(state, layer->id).unmap(point);   // sürükleme katmanın uzayında ölçülür
            dragOriginX = text.x;
            dragOriginY = text.y;
            originBoxWidth = text.boxWidth;
            originFontSize = text.style.fontSize;
            originLeft = text.boundsX;
            originTop = text.boundsY;
            originWidth = text.boundsWidth;
            originHeight = text.boundsHeight;
        }
    }

    if (dragMode != DragMode::NONE) {
        Kdata::Layer* layer = findLayer(state, dragLayerId);
        if (dragMode != DragMode::CREATE_BOX && layer == nullptr) {
            dragMode = DragMode::NONE;
        } else {
            if (canvasActive) {
                const Kutil::TransformChain chain = chainOf(state, layer != nullptr ? layer->id : -1);
                const Kutil::RoiPoint startScreen = transform.normalizedToScreen(chain.map(dragStart));
                if (std::hypot(mouse.x - startScreen.x, mouse.y - startScreen.y) > DRAG_THRESHOLD_PIXELS) dragMoved = true;
                dragCurrent = point;
                if (dragMoved && layer != nullptr) applyDrag(state, *layer, chain.unmap(point), transform);
            }

            if (canvasReleased) {
                if (dragMode == DragMode::CREATE_BOX) {
                    // Tıklama: nokta metni; sürükleme: kutu metni (sol üst köşe + genişlik).
                    const bool boxed = dragMoved && std::fabs(point.x - dragStart.x) * transform.imageWidth() > 12.0f;
                    state.textEdit.pendingX = boxed ? std::min(dragStart.x, point.x) : dragStart.x;
                    state.textEdit.pendingY = boxed ? std::min(dragStart.y, point.y) : dragStart.y;
                    state.textEdit.pendingBoxWidth = boxed ? std::fabs(point.x - dragStart.x) : 0.0f;
                    if (state.tools.lastFiredAction == Kdata::InstantAction::NONE) {
                        state.tools.lastFiredAction = Kdata::InstantAction::LAYER_ADD_TEXT;
                    }
                } else if (layer != nullptr && state.textEdit.layerId != layer->id) {
                    beginEdit(state, layer->id);    // tıklanan / taşınan metin düzenlemeye açılır
                }
                dragMode = DragMode::NONE;
                dragLayerId = -1;
            }
        }
    }

    if (canvasHovered) {
        ImGuiMouseCursor cursor = ImGuiMouseCursor_TextInput;
        if (dragMode == DragMode::MOVE) cursor = ImGuiMouseCursor_ResizeAll;
        else if (dragMode == DragMode::RESIZE_LEFT || dragMode == DragMode::RESIZE_RIGHT || dragMode == DragMode::SCALE) {
            if (Kdata::Layer* layer = findLayer(state, dragLayerId)) cursor = handleCursor(layer->text, chainOf(state, layer->id), transform, dragHandle);
        } else if (dragMode == DragMode::NONE) {
            if (hoveredHandle >= 0) cursor = handleCursor(editing->text, chainOf(state, editing->id), transform, hoveredHandle);
            else if (hitTest(state, point) >= 0) cursor = ImGuiMouseCursor_ResizeAll;
        }
        ImGui::SetMouseCursor(cursor);
    }
}

void TextTool::draw(ImDrawList* drawList, const Kdata::WorkspaceStateData& state,
                    const Kutil::CanvasTransform& transform) const {
    if (drawList == nullptr || state.tools.activeCanvasTool != Kdata::CanvasTool::TEXT) return;

    const ThemePalette& palette = SircaTheme::palette();
    const ImU32 accent = SircaTheme::u32(palette.accent);
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const Kutil::RoiPoint point = transform.screenToNormalized({mouse.x, mouse.y});

    const Kdata::Layer* editingLayer = nullptr;
    for (const Kdata::Layer& layer : state.layers.layers) {
        if (layer.type != Kdata::LayerType::TEXT || !layer.isVisible) continue;
        const bool editing = layer.id == state.textEdit.layerId;
        if (editing) {
            editingLayer = &layer;
            continue;
        }
        ImVec2 min, max;
        screenBox(layer.text, chainOf(state, layer.id), transform, min, max);
        const bool hovered = dragMode == DragMode::NONE && mouse.x >= min.x && mouse.x <= max.x &&
                             mouse.y >= min.y && mouse.y <= max.y;
        drawList->AddRect(min, max, hovered ? SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.7f))
                                            : IM_COL32(255, 255, 255, 60), 3.0f, 0, hovered ? 1.5f : 1.0f);
    }

    // Düzenlenen metin: kutu + tutamaklar
    if (editingLayer != nullptr) {
        const Kdata::TextContent& text = editingLayer->text;
        const Kutil::TransformChain chain = chainOf(state, editingLayer->id);
        Kutil::RoiPoint corners[4];
        for (int i = 0; i < 4; ++i) corners[i] = transform.normalizedToScreen(chain.map(handlePoint(text, i)));
        for (int i = 0; i < 4; ++i) {
            const Kutil::RoiPoint& a = corners[i];
            const Kutil::RoiPoint& b = corners[(i + 1) % 4];
            drawList->AddLine(ImVec2(a.x, a.y), ImVec2(b.x, b.y), accent, 1.5f);
        }
        if (!editingLayer->isLocked) {
            const int hovered = dragMode == DragMode::NONE ? hitHandle(text, chain, transform, mouse) : dragHandle;
            for (int handle = 0; handle < HANDLE_COUNT; ++handle) {
                const Kutil::RoiPoint p = transform.normalizedToScreen(chain.map(handlePoint(text, handle)));
                const bool lit = handle == hovered;
                if (handle < 4) {
                    const float half = lit ? 5.5f : 4.5f;
                    drawList->AddRectFilled(ImVec2(p.x - half, p.y - half), ImVec2(p.x + half, p.y + half),
                                            SircaTheme::u32(palette.text), 2.0f);
                    drawList->AddRect(ImVec2(p.x - half, p.y - half), ImVec2(p.x + half, p.y + half), accent, 2.0f, 0, 1.5f);
                } else {
                    // Kenar tutamağı: kutu kenarı boyunca uzun hap
                    const Kutil::RoiPoint top = transform.normalizedToScreen(chain.map(handlePoint(text, handle == 4 ? 0 : 1)));
                    const bool vertical = std::fabs(top.y - p.y) >= std::fabs(top.x - p.x);
                    const float along = lit ? 9.0f : 7.0f;
                    const float across = 3.5f;
                    const ImVec2 extent = vertical ? ImVec2(across, along) : ImVec2(along, across);
                    drawList->AddRectFilled(ImVec2(p.x - extent.x, p.y - extent.y), ImVec2(p.x + extent.x, p.y + extent.y),
                                            lit ? accent : SircaTheme::u32(palette.text), 3.5f);
                    drawList->AddRect(ImVec2(p.x - extent.x, p.y - extent.y), ImVec2(p.x + extent.x, p.y + extent.y),
                                      accent, 3.5f, 0, 1.2f);
                }
            }
        }
    }

    // Kutu çizimi
    if (dragMode == DragMode::CREATE_BOX && dragMoved) {
        const Kutil::RoiPoint a = transform.normalizedToScreen(dragStart);
        const Kutil::RoiPoint b = transform.normalizedToScreen(dragCurrent);
        const ImVec2 min(std::min(a.x, b.x), std::min(a.y, b.y));
        const ImVec2 max(std::max(a.x, b.x), std::max(a.y, b.y));
        drawList->AddRectFilled(min, max, SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.08f)), 3.0f);
        drawList->AddRect(min, max, accent, 3.0f, 0, 1.5f);
        char label[32];
        std::snprintf(label, sizeof(label), "%.0f px", std::fabs(dragCurrent.x - dragStart.x) * transform.imageWidth());
        drawList->AddText(ImVec2(min.x, max.y + 4.0f), SircaTheme::u32(palette.textMuted), label);
        return;
    }

    // Boş yerde önizleme: yazının boyunda imleç çizgisi + ipucu
    const bool overText = hitTest(state, point) >= 0 ||
                          (editingLayer != nullptr && hitHandle(editingLayer->text, chainOf(state, editingLayer->id), transform, mouse) >= 0);
    if (dragMode == DragMode::NONE && !overText && ImGui::IsWindowHovered() && point.x >= 0.0f && point.x <= 1.0f &&
        point.y >= 0.0f && point.y <= 1.0f) {
        const float lineHeight = std::max(8.0f, state.tools.textCtx.style.fontSize * transform.pixelScale() * 1.2f);
        const ImU32 caret = SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.85f));
        drawList->AddLine(ImVec2(mouse.x, mouse.y), ImVec2(mouse.x, mouse.y + lineHeight), caret, 2.0f);
        drawList->AddLine(ImVec2(mouse.x - 4.0f, mouse.y), ImVec2(mouse.x + 4.0f, mouse.y), caret, 1.5f);
        drawList->AddLine(ImVec2(mouse.x - 4.0f, mouse.y + lineHeight), ImVec2(mouse.x + 4.0f, mouse.y + lineHeight), caret, 1.5f);
        drawList->AddText(ImVec2(mouse.x + 10.0f, mouse.y + lineHeight - ImGui::GetTextLineHeight()),
                          SircaTheme::u32(palette.textFaint), "Tıkla: metin  ·  Sürükle: kutu");
    }
}

void TextTool::drawEditor(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                          const ImVec2& canvasMin, const ImVec2& canvasMax) {
    Kdata::Layer* layer = findLayer(state, state.textEdit.layerId);
    if (layer == nullptr || state.tools.activeCanvasTool != Kdata::CanvasTool::TEXT) return;

    // Esc yazı alanına verilmeden önce yakalanır: ImGui Esc'te metni düzenleme
    // başındaki haline döndürürdü (yazılanlar kaybolurdu).
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        finish(state);
        return;
    }

    // Yazı alanı katmandan yüklenir (yeni düzenleme veya geri alma ile değiştiyse).
    if (bufferLayerId != layer->id || (!ImGui::IsAnyItemActive() && layer->text.text != buffer)) {
        std::snprintf(buffer, sizeof(buffer), "%s", layer->text.text.c_str());
        bufferLayerId = layer->id;
    }

    ImVec2 boxMin, boxMax;
    screenBox(layer->text, chainOf(state, layer->id), transform, boxMin, boxMax);
    const float left = std::clamp(boxMin.x, canvasMin.x + 8.0f, canvasMax.x - EDITOR_WIDTH - 8.0f);
    float top = boxMax.y + 8.0f;
    if (top + EDITOR_HEIGHT > canvasMax.y - 8.0f) top = std::max(canvasMin.y + 8.0f, boxMin.y - EDITOR_HEIGHT - 8.0f);

    const ThemePalette& palette = SircaTheme::palette();
    ImGui::SetCursorScreenPos(ImVec2(left, top));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, SircaTheme::withAlpha(palette.toolboxBg, 0.95f));
    ImGui::PushStyleColor(ImGuiCol_Border, palette.accent);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 8.0f));
    ImGui::BeginChild("##TextEditor", ImVec2(EDITOR_WIDTH, EDITOR_HEIGHT), ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    if (state.textEdit.focusRequested) {
        ImGui::SetKeyboardFocusHere();
        state.textEdit.focusRequested = false;
    }
    if (ImGui::InputTextMultiline("##TextContent", buffer, sizeof(buffer),
                                  ImVec2(-FLT_MIN, EDITOR_HEIGHT - 46.0f))) {
        layer->text.text = buffer;
    }

    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::TextUnformatted("Enter: yeni satır  ·  Esc: bitir");
    ImGui::PopStyleColor();
    ImGui::SameLine(EDITOR_WIDTH - 70.0f);
    const bool done = ImGui::SmallButton("Bitti");

    ImGui::EndChild();
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor(2);

    if (done) finish(state);
}

} // namespace Kui
