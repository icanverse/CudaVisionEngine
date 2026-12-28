#include "Tools/TextTool.h"
#include "Platform/Locale.h"

#include "Data/LayerTree.h"
#include "Processing/LayerAdjustments.h"
#include "Theme/SircaTheme.h"
#include "imgui_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <initializer_list>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DRAG_THRESHOLD_PIXELS = 3.0f;
constexpr float HANDLE_HIT_RADIUS = 9.0f;
constexpr float HANDLE_INNER_RADIUS = 5.0f;     // yazının üstünde: satır başına ve sonuna da tıklanabilsin
constexpr float BORDER_GRAB = 11.0f;            // kutunun dışında, taşımak için tutulan şerit
constexpr float TOOLBAR_GAP = 16.0f;            // araç çubuğu ile kutu arası (tutamaklar sığsın)
constexpr double TYPING_PAUSE = 0.7;            // bu kadar durulunca geri alma adımı kapanır
constexpr double BLINK_PERIOD = 1.06;
constexpr std::size_t MAX_TEXT_BYTES = 16384;
constexpr const char* SAMPLE_TEXT = "Metin yazın";

// Yeni metnin boyutu görüntüye göre: kısa kenarın on dörtte biri (1080 pikselde 77).
int suggestedSize(int shortSide) {
    return std::clamp(static_cast<int>(std::lround(shortSide / 14.0)), 12, 600);
}

// Panodan gelen metin: satır sonu yalnızca \n, sekme boşluk, diğer denetim karakterleri atılır.
std::string cleaned(const char* text) {
    std::string result;
    for (const char* c = text; c != nullptr && *c != '\0'; ++c) {
        const unsigned char byte = static_cast<unsigned char>(*c);
        if (byte == '\t') result += "    ";
        else if (byte == '\n' || byte >= 0x20) result += *c;
    }
    return result;
}

float distanceToSegment(const ImVec2& p, const Kutil::RoiPoint& a, const Kutil::RoiPoint& b) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float length = dx * dx + dy * dy;
    const float t = length > 0.0f ? std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / length, 0.0f, 1.0f) : 0.0f;
    return std::hypot(p.x - a.x - dx * t, p.y - a.y - dy * t);
}

bool insideBounds(const Kdata::TextContent& text, const Kutil::RoiPoint& point) {
    return point.x >= text.boundsX && point.x <= text.boundsX + text.boundsWidth &&
           point.y >= text.boundsY && point.y <= text.boundsY + text.boundsHeight;
}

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
        if (layer.type != Kdata::LayerType::TEXT || layer.isLocked || !Kdata::LayerTree::isShown(state.layers, i)) continue;
        if (insideBounds(layer.text, chainOf(state, layer.id).unmap(canvasPoint))) return i;
    }
    return -1;
}

void TextTool::beginEdit(Kdata::WorkspaceStateData& state, int layerId, const Kutil::RoiPoint* layerPoint,
                         const Kutil::CanvasTransform& transform) {
    Kdata::Layer* layer = findLayer(state, layerId);
    if (layer == nullptr) return;

    // Metin Bar düzenlenen katmanın ayarlarını gösterir.
    state.tools.textCtx.style = layer->text.style;
    state.textEdit.layerId = layerId;

    sessionLayerId = layerId;
    knownText = layer->text.text;
    knownStyle = layer->text.style;
    state.textEdit.isSample = false;
    lastEditTime = -1.0;
    blinkStart = ImGui::GetTime();
    layoutKey = 0;
    updateLayout(*layer, transform);
    if (layerPoint != nullptr) placeCaret(*layer, *layerPoint, transform, false);
    else cursor.moveTo(knownText.size(), false, true);
}

void TextTool::finish(Kdata::WorkspaceStateData& state) {
    Kdata::Layer* layer = findLayer(state, state.textEdit.layerId);
    if (layer != nullptr && (layer->text.text.empty() || (state.textEdit.isSample && layer->text.text == tr(SAMPLE_TEXT)))) {
        // Boş metin katmanı bırakılmaz.
        const auto& layers = state.layers.layers;
        for (int i = 0; i < static_cast<int>(layers.size()); ++i) {
            if (layers[i].id == layer->id) LayerAdjustments::selectLayer(state, i);
        }
        state.tools.lastFiredAction = Kdata::InstantAction::LAYER_DELETE;
    }
    state.textEdit.layerId = -1;
    sessionLayerId = -1;
    state.textEdit.isSample = false;
    typingAllowed = false;
    if (state.tools.activeCanvasTool == Kdata::CanvasTool::TEXT) state.tools.activeCanvasTool = returnTool;
    returnTool = Kdata::CanvasTool::TEXT;
}

bool TextTool::openAtMouse(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) {
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const Kutil::RoiPoint point = transform.screenToNormalized({mouse.x, mouse.y});
    const int hit = hitTest(state, point);
    if (hit < 0) return false;
    LayerAdjustments::selectLayer(state, hit);
    const int layerId = state.layers.layers[hit].id;
    const Kutil::RoiPoint local = chainOf(state, layerId).unmap(point);
    returnTool = state.tools.activeCanvasTool;
    state.tools.activeCanvasTool = Kdata::CanvasTool::TEXT;
    beginEdit(state, layerId, &local, transform);
    return true;
}

bool TextTool::syncStyle(Kdata::WorkspaceStateData& state, Kdata::Layer& layer) {
    Kdata::TextStyle& bar = state.tools.textCtx.style;
    if (!(layer.text.style == knownStyle)) {
        bar = layer.text.style;                 // katman dışarıdan değişti (geri al / yinele)
    } else if (!(bar == knownStyle)) {
        layer.text.style = bar;
        knownStyle = bar;
        return true;
    }
    knownStyle = layer.text.style;
    return false;
}

void TextTool::updateLayout(Kdata::Layer& layer, const Kutil::CanvasTransform& transform) {
    Kdata::TextContent& text = layer.text;
    const int width = std::max(1, static_cast<int>(transform.imageWidth()));
    const int height = std::max(1, static_cast<int>(transform.imageHeight()));

    std::uint64_t key = std::hash<std::string>{}(text.text) ^ (std::hash<std::string>{}(text.style.fontFamily) * 31);
    const auto mix = [&key](double value) { key = (key ^ std::hash<double>{}(value)) * 1099511628211ull; };
    for (const double value : {static_cast<double>(text.x), static_cast<double>(text.y), static_cast<double>(text.boxWidth),
                               static_cast<double>(text.style.fontSize), static_cast<double>(text.style.letterSpacing),
                               static_cast<double>(text.style.lineSpacing), static_cast<double>(text.style.alignment),
                               (text.style.isBold ? 1.0 : 0.0) + (text.style.isItalic ? 2.0 : 0.0),
                               static_cast<double>(width), static_cast<double>(height)}) mix(value);
    key |= 1;
    if (key == layoutKey) return;
    layoutKey = key;
    if (!measurer.measure(text.text, text.x, text.y, text.boxWidth, text.style, width, height, 1.0f, layout)) layout = {};

    // Kutu da hemen güncellenir (pikseller bir kare sonra çizilir).
    text.boundsX = layout.left / width;
    text.boundsY = layout.top / height;
    text.boundsWidth = layout.width / width;
    text.boundsHeight = layout.height / height;
}

void TextTool::placeCaret(const Kdata::Layer& layer, const Kutil::RoiPoint& layerPoint, const Kutil::CanvasTransform& transform,
                          bool extend) {
    if (layer.id != sessionLayerId) return;
    bool lineEnd = false;
    const std::size_t offset = TextCursor::hit(layout, layerPoint.x * transform.imageWidth(), layerPoint.y * transform.imageHeight(), lineEnd);
    cursor.moveTo(offset, extend, lineEnd);
    blinkStart = ImGui::GetTime();
}

bool TextTool::nearBorder(const Kdata::TextContent& text, const Kutil::TransformChain& chain,
                          const Kutil::CanvasTransform& transform, const ImVec2& mouse) {
    if (insideBounds(text, chain.unmap(transform.screenToNormalized({mouse.x, mouse.y})))) return false;
    for (int i = 0; i < 4; ++i) {
        const Kutil::RoiPoint a = transform.normalizedToScreen(chain.map(handlePoint(text, i)));
        const Kutil::RoiPoint b = transform.normalizedToScreen(chain.map(handlePoint(text, (i + 1) % 4)));
        if (distanceToSegment(mouse, a, b) <= BORDER_GRAB) return true;
    }
    return false;
}

bool TextTool::handleKeyboard(Kdata::WorkspaceStateData& state, Kdata::Layer& layer) {
    ImGuiIO& io = ImGui::GetIO();
    std::string& text = layer.text.text;
    const bool command = io.KeyCtrl && !io.KeyAlt;   // AltGr yazı içindir
    const bool shift = io.KeyShift;
    bool changed = false;
    bool moved = false;
    const auto pressed = [](ImGuiKey key) { return ImGui::IsKeyPressed(key, true); };
    const auto insert = [&](const std::string& typed) {
        if (typed.empty() || text.size() + typed.size() > MAX_TEXT_BYTES) return;
        changed |= cursor.insert(text, typed);
    };

    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || (command && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) ||
                                                                   ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)))) {
        finish(state);
        io.InputQueueCharacters.resize(0);
        return false;
    }

    // Örnek metin bütünüyle seçilidir: yazmak, yapıştırmak ve silmek onun yerine geçer; imleç içinde gezmez.
    if (state.textEdit.isSample) cursor.selectAll(text);

    if (pressed(ImGuiKey_LeftArrow)) { cursor.left(text, command, shift); moved = true; }
    if (pressed(ImGuiKey_RightArrow)) { cursor.right(text, command, shift); moved = true; }
    if (pressed(ImGuiKey_UpArrow)) { cursor.up(layout, shift); moved = true; }
    if (pressed(ImGuiKey_DownArrow)) { cursor.down(text, layout, shift); moved = true; }
    if (pressed(ImGuiKey_Home)) {
        if (command) cursor.moveTo(0, shift); else cursor.home(layout, shift);
        moved = true;
    }
    if (pressed(ImGuiKey_End)) {
        if (command) cursor.moveTo(text.size(), shift, true); else cursor.end(layout, shift);
        moved = true;
    }
    if (pressed(ImGuiKey_Backspace)) changed |= cursor.eraseBackward(text, command);
    const bool cutKey = shift && ImGui::IsKeyPressed(ImGuiKey_Delete, false) && cursor.hasSelection();
    if (!cutKey && pressed(ImGuiKey_Delete)) changed |= cursor.eraseForward(text, command);
    if (!command && (pressed(ImGuiKey_Enter) || pressed(ImGuiKey_KeypadEnter))) insert("\n");

    if (command) {
        if (ImGui::IsKeyPressed(ImGuiKey_A, false)) { cursor.selectAll(text); moved = true; }
        const bool cut = ImGui::IsKeyPressed(ImGuiKey_X, false);
        if ((cut || ImGui::IsKeyPressed(ImGuiKey_C, false)) && cursor.hasSelection()) {
            ImGui::SetClipboardText(cursor.selected(text).c_str());
            if (cut) changed |= cursor.eraseBackward(text, false);
        }
        if (pressed(ImGuiKey_V)) insert(cleaned(ImGui::GetClipboardText()));
        if (ImGui::IsKeyPressed(ImGuiKey_B, false)) state.tools.textCtx.style.isBold = !state.tools.textCtx.style.isBold;
        if (ImGui::IsKeyPressed(ImGuiKey_I, false)) state.tools.textCtx.style.isItalic = !state.tools.textCtx.style.isItalic;
        if (ImGui::IsKeyPressed(ImGuiKey_S, false) && !shift) state.saveRequested = true;
        // Geri al belgenin geçmişidir. Yazılanlar bu karenin sonunda adım olur, istek sonraki karede işlenir.
        const bool redo = pressed(ImGuiKey_Y) || (shift && pressed(ImGuiKey_Z));
        if ((redo || pressed(ImGuiKey_Z)) && !changed && state.tools.lastFiredAction == Kdata::InstantAction::NONE) {
            state.tools.lastFiredAction = redo ? Kdata::InstantAction::REDO : Kdata::InstantAction::UNDO;
            lastEditTime = -1.0;
        }
    } else {
        if (cutKey) {
            ImGui::SetClipboardText(cursor.selected(text).c_str());
            changed |= cursor.eraseBackward(text, false);
        }
        std::string typed;
        for (const ImWchar code : io.InputQueueCharacters) {
            const unsigned int c = static_cast<unsigned int>(code);
            if (c < 0x20 || c == 0x7F || (c >= 0xE000 && c <= 0xF8FF)) continue;
            char utf8[5] = {};
            ImTextCharToUtf8(utf8, c);
            typed += utf8;
        }
        insert(typed);
    }
    io.InputQueueCharacters.resize(0);

    if (state.textEdit.isSample) {
        if (changed) state.textEdit.isSample = false;
        else cursor.selectAll(text);
    }
    if (moved && !changed) lastEditTime = -1.0;
    if (moved || changed) blinkStart = ImGui::GetTime();
    return changed;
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
    const bool inside = insideBounds(text, chain.unmap(transform.screenToNormalized({mouse.x, mouse.y})));
    // Ekranda çok küçük kalan yazının içi yalnızca imleçtir.
    if (inside) {
        const Kutil::RoiPoint a = transform.normalizedToScreen(chain.map(handlePoint(text, 0)));
        const Kutil::RoiPoint b = transform.normalizedToScreen(chain.map(handlePoint(text, 3)));
        if (std::hypot(a.x - b.x, a.y - b.y) < 3.0f * HANDLE_HIT_RADIUS) return -1;
    }
    int best = -1;
    float bestDistance = inside ? HANDLE_INNER_RADIUS : HANDLE_HIT_RADIUS;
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
    if (editing == nullptr) {
        state.textEdit.layerId = -1;
        sessionLayerId = -1;
        typingAllowed = false;
    }

    if (state.tools.activeCanvasTool != Kdata::CanvasTool::TEXT) {
        if (editing != nullptr) finish(state);
        returnTool = Kdata::CanvasTool::TEXT;
        dragMode = DragMode::NONE;
        dragLayerId = -1;
        return;
    }

    // Yeni metnin boyutu belgeye göre önerilir; kullanıcı değiştirirse bu belgede onunki kalır.
    Kdata::TextToolContext& context = state.tools.textCtx;
    const int shortSide = std::max(1, static_cast<int>(std::min(transform.imageWidth(), transform.imageHeight())));
    if (context.suggestedSide != shortSide) {
        if (editing == nullptr) context.style.fontSize = suggestedSize(shortSide);
        context.suggestedSide = shortSide;
    }

    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const Kutil::RoiPoint point = transform.screenToNormalized({mouse.x, mouse.y});

    if (editing != nullptr) {
        if (sessionLayerId != editing->id) {
            // Katman yeni eklendi: örnek metin seçili gelir.
            beginEdit(state, editing->id, nullptr, transform);
            state.textEdit.isSample = state.textEdit.created && editing->text.text == tr(SAMPLE_TEXT);
            if (state.textEdit.isSample) cursor.selectAll(editing->text.text);
        }
        state.textEdit.created = false;

        bool changed = syncStyle(state, *editing);
        if (editing->text.text != knownText) {
            cursor.follow(knownText, editing->text.text);
            knownText = editing->text.text;
            state.textEdit.isSample = false;
        }
        updateLayout(*editing, transform);

        // Başka bir alana yazılırken (boyut, font arama) ya da açılır pencere varken klavye tuvalde değildir.
        ImGuiContext& gui = *ImGui::GetCurrentContext();
        typingAllowed = (gui.ActiveId == 0 || canvasActive) && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
        if (typingAllowed) {
            const bool typed = handleKeyboard(state, *editing);
            if (state.textEdit.layerId < 0) return;
            if (typed) {
                knownText = editing->text.text;
                lastEditTime = ImGui::GetTime();
                updateLayout(*editing, transform);
                changed = true;
            }

            // Uygulamanın kısayolları yazarken kapalıdır; giriş yöntemi (IME) imlecin yanında açılır.
            const TextCursor::Place place = cursor.place(layout);
            const Kutil::RoiPoint screen = transform.normalizedToScreen(chainOf(state, editing->id).map(
                {place.x / transform.imageWidth(), place.top / transform.imageHeight()}));
            ImGuiPlatformImeData& ime = gui.PlatformImeData;
            ime.WantVisible = true;
            ime.WantTextInput = true;
            ime.InputPos = ImVec2(screen.x, screen.y);
            ime.InputLineHeight = std::max(8.0f, place.height * transform.pixelScale());
            ime.ViewportId = ImGui::GetWindowViewport()->ID;
        }
        // Değişen metnin pikselleri sonraki karede çizilir; geri alma adımı onlarla birlikte alınır.
        if (changed || (lastEditTime >= 0.0 && ImGui::GetTime() - lastEditTime < TYPING_PAUSE)) {
            state.textEdit.historyHoldFrame = ImGui::GetFrameCount();
        }
    }

    const bool editable = editing != nullptr && !editing->isLocked;
    const Kutil::TransformChain editingChain = editing != nullptr ? chainOf(state, editing->id) : Kutil::TransformChain();
    const int hoveredHandle = editable ? hitHandle(editing->text, editingChain, transform, mouse) : -1;
    const bool overEditing = editing != nullptr && insideBounds(editing->text, editingChain.unmap(point));
    const bool overBorder = editable && hoveredHandle < 0 && nearBorder(editing->text, editingChain, transform, mouse);

    if (canvasActivated) {
        dragStart = point;
        dragCurrent = point;
        dragMoved = false;
        dragMode = DragMode::NONE;
        dragLayerId = -1;
        const int clicks = ImGui::GetIO().MouseClickedCount[ImGuiMouseButton_Left];

        if (hoveredHandle >= 0) {
            dragMode = hoveredHandle >= 4 ? (hoveredHandle == 4 ? DragMode::RESIZE_LEFT : DragMode::RESIZE_RIGHT)
                                          : DragMode::SCALE;
            dragHandle = hoveredHandle;
            dragLayerId = editing->id;
        } else if (overEditing) {
            dragMode = DragMode::SELECT;
            dragLayerId = editing->id;
            lastEditTime = -1.0;
            if (!state.textEdit.isSample) {
                placeCaret(*editing, editingChain.unmap(point), transform, ImGui::GetIO().KeyShift);
                if (clicks == 2) cursor.selectWord(editing->text.text);
                else if (clicks >= 3) cursor.selectParagraph(editing->text.text);
            }
        } else if (overBorder) {
            dragMode = DragMode::MOVE;
            dragLayerId = editing->id;
        } else {
            const int hit = hitTest(state, point);
            const int hitId = hit >= 0 ? state.layers.layers[hit].id : -1;
            if (editing != nullptr) finish(state);
            // Boş metin siliniyorsa ya da araç geri döndüyse bu tık yalnızca bitirir; boş yere tık da öyle.
            const bool stopped = state.tools.lastFiredAction != Kdata::InstantAction::NONE || state.tools.activeCanvasTool != Kdata::CanvasTool::TEXT;
            if (hitId >= 0 && !stopped) {
                LayerAdjustments::selectLayer(state, hit);
                dragMode = DragMode::MOVE;
                dragLayerId = hitId;
            } else if (hitId < 0 && editing == nullptr && !stopped) {
                dragMode = DragMode::CREATE_BOX;
            }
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
        if (state.textEdit.layerId < 0) editing = nullptr;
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
                if (dragMoved && dragMode == DragMode::SELECT) {
                    if (!state.textEdit.isSample) placeCaret(*layer, chain.unmap(point), transform, true);
                } else if (dragMoved && layer != nullptr) {
                    applyDrag(state, *layer, chain.unmap(point), transform);
                    if (layer->id == sessionLayerId) {
                        knownStyle = layer->text.style;
                        updateLayout(*layer, transform);
                    }
                }
            }

            if (canvasReleased) {
                if (dragMode == DragMode::CREATE_BOX) {
                    // Tıklama: nokta metni; sürükleme: kutu metni (sol üst köşe + genişlik).
                    const bool boxed = dragMoved && std::fabs(point.x - dragStart.x) * transform.imageWidth() > 12.0f;
                    state.textEdit.pendingX = boxed ? std::min(dragStart.x, point.x) : dragStart.x;
                    state.textEdit.pendingY = boxed ? std::min(dragStart.y, point.y) : dragStart.y;
                    state.textEdit.pendingBoxWidth = boxed ? std::fabs(point.x - dragStart.x) : 0.0f;
                    state.textEdit.pendingText = tr(SAMPLE_TEXT);
                    if (state.tools.lastFiredAction == Kdata::InstantAction::NONE) {
                        state.tools.lastFiredAction = Kdata::InstantAction::LAYER_ADD_TEXT;
                    }
                } else if (layer != nullptr && state.textEdit.layerId != layer->id) {
                    beginEdit(state, layer->id, dragMoved ? nullptr : &dragStart, transform);   // imleç tıklanan yerde
                }
                dragMode = DragMode::NONE;
                dragLayerId = -1;
            }
        }
    }

    if (canvasHovered) {
        ImGuiMouseCursor shape = ImGuiMouseCursor_TextInput;
        if (dragMode == DragMode::MOVE) shape = dragMoved ? ImGuiMouseCursor_ResizeAll : ImGuiMouseCursor_TextInput;
        else if (dragMode == DragMode::RESIZE_LEFT || dragMode == DragMode::RESIZE_RIGHT || dragMode == DragMode::SCALE) {
            if (Kdata::Layer* layer = findLayer(state, dragLayerId)) shape = handleCursor(layer->text, chainOf(state, layer->id), transform, dragHandle);
        } else if (dragMode == DragMode::NONE && editing != nullptr) {
            if (hoveredHandle >= 0) shape = handleCursor(editing->text, editingChain, transform, hoveredHandle);
            else if (overBorder) shape = ImGuiMouseCursor_ResizeAll;
            else if (!overEditing && hitTest(state, point) < 0) shape = ImGuiMouseCursor_Arrow;   // tık yalnızca bitirir
        }
        ImGui::SetMouseCursor(shape);
    }
}

// Kutu dönüşümü izler; bükülen kenarlar parçalı çizilir.
void TextTool::drawFrame(ImDrawList* drawList, const Kdata::TextContent& text, const Kutil::TransformChain& chain,
                         const Kutil::CanvasTransform& transform, ImU32 color, float thickness) {
    constexpr int PARTS = 16;
    ImVec2 points[4 * PARTS];
    for (int side = 0; side < 4; ++side) {
        const Kutil::RoiPoint a = handlePoint(text, side);
        const Kutil::RoiPoint b = handlePoint(text, (side + 1) % 4);
        for (int i = 0; i < PARTS; ++i) {
            const float t = static_cast<float>(i) / PARTS;
            const Kutil::RoiPoint p = transform.normalizedToScreen(chain.map({a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t}));
            points[side * PARTS + i] = ImVec2(p.x, p.y);
        }
    }
    drawList->AddPolyline(points, 4 * PARTS, color, ImDrawFlags_Closed, thickness);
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
        const Kutil::TransformChain chain = chainOf(state, layer.id);
        const bool hovered = dragMode == DragMode::NONE && insideBounds(layer.text, chain.unmap(point));
        drawFrame(drawList, layer.text, chain, transform, hovered ? SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.7f))
                                                                  : IM_COL32(255, 255, 255, 60), hovered ? 1.5f : 1.0f);
    }

    // Düzenlenen metin: kutu + tutamaklar
    if (editingLayer != nullptr) {
        const Kdata::TextContent& text = editingLayer->text;
        const Kutil::TransformChain chain = chainOf(state, editingLayer->id);
        if (editingLayer->id == sessionLayerId) drawCaret(drawList, chain, transform, !state.textEdit.isSample);
        drawFrame(drawList, text, chain, transform, accent, 1.5f);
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
    if (dragMode == DragMode::NONE && editingLayer == nullptr && hitTest(state, point) < 0 && ImGui::IsWindowHovered() && point.x >= 0.0f && point.x <= 1.0f &&
        point.y >= 0.0f && point.y <= 1.0f) {
        const float lineHeight = std::max(8.0f, state.tools.textCtx.style.fontSize * transform.pixelScale() * 1.2f);
        const ImU32 caret = SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.85f));
        drawList->AddLine(ImVec2(mouse.x, mouse.y), ImVec2(mouse.x, mouse.y + lineHeight), caret, 2.0f);
        drawList->AddLine(ImVec2(mouse.x - 4.0f, mouse.y), ImVec2(mouse.x + 4.0f, mouse.y), caret, 1.5f);
        drawList->AddLine(ImVec2(mouse.x - 4.0f, mouse.y + lineHeight), ImVec2(mouse.x + 4.0f, mouse.y + lineHeight), caret, 1.5f);
        drawList->AddText(ImVec2(mouse.x + 10.0f, mouse.y + lineHeight - ImGui::GetTextLineHeight()),
                          SircaTheme::u32(palette.textFaint), tr("Tıkla: metin  ·  Sürükle: kutu"));
    }
}

void TextTool::drawCaret(ImDrawList* drawList, const Kutil::TransformChain& chain, const Kutil::CanvasTransform& transform, bool showCaret) const {
    const ThemePalette& palette = SircaTheme::palette();
    const auto toScreen = [&](float x, float y) {
        const Kutil::RoiPoint p = transform.normalizedToScreen(chain.map({x / transform.imageWidth(), y / transform.imageHeight()}));
        return ImVec2(p.x, p.y);
    };
    // Bükülmüş yazıda kenarlar eğridir: parçalar yazı yüksekliğinin altıda biri kadar.
    const bool curved = std::any_of(chain.getSteps().begin(), chain.getSteps().end(), [](const Kutil::LayerTransform& step) { return step.isWarped(); });

    if (cursor.hasSelection()) {
        const ImU32 fill = SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.38f));
        const ImDrawListFlags flags = drawList->Flags;
        drawList->Flags &= ~ImDrawListFlags_AntiAliasedFill;   // komşu parçalar arasında iz kalmasın
        for (const Kutil::TextLine& line : layout.lines) {
            const std::size_t begin = std::max(cursor.selectionBegin(), line.offsets.front());
            const std::size_t end = std::min(cursor.selectionEnd(), line.offsets.back());
            if (begin > line.offsets.back() || end < line.offsets.front()) continue;
            const auto at = [&](std::size_t offset) {
                const auto found = std::lower_bound(line.offsets.begin(), line.offsets.end(), offset);
                return line.carets[found == line.offsets.end() ? line.offsets.size() - 1 : static_cast<std::size_t>(found - line.offsets.begin())];
            };
            const float left = at(begin);
            float right = at(end);
            // Seçilen satır sonu da görünür (boş satır dahil).
            if (cursor.selectionEnd() > line.offsets.back() && &line != &layout.lines.back()) right += line.height * 0.2f;
            if (right <= left) continue;
            const int parts = curved ? std::clamp(static_cast<int>(std::ceil((right - left) * 6.0f / std::max(line.height, 1.0f))), 1, 96) : 1;
            const int rows = curved ? 4 : 1;
            for (int i = 0; i < parts; ++i) {
                const float x0 = left + (right - left) * i / parts;
                const float x1 = left + (right - left) * (i + 1) / parts;
                for (int k = 0; k < rows; ++k) {
                    const float y0 = line.top + line.height * k / rows;
                    const float y1 = line.top + line.height * (k + 1) / rows;
                    drawList->AddQuadFilled(toScreen(x0, y0), toScreen(x1, y0), toScreen(x1, y1), toScreen(x0, y1), fill);
                }
            }
        }
        drawList->Flags = flags;
    }

    // Klavye başka yerdeyken imleç yanıp sönmez, soluk durur. Örnek metinde seçim yeter.
    if (!showCaret) return;
    const double phase = std::fmod(ImGui::GetTime() - blinkStart, BLINK_PERIOD);
    if (typingAllowed && phase > BLINK_PERIOD * 0.55) return;
    const TextCursor::Place place = cursor.place(layout);
    constexpr int CARET_PARTS = 6;
    ImVec2 points[CARET_PARTS + 1];
    for (int i = 0; i <= CARET_PARTS; ++i) points[i] = toScreen(place.x, place.top + place.height * i / CARET_PARTS);
    // Her renkte yazının ve görüntünün üstünde seçilsin: koyu dış, açık iç çizgi.
    const float alpha = typingAllowed ? 1.0f : 0.5f;
    drawList->AddPolyline(points, CARET_PARTS + 1, ImGui::GetColorU32(ImVec4(0.0f, 0.0f, 0.0f, 0.65f * alpha)), 0, 3.6f);
    drawList->AddPolyline(points, CARET_PARTS + 1, ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, alpha)), 0, 1.6f);
}

void TextTool::drawToolbar(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform,
                           const ImVec2& areaMin, const ImVec2& areaMax) {
    const Kdata::Layer* layer = findLayer(state, state.textEdit.layerId);
    if (layer == nullptr || layer->id != sessionLayerId || state.tools.activeCanvasTool != Kdata::CanvasTool::TEXT) return;
    if (dragMode != DragMode::NONE && dragMoved) return;   // sürüklerken yolu kapatmasın

    ImVec2 boxMin, boxMax;
    screenBox(layer->text, chainOf(state, layer->id), transform, boxMin, boxMax);
    // Üstte, sığmazsa altta; ikisi de sığmazsa serbest alanın üst kenarında.
    float top = boxMin.y - TOOLBAR_GAP - toolbarSize.y;
    if (top < areaMin.y) top = boxMax.y + TOOLBAR_GAP;
    if (top + toolbarSize.y > areaMax.y) top = areaMin.y;
    const float left = std::clamp((boxMin.x + boxMax.x - toolbarSize.x) * 0.5f, areaMin.x, std::max(areaMin.x, areaMax.x - toolbarSize.x));
    ImGui::SetCursorScreenPos(ImVec2(std::floor(left), std::floor(top)));
    toolbarSize = toolbar.renderCompact(state.tools.textCtx.style);
}

} // namespace Kui
