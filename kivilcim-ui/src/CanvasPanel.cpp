#include "CanvasPanel.h"
#include "Platform/Locale.h"
#include "Data/WorkspaceStateData.h" // Kdata namespace'i ve struct'ları için
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>

using Kcore::tr;

namespace {

constexpr float MIN_ZOOM = 0.10f;
constexpr float MAX_ZOOM = 32.0f;
constexpr float WHEEL_ZOOM_STEP = 1.10f;
constexpr float BUTTON_ZOOM_STEP = 1.25f;
constexpr float MIN_FIT_SIDE = 120.0f;     // serbest alan en az bu kadar
constexpr float FADE_DISTANCE = 96.0f;     // ızgaranın serbest alan dışında sönme mesafesi
constexpr float STATUS_MARGIN = 12.0f;

ImVec2 toImVec(const Kutil::RoiPoint& point) {
    return {point.x, point.y};
}

bool isPaintTool(Kdata::CanvasTool tool) {
    return tool == Kdata::CanvasTool::BRUSH || tool == Kdata::CanvasTool::ERASE || tool == Kdata::CanvasTool::CLONE_STAMP ||
           tool == Kdata::CanvasTool::HEAL || tool == Kdata::CanvasTool::LIQUIFY;
}

bool isRetouchTool(Kdata::CanvasTool tool) {
    return tool == Kdata::CanvasTool::CLONE_STAMP || tool == Kdata::CanvasTool::HEAL;
}

bool isSelectionTool(Kdata::CanvasTool tool) {
    return tool == Kdata::CanvasTool::SELECT_RECTANGLE || tool == Kdata::CanvasTool::SELECT_FREE;
}

const char* toolHint(Kdata::CanvasTool tool) {
    if (isSelectionTool(tool)) return tr("Shift: ekle  ·  Alt: çıkar  ·  Shift+Alt: kesişim  ·  Ctrl+D: seçimi kaldır");
    if (tool == Kdata::CanvasTool::CROP) return tr("Tutamakları sürükle  ·  Enter: uygula  ·  Esc: vazgeç");
    if (tool == Kdata::CanvasTool::TRANSFORM) return tr("Köşe: ölçek  ·  Dışı: döndür  ·  İçi: taşı  ·  Shift: oran / 15°  ·  Alt: ortadan  ·  Enter: bitti  ·  Esc: vazgeç");
    if (tool == Kdata::CanvasTool::SELECT_WAND) return tr("Tıkla: benzer rengi seç  ·  Shift: ekle  ·  Alt: çıkar  ·  Shift+Alt: kesişim  ·  Ctrl+D: seçimi kaldır");
    if (isRetouchTool(tool)) return tr("Alt+tık: kaynak seç  ·  Boya: rötuş katmanına yazar  ·  Seçim varsa yalnızca içine");
    if (tool == Kdata::CanvasTool::LIQUIFY) return tr("İt: sürükle  ·  Şişir, büz, döndür: basılı tut  ·  Alt: tersi  ·  Seçim varsa yalnızca içine");
    if (tool == Kdata::CanvasTool::COLOR_PICKER) return tr("Tıkla ya da basılı gezdir: rengi fırçaya, şekle ve yeni metne verir");
    if (tool == Kdata::CanvasTool::SHAPES) return tr("Sürükle: çiz  ·  Shift: eşit / 45°  ·  Alt: ortadan  ·  Vektör: tıkla, Enter ile bitir  ·  Esc: seçimi bırak");
    if (tool == Kdata::CanvasTool::GRADIENT) return tr("Sürükle: geçişin başı ve sonu  ·  Shift: 45°  ·  Uçları ya da çizgiyi sürükle: değiştir  ·  Seçim varsa yalnızca içine");
    if (tool == Kdata::CanvasTool::BRUSH) return tr("Seçim varsa yalnızca içine boyar  ·  Alt: renk al  ·  Orta tuş: kaydır");
    if (isPaintTool(tool)) return tr("Seçim varsa yalnızca içine boyar  ·  Orta tuş: kaydır");
    if (tool == Kdata::CanvasTool::MOVE) return tr("Seçim varsa sürükle: pikselleri taşı  ·  Yoksa tuvali kaydır");
    if (tool == Kdata::CanvasTool::SELECT_MAGNETIC) return tr("Tıkla: çapa  ·  Başlangıca tıkla / çift tık / Enter: kapat  ·  Backspace: geri  ·  Esc: vazgeç");
    if (tool == Kdata::CanvasTool::TEXT) return tr("Tıkla: yeni metin  ·  Sürükle: kutu  ·  Metne tıkla: düzenle  ·  Kenarından tut: taşı  ·  Esc: bitir");
    return tr("Orta tuş: kaydır  ·  Tekerlek: yakınlaştır  ·  Çift tık: sıfırla");
}

} // namespace

CanvasPanel::CanvasPanel() = default;
CanvasPanel::~CanvasPanel() = default;

void CanvasPanel::handleViewActions(Kdata::WorkspaceStateData* state) {
    Kdata::ViewportData& view = state->viewport;
    switch (state->tools.lastFiredAction) {
        case Kdata::InstantAction::CANVAS_TURN_LEFT:
            view.quarterTurns = (view.quarterTurns + 1) % 4;
            break;
        case Kdata::InstantAction::CANVAS_TURN_RIGHT:
            view.quarterTurns = (view.quarterTurns + 3) % 4;
            break;
        case Kdata::InstantAction::CANVAS_ZOOM_IN:
            view.zoomLevel = std::min(view.zoomLevel * BUTTON_ZOOM_STEP, MAX_ZOOM);
            break;
        case Kdata::InstantAction::CANVAS_ZOOM_OUT:
            view.zoomLevel = std::max(view.zoomLevel / BUTTON_ZOOM_STEP, MIN_ZOOM);
            break;
        case Kdata::InstantAction::MIRROR_HORIZONTAL:
            view.mirrorHorizontal = !view.mirrorHorizontal;
            break;
        case Kdata::InstantAction::MIRROR_VERTICAL:
            view.mirrorVertical = !view.mirrorVertical;
            break;
        default:
            return;
    }
    state->tools.lastFiredAction = Kdata::InstantAction::NONE;
}

Kutil::CanvasTransform CanvasPanel::makeTransform(const Kdata::WorkspaceStateData* state,
                                                  const ImVec2& canvasMin, const ImVec2& canvasSize,
                                                  bool showFullImage) {
    const float imageWidth = static_cast<float>(std::max(state->project.projectWidth, 1));
    const float imageHeight = static_cast<float>(std::max(state->project.projectHeight, 1));

    // Kırpma aracı açıkken tamamı, değilse kırpılmış bölge görünür.
    Kutil::ViewRect visible{0.0f, 0.0f, imageWidth, imageHeight};
    if (!showFullImage && state->crop.isCropped()) {
        visible = {state->crop.left * imageWidth, state->crop.top * imageHeight,
                   state->crop.width() * imageWidth, state->crop.height() * imageHeight};
    }

    Kutil::CanvasView view;
    view.zoom = state->viewport.zoomLevel;
    view.panX = state->viewport.cameraPosX;
    view.panY = state->viewport.cameraPosY;
    view.quarterTurns = state->viewport.quarterTurns;
    view.mirrorHorizontal = state->viewport.mirrorHorizontal;
    view.mirrorVertical = state->viewport.mirrorVertical;

    return Kutil::CanvasTransform(canvasMin.x, canvasMin.y, canvasSize.x, canvasSize.y,
                                  imageWidth, imageHeight, visible, view);
}

void CanvasPanel::drawTexture(ImDrawList* drawList, unsigned int textureId, const Kutil::CanvasTransform& transform) {
    if (textureId == 0) return;
    const auto corners = transform.visibleCornersOnScreen();
    const auto uv = transform.visibleCornersUv();
    drawList->AddImageQuad(
        (ImTextureID)(intptr_t)textureId,
        toImVec(corners[0]), toImVec(corners[1]), toImVec(corners[2]), toImVec(corners[3]),
        toImVec(uv[0]), toImVec(uv[1]), toImVec(uv[2]), toImVec(uv[3])
    );
}

const char* CanvasPanel::hintFor(Kdata::CanvasTool tool) {
    return toolHint(tool);
}

void CanvasPanel::render(
    Kdata::WorkspaceStateData* state,
    unsigned int compositeTextureId,
    float displayWidth,
    float displayHeight,
    float leftInset,    // Araç kutularının kapladığı kenarlar: görüntü kalan serbest
    float rightInset,   // alana sığdırılır ve ortalanır; tuvalin kendisi tüm alanı kaplar.
    float topInset,
    float bottomInset
) {
    if (!state) return;

    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    handleViewActions(state);

    // ------------------------------------------------ alanlar
    // Tuval çalışma alanının tamamıdır (kenar / çerçeve yok); serbest alan görüntünün sığdığı yerdir.
    const ImVec2 contentMin = ImGui::GetWindowPos();
    const ImVec2 contentSize(std::max(displayWidth, 1.0f), std::max(displayHeight, 1.0f));
    const ImVec2 contentMax(contentMin.x + contentSize.x, contentMin.y + contentSize.y);

    const ImVec2 fitMin(contentMin.x + leftInset, contentMin.y + topInset);
    const ImVec2 fitSize(std::max(contentSize.x - leftInset - rightInset, MIN_FIT_SIDE),
                         std::max(contentSize.y - topInset - bottomInset, MIN_FIT_SIDE));
    const ImVec2 fitMax(fitMin.x + fitSize.x, fitMin.y + fitSize.y);
    const ImVec2 fitCenter(fitMin.x + fitSize.x * 0.5f, fitMin.y + fitSize.y * 0.5f);

    ImGui::SetCursorScreenPos(contentMin);
    ImGui::InvisibleButton("CanvasInteraction", contentSize);
    const bool hovered = ImGui::IsItemHovered();      // araç kutularının üstünde false
    bool activated = ImGui::IsItemActivated();
    const bool active = ImGui::IsItemActive();
    const bool released = ImGui::IsItemDeactivated();

    const Kdata::CanvasTool tool = state->tools.activeCanvasTool;
    const bool rangeDrag = Kui::ColorRangeTool::enabled(*state);   // renk aralığını görüntüden ayarlama
    const bool navigationTool = !rangeDrag && (tool == Kdata::CanvasTool::NONE || tool == Kdata::CanvasTool::MOVE);
    ImGuiIO& io = ImGui::GetIO();

    // ------------------------------------------------ gezinme
    if (hovered && io.MouseWheel != 0.0f) {
        // Yakınlaştırma imlecin altındaki noktayı sabit tutar.
        const float target = std::clamp(
            state->viewport.zoomLevel * (io.MouseWheel > 0.0f ? WHEEL_ZOOM_STEP : 1.0f / WHEEL_ZOOM_STEP),
            MIN_ZOOM, MAX_ZOOM);
        Kutil::CanvasView view;
        view.zoom = state->viewport.zoomLevel;
        view.panX = state->viewport.cameraPosX;
        view.panY = state->viewport.cameraPosY;
        const Kutil::CanvasView zoomed = Kutil::CanvasTransform::zoomAround(
            view, target, io.MousePos.x, io.MousePos.y, fitCenter.x, fitCenter.y);
        state->viewport.zoomLevel = zoomed.zoom;
        state->viewport.cameraPosX = zoomed.panX;
        state->viewport.cameraPosY = zoomed.panY;
    }

    if (hovered && ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.0f)) {
        state->viewport.cameraPosX += io.MouseDelta.x;
        state->viewport.cameraPosY += io.MouseDelta.y;
    }

    // Taşıma aracı seçim varken pikselleri taşır; seçim yokken tuvali kaydırır.
    const bool movesPixels = tool == Kdata::CanvasTool::MOVE && (state->selection.hasSelection() || movingPixels);

    if (navigationTool) {
        // El aracı (ve araç seçilmemişken) sol tuşla da kaydırır.
        if (!movesPixels && active && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f)) {
            state->viewport.cameraPosX += io.MouseDelta.x;
            state->viewport.cameraPosY += io.MouseDelta.y;
        }
        // Çift tık: metnin ya da şeklin üstündeyse onu düzenler, değilse görünümü sıfırlar.
        if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) &&
            !textTool.openAtMouse(*state, makeTransform(state, fitMin, fitSize, false)) &&
            !shapeTool.openAtMouse(*state, makeTransform(state, fitMin, fitSize, false))) {
            state->viewport.zoomLevel = 1.0f;
            state->viewport.cameraPosX = 0.0f;
            state->viewport.cameraPosY = 0.0f;
        }
        if (hovered && tool == Kdata::CanvasTool::MOVE) {
            ImGui::SetMouseCursor(movesPixels || active ? ImGuiMouseCursor_ResizeAll : ImGuiMouseCursor_Hand);
        }
    }

    // ------------------------------------------------ araçlar
    const bool hasImage = compositeTextureId != 0 && state->project.projectWidth > 0 && state->project.projectHeight > 0;

    if (hasImage) {
        const Kutil::CanvasTransform fullTransform = makeTransform(state, fitMin, fitSize, true);
        const Kutil::CanvasTransform croppedTransform = makeTransform(state, fitMin, fitSize, false);
        if (Kui::ColorRangeTool::pickParameter(*state, croppedTransform, hovered, activated)) activated = false;

        if (isSelectionTool(tool)) {
            selectionTool.update(*state, croppedTransform, activated, active, released);
        } else if (selectionTool.isDragging()) {
            selectionTool.cancel();
        }
        if (tool == Kdata::CanvasTool::SELECT_WAND && activated) pickColor(*state, croppedTransform);
        cropTool.update(*state, fullTransform, hovered, activated, active);
        transformTool.update(*state, croppedTransform, hovered, tool == Kdata::CanvasTool::TRANSFORM && activated, active);
        handleColorPick(state, croppedTransform, hovered, activated, active);
        handlePaintInput(state, croppedTransform, isPaintTool(tool) && activated && !pickingColor, active, released);
        shapeTool.update(*state, croppedTransform, hovered, tool == Kdata::CanvasTool::SHAPES && activated, active, released);
        gradientTool.update(*state, croppedTransform, hovered, tool == Kdata::CanvasTool::GRADIENT && activated, active, released);
        textTool.update(*state, croppedTransform, hovered, tool == Kdata::CanvasTool::TEXT && activated, active, released);
        handleMoveInput(state, croppedTransform, movesPixels && activated, active, released);
        rangeTool.update(*state, croppedTransform, hovered, activated, active);
        magneticTool.update(*state, croppedTransform, hovered, tool == Kdata::CanvasTool::SELECT_MAGNETIC && activated);
    }

    state->viewport.screenScale = makeTransform(state, fitMin, fitSize, false).pixelScale() * ImGui::GetWindowViewport()->FramebufferScale.x;

    // ------------------------------------------------ çizim
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->PushClipRect(contentMin, contentMax, true);

    drawGrid(drawList, contentMin, contentMax, fitMin, fitMax, state->viewport.cameraPosX, state->viewport.cameraPosY);

    if (hasImage) {
        // Kırpma aracı onaylandıysa bu karede kırpılmış görünüm çizilir.
        const Kutil::CanvasTransform transform = makeTransform(state, fitMin, fitSize, cropTool.isEditing());

        drawTexture(drawList, compositeTextureId, transform);
        drawTexture(drawList, state->selection.overlayTextureId, transform);

        selectionTool.draw(drawList, transform);
        cropTool.draw(drawList, transform, contentMin, contentMax);
        if (state->colorPick.active) drawColorPick(drawList, *state);
        else if (hovered && isPaintTool(tool)) drawBrushCursor(drawList, state, transform);
        shapeTool.draw(drawList, *state, transform);
        gradientTool.draw(drawList, *state, transform);
        textTool.draw(drawList, *state, transform);
        transformTool.draw(drawList, *state, transform);
        magneticTool.draw(drawList, *state, transform);
        rangeTool.draw(drawList);
    } else {
        const char* emptyText = tr("Tuval boş veya görsel yüklenmedi");
        const ImVec2 textSize = ImGui::CalcTextSize(emptyText);
        drawList->AddText(ImVec2(fitCenter.x - textSize.x * 0.5f, fitCenter.y - textSize.y * 0.5f),
                          Kui::SircaTheme::u32(palette.textFaint), emptyText);
    }

    // Bilgi (boyut, araç ipucu) alttaki sayfa panelinin barında (PageStrip).
    drawList->PopClipRect();

    // Düzenlenen metnin küçük araç çubuğu ImGui öğeleridir; tuvalin üstünde, serbest alanın içinde durur.
    if (hasImage) {
        textTool.drawToolbar(*state, makeTransform(state, fitMin, fitSize, false), fitMin, fitMax);
    }
}

// Seçili pikselleri taşıma: kayma, sürüklemenin başından beri normalize fark olarak yazılır
// (döndürülmüş / aynalanmış görünümde de görüntü eksenlerinde doğru).
void CanvasPanel::handleMoveInput(Kdata::WorkspaceStateData* state, const Kutil::CanvasTransform& transform,
                                  bool activated, bool active, bool released) {
    Kdata::MoveInput& input = state->moveInput;
    const ImVec2 mouse = ImGui::GetIO().MousePos;

    if (activated) {
        movingPixels = true;
        moveStartPoint = mouse;
        input.began = true;
        input.offsetX = 0.0f;
        input.offsetY = 0.0f;
    }
    if (!movingPixels) return;

    const Kutil::RoiPoint start = transform.screenToNormalized({moveStartPoint.x, moveStartPoint.y});
    const Kutil::RoiPoint now = transform.screenToNormalized({mouse.x, mouse.y});
    input.offsetX = now.x - start.x;
    input.offsetY = now.y - start.y;
    input.active = active;

    if (released || !active || state->tools.activeCanvasTool != Kdata::CanvasTool::MOVE) {
        input.ended = true;
        input.active = false;
        movingPixels = false;
    }
}

// Fırça noktaları normalize olarak yazılır; ekranda 1 pikselden kısa hareket atlanır.
void CanvasPanel::handlePaintInput(Kdata::WorkspaceStateData* state, const Kutil::CanvasTransform& transform,
                                   bool activated, bool active, bool released) {
    Kdata::CanvasStroke& stroke = state->stroke;
    if (state->tools.activeCanvasTool == Kdata::CanvasTool::LIQUIFY) {
        const int shortSide = std::max(1, static_cast<int>(std::min(transform.imageWidth(), transform.imageHeight())));
        Kdata::LiquifyToolContext& context = state->tools.liquifyCtx;
        if (context.suggestedSide != shortSide) {   // ilk boyut belgeye göre; kullanıcı değiştirirse onunki kalır
            context.radius = std::clamp(shortSide * 0.12f, 5.0f, 2000.0f);
            context.suggestedSide = shortSide;
        }
    }
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const auto push = [&](const ImVec2& screen) {
        stroke.points.push_back(transform.screenToNormalized({screen.x, screen.y}));
        lastPaintPoint = screen;
    };

    if (activated && isRetouchTool(state->tools.activeCanvasTool)) {
        Kdata::RetouchToolContext& retouch = state->tools.retouchCtx;
        if (ImGui::GetIO().KeyAlt) {   // kaynak noktası
            const Kutil::RoiPoint point = transform.screenToNormalized({mouse.x, mouse.y});
            retouch.hasSource = true;
            retouch.sourceX = std::clamp(point.x, 0.0f, 1.0f);
            retouch.sourceY = std::clamp(point.y, 0.0f, 1.0f);
            retouch.hasOffset = false;
            retouch.automaticSource = false;
            return;
        }
        const bool automatic = state->tools.activeCanvasTool == Kdata::CanvasTool::HEAL && retouch.automaticSource;
        if (!automatic && !retouch.hasSource) return;   // ipucu ve Özellikler kaynağı seçmeyi söyler
    }
    const bool liquify = state->tools.activeCanvasTool == Kdata::CanvasTool::LIQUIFY;
    stroke.seconds = ImGui::GetIO().DeltaTime;
    stroke.reversed = ImGui::GetIO().KeyAlt;
    if (activated) {
        painting = true;
        stroke.began = true;
        stroke.tool = state->tools.activeCanvasTool;
        push(mouse);
        return;
    }
    if (!painting) return;

    // Araç değişti ya da tuş bırakıldı: vuruş biter.
    if (released || !active || !isPaintTool(state->tools.activeCanvasTool)) {
        if (active) push(mouse);
        stroke.ended = true;
        painting = false;
        return;
    }

    const float dx = mouse.x - lastPaintPoint.x;
    const float dy = mouse.y - lastPaintPoint.y;
    if (liquify || dx * dx + dy * dy >= 1.0f) push(mouse);   // sıvılaştırma dururken de sürer
}

void CanvasPanel::handleColorPick(Kdata::WorkspaceStateData* state, const Kutil::CanvasTransform& transform, bool hovered,
                                  bool activated, bool active) {
    const Kdata::CanvasTool tool = state->tools.activeCanvasTool;
    const ImGuiIO& io = ImGui::GetIO();
    const bool ready = tool == Kdata::CanvasTool::COLOR_PICKER || (tool == Kdata::CanvasTool::BRUSH && io.KeyAlt && !painting);
    if (ready && activated) pickingColor = true;
    if (!active) pickingColor = false;

    Kdata::ColorPickInput& input = state->colorPick;
    const Kutil::RoiPoint point = transform.screenToNormalized({io.MousePos.x, io.MousePos.y});
    input.active = (pickingColor || (ready && hovered && !active)) && point.x >= 0.0f && point.y >= 0.0f && point.x < 1.0f && point.y < 1.0f;
    input.commit = input.active && pickingColor;
    input.x = point.x;
    input.y = point.y;
    if (!input.active) input.valid = false;
    if (input.active) ImGui::SetMouseCursor(ImGuiMouseCursor_None);
}

// İmlecin çevresinde halka: üst yarısı imlecin altındaki renk, alt yarısı şu anki fırça rengi.
void CanvasPanel::drawColorPick(ImDrawList* drawList, const Kdata::WorkspaceStateData& state) {
    constexpr float RADIUS = 30.0f, WIDTH = 13.0f, PI = 3.14159265f;
    const Kdata::ColorPickInput& pick = state.colorPick;
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const float* current = state.tools.brushCtx.color;
    const ImU32 old = ImGui::ColorConvertFloat4ToU32(ImVec4(current[0], current[1], current[2], 1.0f));
    const ImU32 fresh = pick.valid ? ImGui::ColorConvertFloat4ToU32(ImVec4(pick.color[0], pick.color[1], pick.color[2], 1.0f)) : old;

    drawList->AddCircle(mouse, RADIUS, IM_COL32(0, 0, 0, 150), 64, WIDTH + 5.0f);
    drawList->AddCircle(mouse, RADIUS, IM_COL32(255, 255, 255, 235), 64, WIDTH + 2.5f);
    drawList->PathArcTo(mouse, RADIUS, PI, 2.0f * PI, 40);
    drawList->PathStroke(fresh, 0, WIDTH);
    drawList->PathArcTo(mouse, RADIUS, 0.0f, PI, 40);
    drawList->PathStroke(old, 0, WIDTH);
    for (const auto& [color, thickness] : {std::pair{IM_COL32(0, 0, 0, 190), 3.0f}, std::pair{IM_COL32(255, 255, 255, 240), 1.2f}}) {
        for (const float sign : {-1.0f, 1.0f}) {
            drawList->AddLine(ImVec2(mouse.x + sign * 3.0f, mouse.y), ImVec2(mouse.x + sign * 9.0f, mouse.y), color, thickness);
            drawList->AddLine(ImVec2(mouse.x, mouse.y + sign * 3.0f), ImVec2(mouse.x, mouse.y + sign * 9.0f), color, thickness);
        }
    }
    if (!pick.valid) return;
    char hex[16];
    std::snprintf(hex, sizeof(hex), "#%02X%02X%02X", static_cast<int>(pick.color[0] * 255.0f + 0.5f),
                  static_cast<int>(pick.color[1] * 255.0f + 0.5f), static_cast<int>(pick.color[2] * 255.0f + 0.5f));
    const ImVec2 size = ImGui::CalcTextSize(hex);
    const ImVec2 at(mouse.x - size.x * 0.5f, mouse.y + RADIUS + WIDTH);
    drawList->AddRectFilled(ImVec2(at.x - 7.0f, at.y - 3.0f), ImVec2(at.x + size.x + 7.0f, at.y + size.y + 3.0f), IM_COL32(15, 15, 20, 215), 6.0f);
    drawList->AddText(at, IM_COL32(255, 255, 255, 240), hex);
}

// Sihirli değnek: tıklanan yer Kui::ColorSelectPipeline'a bırakılır. Görüntünün dışına tıklamak seçimi kaldırır.
void CanvasPanel::pickColor(Kdata::WorkspaceStateData& state, const Kutil::CanvasTransform& transform) {
    const ImGuiIO& io = ImGui::GetIO();
    const Kutil::RoiPoint point = transform.screenToNormalized({io.MousePos.x, io.MousePos.y});
    Kdata::ColorSelectInput& input = state.colorSelect;
    input.operation = Kui::SelectionTool::currentOperation(state.tools.selectionCtx);
    if (point.x < 0.0f || point.y < 0.0f || point.x >= 1.0f || point.y >= 1.0f) {
        if (input.operation == Kutil::SelectionOperation::REPLACE) state.selection.clear();
        return;
    }
    input.requested = true;
    input.addSample = io.KeyShift && !io.KeyAlt;
    input.x = point.x;
    input.y = point.y;
}

// Fırça ucunun ekrandaki boyutu: koyu gölgeli açık çember.
void CanvasPanel::drawBrushCursor(ImDrawList* drawList, const Kdata::WorkspaceStateData* state,
                                  const Kutil::CanvasTransform& transform) const {
    const bool erasing = state->tools.activeCanvasTool == Kdata::CanvasTool::ERASE;
    const Kdata::RetouchToolContext& retouch = state->tools.retouchCtx;
    const bool retouching = isRetouchTool(state->tools.activeCanvasTool);
    const bool liquify = state->tools.activeCanvasTool == Kdata::CanvasTool::LIQUIFY;
    const float radius = (liquify ? state->tools.liquifyCtx.radius : erasing ? state->tools.eraseCtx.radius : retouching ? retouch.radius : state->tools.brushCtx.radius) * transform.pixelScale();
    const float hardness = retouching ? retouch.hardness : state->tools.brushCtx.hardness;
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const int segments = std::clamp(static_cast<int>(radius * 0.8f), 16, 96);

    drawList->AddCircle(mouse, std::max(radius, 1.5f), IM_COL32(0, 0, 0, 150), segments, 2.5f);
    drawList->AddCircle(mouse, std::max(radius, 1.5f), IM_COL32(255, 255, 255, 230), segments, 1.0f);
    if (!erasing && !liquify && hardness < 0.99f && radius > 6.0f) {
        // Sertlik yarıçapı (bu çemberin içi tam örtücü)
        drawList->AddCircle(mouse, radius * hardness, IM_COL32(255, 255, 255, 70), segments, 1.0f);
    }
    const bool automatic = state->tools.activeCanvasTool == Kdata::CanvasTool::HEAL && retouch.automaticSource;
    if (retouching && retouch.hasSource && !automatic) {
        // Okunan yer: ilk vuruştan sonra (hizalıysa) fırçayla birlikte ilerler.
        Kutil::RoiPoint source{retouch.sourceX, retouch.sourceY};
        if (retouch.hasOffset && (retouch.aligned || painting)) {
            const Kutil::RoiPoint here = transform.screenToNormalized({mouse.x, mouse.y});
            source = {here.x + retouch.offsetX, here.y + retouch.offsetY};
        }
        const ImVec2 at = toImVec(transform.normalizedToScreen(source));
        for (const auto& [color, thickness] : {std::pair{IM_COL32(0, 0, 0, 170), 3.0f}, std::pair{IM_COL32(255, 255, 255, 235), 1.2f}}) {
            drawList->AddLine(ImVec2(at.x - 7.0f, at.y), ImVec2(at.x + 7.0f, at.y), color, thickness);
            drawList->AddLine(ImVec2(at.x, at.y - 7.0f), ImVec2(at.x, at.y + 7.0f), color, thickness);
        }
    }
}

// Alt ortada bilgi hapı: proje adı, yakınlaştırma, görünen boyut ve araç ipucu.
void CanvasPanel::drawStatus(ImDrawList* drawList, const Kdata::WorkspaceStateData* state,
                             const ImVec2& fitMin, const ImVec2& fitMax) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    char info[160];
    const std::string name = state->project.name.empty() ? tr("İsimsiz Proje") : state->project.name;
    if (state->project.projectWidth > 0 && state->project.projectHeight > 0) {
        const int shownWidth = static_cast<int>(std::lround(state->project.projectWidth * state->crop.width()));
        const int shownHeight = static_cast<int>(std::lround(state->project.projectHeight * state->crop.height()));
        std::snprintf(info, sizeof(info), "%.0f%%  ·  %d × %d%s", state->viewport.zoomLevel * 100.0f,
                      shownWidth, shownHeight, state->crop.isCropped() ? tr("  ·  kırpıldı") : "");
    } else {
        std::snprintf(info, sizeof(info), "%.0f%%", state->viewport.zoomLevel * 100.0f);
    }

    Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
    const char* hint = toolHint(state->tools.activeCanvasTool);
    const float gap = 14.0f;
    const ImVec2 nameSize = ImGui::CalcTextSize(name.c_str());
    const ImVec2 infoSize = ImGui::CalcTextSize(info);
    const ImVec2 hintSize = ImGui::CalcTextSize(hint);

    const float padding = 12.0f;
    const float available = fitMax.x - fitMin.x - 2.0f * STATUS_MARGIN;
    const float baseWidth = nameSize.x + gap + infoSize.x;
    const bool showHint = baseWidth + gap + hintSize.x + 2.0f * padding <= available;
    const float width = baseWidth + (showHint ? gap + hintSize.x : 0.0f) + 2.0f * padding;
    if (width > available) {
        Kui::SircaTheme::popFont();
        return;   // dar alanda gizlenir
    }

    const float height = nameSize.y + 10.0f;
    const ImVec2 pillMin((fitMin.x + fitMax.x - width) * 0.5f, fitMax.y - height - STATUS_MARGIN);
    const ImVec2 pillMax(pillMin.x + width, pillMin.y + height);
    drawList->AddRectFilled(pillMin, pillMax, Kui::SircaTheme::u32(Kui::SircaTheme::withAlpha(palette.toolboxBg, 0.82f)),
                            height * 0.5f);
    drawList->AddRect(pillMin, pillMax, Kui::SircaTheme::u32(palette.toolboxBorder), height * 0.5f);

    float x = pillMin.x + padding;
    const float y = pillMin.y + 5.0f;
    drawList->AddText(ImVec2(x, y), Kui::SircaTheme::u32(palette.accent), name.c_str());
    x += nameSize.x + gap;
    drawList->AddText(ImVec2(x, y), Kui::SircaTheme::u32(palette.textMuted), info);
    x += infoSize.x + gap;
    if (showHint) drawList->AddText(ImVec2(x, y), Kui::SircaTheme::u32(palette.textFaint), hint);
    Kui::SircaTheme::popFont();
}

// Izgara serbest alanda tam görünür, dışına doğru FADE_DISTANCE boyunca söner;
// araç kutularının altında ve pencere kenarlarında çizgi kalmaz. Zemin çalışma
// alanı penceresinin gradyanıdır (tuval ayrıca zemin boyamaz).
void CanvasPanel::drawGrid(ImDrawList* drawList, const ImVec2& min, const ImVec2& max,
                           const ImVec2& fitMin, const ImVec2& fitMax, float panX, float panY) const {
    const ImVec4 gridColor = Kui::SircaTheme::palette().canvasGrid;
    constexpr float GRID_SIZE = 32.0f;
    constexpr float LINE_WIDTH = 1.0f;

    // Bir koordinatın, serbest aralığa göre görünürlüğü (içeride 1, dışarıda doğrusal sönüm).
    const auto visibility = [](float value, float low, float high) {
        if (value >= low && value <= high) return 1.0f;
        const float distance = value < low ? low - value : value - high;
        return std::max(0.0f, 1.0f - distance / FADE_DISTANCE);
    };
    const auto color = [&gridColor](float alpha) {
        return Kui::SircaTheme::u32(Kui::SircaTheme::withAlpha(gridColor, gridColor.w * alpha));
    };

    // Çizginin boyu boyunca: [kenar−sönüm, serbest başı] artan, serbest bölge sabit, sonra azalan.
    const auto drawLine = [&](bool vertical, float position, float lineAlpha, float rangeLow, float rangeHigh,
                              float limitLow, float limitHigh) {
        if (lineAlpha <= 0.0f) return;
        const float fadeStart = std::max(limitLow, rangeLow - FADE_DISTANCE);
        const float fadeEnd = std::min(limitHigh, rangeHigh + FADE_DISTANCE);
        const float segments[4] = {fadeStart, std::max(fadeStart, rangeLow), std::min(fadeEnd, rangeHigh), fadeEnd};
        const float alphas[4] = {lineAlpha * visibility(segments[0], rangeLow, rangeHigh), lineAlpha,
                                 lineAlpha, lineAlpha * visibility(segments[3], rangeLow, rangeHigh)};
        for (int i = 0; i < 3; ++i) {
            if (segments[i + 1] <= segments[i]) continue;
            const ImU32 from = color(alphas[i]);
            const ImU32 to = color(alphas[i + 1]);
            if (vertical) {
                drawList->AddRectFilledMultiColor(ImVec2(position, segments[i]), ImVec2(position + LINE_WIDTH, segments[i + 1]),
                                                  from, from, to, to);
            } else {
                drawList->AddRectFilledMultiColor(ImVec2(segments[i], position), ImVec2(segments[i + 1], position + LINE_WIDTH),
                                                  from, to, to, from);
            }
        }
    };

    float offsetX = std::fmod(panX, GRID_SIZE);
    float offsetY = std::fmod(panY, GRID_SIZE);
    if (offsetX < 0) offsetX += GRID_SIZE;
    if (offsetY < 0) offsetY += GRID_SIZE;

    for (float x = min.x + offsetX; x < max.x; x += GRID_SIZE) {
        drawLine(true, x, visibility(x, fitMin.x, fitMax.x), fitMin.y, fitMax.y, min.y, max.y);
    }
    for (float y = min.y + offsetY; y < max.y; y += GRID_SIZE) {
        drawLine(false, y, visibility(y, fitMin.y, fitMax.y), fitMin.x, fitMax.x, min.x, max.x);
    }
}
