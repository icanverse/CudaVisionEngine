#include "Tools/DepthLayerEditor.h"
#include "Platform/Locale.h"
#include "Dialogs/DialogFrame.h"
#include "Theme/SircaWidgets.h"

#include "Depth/DepthLayerDocument.h"
#include "Depth/DepthPalette.h"
#include "Layers/ToolboxIconButton.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "TextureUtility/CudaDynamicTexture.cuh"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float SIDE_PANEL_WIDTH = 330.0f;
constexpr float POINT_HIT_RADIUS = 7.0f;
constexpr float SEGMENT_HIT_DISTANCE = 6.0f;
constexpr std::size_t MAX_LOCAL_UNDO = 100;
constexpr double LIVE_EDIT_INTERVAL = 0.05;   // saniye; sürüklerken itme hesabı aralığı (hızlı modla)
constexpr float CONTOUR_MARGIN = 3.0f;         // hatlar arası en küçük aralık (derinlik pikseli)

ImU32 depthColorU32(float depth, float alpha = 1.0f) {
    const Kdepth::DepthColor color = Kdepth::depthToColor(depth);
    return ImGui::ColorConvertFloat4ToU32(ImVec4(color.red, color.green, color.blue, alpha));
}

float distanceToSegment(const ImVec2& p, const ImVec2& a, const ImVec2& b) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float lengthSquared = dx * dx + dy * dy;
    float t = lengthSquared > 1e-6f ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / lengthSquared : 0.0f;
    t = std::clamp(t, 0.0f, 1.0f);
    return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

// Sırça imzasındaki vurgu renkli bölüm başlığı (Ayarlar ve dosya pencereleriyle aynı).
void sectionTitle(const char* title) {
    Kui::DialogFrame::sectionHeader(title);
}

void hint(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().textFaint);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

} // namespace

DepthLayerEditor::DepthLayerEditor() = default;
DepthLayerEditor::~DepthLayerEditor() = default;

// =====================================================================
// AÇMA / KAPATMA
// =====================================================================

bool DepthLayerEditor::open(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline, LayerStack& layerStack) {
    close();
    isOpen = true;
    openFailed = false;
    editingLayerId = state.editors.isoDepthCtx.editingLayerId;

    try {
        if (editingLayerId >= 0) {
            document = layerStack.getDepthDocument(editingLayerId);
        }

        if (document == nullptr) {
            editingLayerId = -1;
            state.editors.isoDepthCtx.editingLayerId = -1;
            if (!pipeline.isReady()) {
                openFailed = true;
                return false;
            }

            // Analiz hemen yapılmaz: pencere önce "analiz ediliyor" ile açılır, analiz sonraki karede.
            pendingDocument = std::make_unique<Kdepth::DepthLayerDocument>();
            if (!pendingDocument->initialize(pipeline.getSourcePixels(), pipeline.getProxyWidth(), pipeline.getProxyHeight())) {
                pendingDocument.reset();
                openFailed = true;
                return false;
            }
            document = pendingDocument.get();
            pendingAnalysisFrames = 2;
            analysisSetsInitialState = true;
        }

        // İstenen katman bulunamadıysa yeni belgeye düşülür; tekrar açmayı önlemek için eşitlenir.
        state.editors.isoDepthCtx.editingLayerId = editingLayerId;

        initialState = document->captureState();
        undoStack.clear();
        redoStack.clear();

        const int width = document->getWidth();
        const int height = document->getHeight();
        previewTexture = std::make_unique<CudaDynamicTexture>(width, height);
        previewColors.resizeDiscard(static_cast<std::size_t>(width) * height * 3);
        refreshPreview();
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[DepthLayerEditor] Acilamadi: " << error.what() << "\n";
        close();
        isOpen = true;
        openFailed = true;
        return false;
    }
}

void DepthLayerEditor::close() {
    isOpen = false;
    openFailed = false;
    document = nullptr;
    pendingDocument.reset();
    previewTexture.reset();
    previewColors.reset();
    editingLayerId = -1;
    draftPoints.clear();
    gradientStage = 0;
    selectedContour = -1;
    selectedPoint = -1;
    selectedRegion = -1;
    draggingPoint = false;
    hoveredContour = -1;
    levelEditing = false;
    discardRequested = false;
    pendingAnalysisFrames = 0;
    analysisSetsInitialState = false;
    undoStack.clear();
    redoStack.clear();
    initialState = Kdepth::DepthDocumentState{};
}

void DepthLayerEditor::cancelAndClose(Kdata::WorkspaceStateData& state) {
    // Var olan katman: editör açıldığındaki haline döner. Yeni belge zaten atılır.
    if (document != nullptr && !pendingDocument && document->getRevision() != initialState.revision) {
        document->restoreState(initialState);
    }
    state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
    close();
}

void DepthLayerEditor::pushUndo() {
    if (document == nullptr) return;
    undoStack.push_back(document->captureState());
    if (undoStack.size() > MAX_LOCAL_UNDO) undoStack.erase(undoStack.begin());
    redoStack.clear();
}

void DepthLayerEditor::undo() {
    if (document == nullptr || undoStack.empty()) return;
    redoStack.push_back(document->captureState());
    document->restoreState(undoStack.back());
    undoStack.pop_back();
    clampSelection();
    refreshPreview();
}

void DepthLayerEditor::redo() {
    if (document == nullptr || redoStack.empty()) return;
    undoStack.push_back(document->captureState());
    document->restoreState(redoStack.back());
    redoStack.pop_back();
    clampSelection();
    refreshPreview();
}

void DepthLayerEditor::clampSelection() {
    if (selectedContour >= static_cast<int>(document->contours.size())) selectedContour = -1;
    if (selectedRegion >= static_cast<int>(document->regions.size())) selectedRegion = -1;
    if (selectedContour < 0 ||
        selectedPoint >= static_cast<int>(document->contours[selectedContour].points.size())) {
        selectedPoint = -1;
    }
    syncDepthFromSelection();
    draggingPoint = false;
    draftPoints.clear();
    gradientStage = 0;
}

// Geri al / yinele / ters çevir seçili şeklin derinliğini değiştirir; kaydırıcı ona uyar.
void DepthLayerEditor::syncDepthFromSelection() {
    if (selectedContour >= 0) currentDepth = document->contours[selectedContour].level;
    else if (selectedRegion >= 0) currentDepth = document->regions[selectedRegion].depthA;
}

void DepthLayerEditor::beginLevelEdit() {
    if (levelEditing || document == nullptr) return;
    pushUndo();
    levelEditing = true;
    document->setInteractive(true);
    lastLiveEditTime = 0.0;
}

void DepthLayerEditor::updateLevelEdit() {
    if (!levelEditing || document == nullptr) return;
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        levelEditing = false;
        document->setInteractive(false);
        rebuildDepth();
    } else if (ImGui::GetTime() - lastLiveEditTime >= LIVE_EDIT_INTERVAL) {
        lastLiveEditTime = ImGui::GetTime();
        rebuildDepth();
    }
}

void DepthLayerEditor::requestAnalysis() {
    pushUndo();
    pendingAnalysisFrames = 2;
}

void DepthLayerEditor::runPendingAnalysis() {
    if (pendingAnalysisFrames <= 0 || document == nullptr) return;
    if (--pendingAnalysisFrames > 0) return;   // önce "analiz ediliyor" bir kare görünsün

    const bool analyzed = document->analyze();
    if (!analyzed && pendingDocument != nullptr && analysisSetsInitialState) openFailed = true;
    selectedContour = selectedRegion = selectedPoint = -1;
    refreshPreview();
    if (analysisSetsInitialState) {
        initialState = document->captureState();
        analysisSetsInitialState = false;
    }
}

void DepthLayerEditor::refreshPreview() {
    if (document == nullptr || !previewTexture || previewColors.empty()) return;
    document->colorize(previewColors.data());
    previewTexture->updateFromDeviceData(previewColors.data(), 3, 1.0f);
}

void DepthLayerEditor::rebuildDepth() {
    if (document == nullptr) return;
    document->rebuild();
    refreshPreview();
}

// =====================================================================
// KOORDİNATLAR
// =====================================================================

ImVec2 DepthLayerEditor::toScreen(const Kutil::RoiPoint& point) const {
    const float width = static_cast<float>(document->getWidth());
    const float height = static_cast<float>(document->getHeight());
    return ImVec2(imageMin.x + point.x / width * imageSize.x,
                  imageMin.y + (1.0f - point.y / height) * imageSize.y);
}

Kutil::RoiPoint DepthLayerEditor::toDepth(const ImVec2& screen) const {
    const float width = static_cast<float>(document->getWidth());
    const float height = static_cast<float>(document->getHeight());
    const float x = std::clamp((screen.x - imageMin.x) / imageSize.x, 0.0f, 1.0f) * width;
    const float y = (1.0f - std::clamp((screen.y - imageMin.y) / imageSize.y, 0.0f, 1.0f)) * height;
    return {x, y};
}

// =====================================================================
// ANA ÇİZİM
// =====================================================================

void DepthLayerEditor::render(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline, LayerStack& layerStack) {
    const bool requested = state.editors.activeEditor == Kdata::ExclusiveEditor::ISO_DEPTH;
    if (!requested) {
        if (isOpen) close();
        return;
    }

    // Açılış ya da farklı bir katman istendi
    if (!isOpen || state.editors.isoDepthCtx.editingLayerId != editingLayerId) {
        open(state, pipeline, layerStack);
    }

    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    bool windowOpen = true;

    ImGui::SetNextWindowSize(ImVec2(1180.0f, 760.0f), ImGuiCond_FirstUseEver);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, palette.workspaceBottom);
    const bool visible = ImGui::Begin(tr("Fiziksel Katman Oluşturucu###DepthLayerEditor"), &windowOpen,
                                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();

    if (visible) {
        // Editör kısayolları (pencere odaktayken; metin yazılmıyorsa)
        if (document != nullptr && ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
            !ImGui::GetIO().WantTextInput) {
            if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z)) undo();
            if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y) ||
                ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z)) {
                redo();
            }
        }

        if (openFailed || document == nullptr) {
            ImGui::Dummy(ImVec2(0.0f, 24.0f));
            ImGui::Indent(24.0f);
            ImGui::TextWrapped(tr("Fiziksel katman için çalışma alanında işlenmiş bir görüntü gerekiyor. "
                               "Görüntü yüklenemedi veya analiz başarısız oldu."));
            ImGui::Unindent(24.0f);
        } else {
            const float canvasWidth = std::max(200.0f, ImGui::GetContentRegionAvail().x - SIDE_PANEL_WIDTH);
            ImGui::BeginChild("DepthCanvasRegion", ImVec2(canvasWidth, 0.0f), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
            runPendingAnalysis();
            updateLevelEdit();
            renderCanvas(pipeline);
            if (pendingAnalysisFrames > 0) {
                // Analiz sürerken tuval kararır ve durum yazılır.
                const ImVec2 min = ImGui::GetWindowPos();
                const ImVec2 max(min.x + ImGui::GetWindowSize().x, min.y + ImGui::GetWindowSize().y);
                ImDrawList* overlay = ImGui::GetWindowDrawList();
                overlay->AddRectFilled(min, max, IM_COL32(0, 0, 0, 150));
                const char* message = tr("Derinlik analiz ediliyor…");
                Kui::SircaTheme::pushFont(Kui::FontRole::TITLE);
                const ImVec2 size = ImGui::CalcTextSize(message);
                overlay->AddText(ImVec2((min.x + max.x - size.x) * 0.5f, (min.y + max.y - size.y) * 0.5f),
                                 Kui::SircaTheme::u32(palette.accent), message);
                Kui::SircaTheme::popFont();
            }
            ImGui::EndChild();

            ImGui::SameLine(0.0f, 0.0f);

            ImGui::PushStyleColor(ImGuiCol_ChildBg, palette.dockPanelBg);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 10.0f));
            ImGui::BeginChild("DepthSidePanel", ImVec2(0.0f, 0.0f), ImGuiChildFlags_AlwaysUseWindowPadding);
            // Eylem düğmeleri altta sabit durur; üstündeki ayarlar kayar.
            const float footerHeight = ImGui::GetFrameHeight() + 22.0f;
            ImGui::BeginChild("DepthSettings", ImVec2(0.0f, -footerHeight));
            renderSidePanel(state, layerStack);
            ImGui::EndChild();
            renderFooter(state, layerStack);
            ImGui::EndChild();
            ImGui::PopStyleVar();
            ImGui::PopStyleColor();
        }
    }
    if (!windowOpen) discardRequested = true;
    renderDiscardPopup(state);
    ImGui::End();
}

// =====================================================================
// TUVAL
// =====================================================================

void DepthLayerEditor::renderCanvas(const AdjustmentPipeline& pipeline) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    const ImVec2 canvasMin = ImGui::GetCursorScreenPos();
    ImVec2 canvasSize = ImGui::GetContentRegionAvail();
    canvasSize.x = std::max(canvasSize.x, 50.0f);
    canvasSize.y = std::max(canvasSize.y, 50.0f);
    const ImVec2 canvasMax(canvasMin.x + canvasSize.x, canvasMin.y + canvasSize.y);

    drawList->AddRectFilled(canvasMin, canvasMax, Kui::SircaTheme::u32(palette.canvasBg));

    // Görüntüyü oranını koruyarak ortala
    const float margin = 16.0f;
    const float aspect = static_cast<float>(document->getWidth()) / static_cast<float>(document->getHeight());
    ImVec2 drawSize(canvasSize.x - margin * 2.0f, (canvasSize.x - margin * 2.0f) / aspect);
    if (drawSize.y > canvasSize.y - margin * 2.0f) {
        drawSize = ImVec2((canvasSize.y - margin * 2.0f) * aspect, canvasSize.y - margin * 2.0f);
    }
    imageSize = drawSize;
    imageMin = ImVec2(canvasMin.x + (canvasSize.x - drawSize.x) * 0.5f, canvasMin.y + (canvasSize.y - drawSize.y) * 0.5f);
    const ImVec2 imageMax(imageMin.x + imageSize.x, imageMin.y + imageSize.y);

    // Satır 0 alt kenar olduğu için UV dikey çevrilir.
    if (pipeline.getTextureId() != 0) {
        drawList->AddImage((ImTextureID)(intptr_t)pipeline.getTextureId(), imageMin, imageMax,
                           ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
    }
    if (previewTexture && overlayOpacity > 0.0f) {
        drawList->AddImage((ImTextureID)(intptr_t)previewTexture->getTextureID(), imageMin, imageMax,
                           ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f),
                           IM_COL32(255, 255, 255, static_cast<int>(overlayOpacity * 255.0f)));
    }
    drawList->AddRect(imageMin, imageMax, Kui::SircaTheme::u32(palette.border));

    // Etkileşim alanı
    ImGui::InvisibleButton("DepthCanvasInput", canvasSize,
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    const bool hovered = ImGui::IsItemHovered();
    const ImVec2 mouse = ImGui::GetIO().MousePos;

    switch (tool) {
        case EditorTool::SELECT:    handleSelectTool(hovered, mouse); break;
        case EditorTool::DRAW_LINE: handleDrawLineTool(hovered, mouse); break;
        case EditorTool::REGION:    handleRegionTool(hovered, mouse); break;
    }

    drawList->PushClipRect(canvasMin, canvasMax, true);

    // Alanlar
    for (int r = 0; r < static_cast<int>(document->regions.size()); ++r) {
        const Kdepth::DepthRegion& region = document->regions[r];
        const auto& points = region.polygon.getPoints();
        if (points.size() < 3) continue;

        std::vector<ImVec2> screenPoints;
        screenPoints.reserve(points.size());
        for (const Kutil::RoiPoint& point : points) screenPoints.push_back(toScreen(point));

        const bool selected = r == selectedRegion;
        drawList->AddPolyline(screenPoints.data(), static_cast<int>(screenPoints.size()),
                              selected ? IM_COL32(255, 255, 255, 255) : IM_COL32(255, 255, 255, 150),
                              ImDrawFlags_Closed, selected ? 2.5f : 1.5f);

        if (region.fillMode == Kdepth::RegionFillMode::GRADIENT) {
            const ImVec2 a = toScreen(region.gradientStart);
            const ImVec2 b = toScreen(region.gradientEnd);
            drawList->AddLine(a, b, IM_COL32(255, 255, 255, 200), 1.5f);
            drawList->AddCircleFilled(a, 4.0f, depthColorU32(region.depthA));
            drawList->AddCircleFilled(b, 4.0f, depthColorU32(region.depthB));
        }
    }

    // Hatlar
    hoveredContour = hovered && tool == EditorTool::SELECT && !draggingPoint ? contourAt(mouse) : -1;
    {
        for (int c = 0; c < static_cast<int>(document->contours.size()); ++c) {
            const Kdepth::IsoContour& contour = document->contours[c];
            if (contour.points.empty()) continue;
            if (!showContours && c != selectedContour && c != hoveredContour) continue;

            std::vector<ImVec2> screenPoints;
            screenPoints.reserve(contour.points.size());
            for (const Kutil::RoiPoint& point : contour.points) screenPoints.push_back(toScreen(point));

            const bool selected = c == selectedContour;
            const ImU32 color = depthColorU32(contour.level);

            // Koyu gölge + renkli hat: her zeminde okunur
            drawList->AddPolyline(screenPoints.data(), static_cast<int>(screenPoints.size()), IM_COL32(0, 0, 0, 140),
                                  contour.closed ? ImDrawFlags_Closed : ImDrawFlags_None, selected ? 5.0f : 3.0f);
            drawList->AddPolyline(screenPoints.data(), static_cast<int>(screenPoints.size()), color,
                                  contour.closed ? ImDrawFlags_Closed : ImDrawFlags_None, selected ? 3.0f : 1.6f);

            if (selected) {
                for (int p = 0; p < static_cast<int>(screenPoints.size()); ++p) {
                    const bool activePoint = p == selectedPoint;
                    drawList->AddCircleFilled(screenPoints[p], activePoint ? 5.5f : 3.5f,
                                              activePoint ? IM_COL32(255, 255, 255, 255) : color);
                    drawList->AddCircle(screenPoints[p], activePoint ? 5.5f : 3.5f, IM_COL32(0, 0, 0, 180));
                }
            }
        }
    }

    // Taslak
    if (!draftPoints.empty()) {
        std::vector<ImVec2> screenPoints;
        for (const Kutil::RoiPoint& point : draftPoints) screenPoints.push_back(toScreen(point));
        if (hovered && gradientStage == 0) screenPoints.push_back(mouse);

        const ImU32 color = tool == EditorTool::DRAW_LINE ? depthColorU32(currentDepth) : IM_COL32(255, 255, 255, 230);
        drawList->AddPolyline(screenPoints.data(), static_cast<int>(screenPoints.size()), color,
                              ImDrawFlags_None, 2.0f);
        for (const ImVec2& point : screenPoints) drawList->AddCircleFilled(point, 3.0f, color);
    }

    if (gradientStage == 2) {
        const ImVec2 start = toScreen(pendingRegion.gradientStart);
        drawList->AddLine(start, mouse, IM_COL32(255, 255, 255, 220), 1.5f);
        drawList->AddCircleFilled(start, 4.0f, depthColorU32(gradientDepthA));
    }

    drawList->PopClipRect();

    // Durum satırı
    const char* statusText = nullptr;
    switch (tool) {
        case EditorTool::SELECT:
            statusText = tr("Bir sınıra ya da alana tıkla, derinliğini sağdan ayarla · Noktaları sürükle · Delete: sil");
            break;
        case EditorTool::DRAW_LINE:
            statusText = tr("Sınır: tıklayarak nokta ekle · Enter / sağ tık: bitir · Esc: vazgeç");
            break;
        case EditorTool::REGION:
            statusText = gradientStage == 1 ? tr("Gradyan başlangıcını tıkla (uzak uç)")
                       : gradientStage == 2 ? tr("Gradyan bitişini tıkla (yakın uç)")
                       : tr("Alan: köşeleri tıkla · Enter / sağ tık: kapat · Esc: vazgeç");
            break;
    }
    Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
    drawList->AddText(ImVec2(canvasMin.x + 12.0f, canvasMax.y - 22.0f), Kui::SircaTheme::u32(palette.textMuted), statusText);
    Kui::SircaTheme::popFont();
}

int DepthLayerEditor::contourAt(const ImVec2& mouse) const {
    int found = -1;
    float bestDistance = SEGMENT_HIT_DISTANCE;
    for (int c = 0; c < static_cast<int>(document->contours.size()); ++c) {
        const auto& contour = document->contours[c];
        const int count = static_cast<int>(contour.points.size());
        const int segments = contour.closed ? count : count - 1;
        for (int s = 0; s < segments; ++s) {
            const float distance = distanceToSegment(mouse, toScreen(contour.points[s]),
                                                     toScreen(contour.points[(s + 1) % count]));
            if (distance < bestDistance) {
                bestDistance = distance;
                found = c;
            }
        }
    }
    return found;
}

void DepthLayerEditor::handleSelectTool(bool hovered, const ImVec2& mouse) {
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        draggingPoint = false;
        selectedPoint = -1;

        // 1. Seçili hattın noktaları öncelikli
        if (selectedContour >= 0 && selectedContour < static_cast<int>(document->contours.size())) {
            const auto& points = document->contours[selectedContour].points;
            for (int p = 0; p < static_cast<int>(points.size()); ++p) {
                const ImVec2 screen = toScreen(points[p]);
                if (std::hypot(mouse.x - screen.x, mouse.y - screen.y) <= POINT_HIT_RADIUS) {
                    pushUndo();
                    selectedPoint = p;
                    draggingPoint = true;
                    document->setInteractive(true);     // sürüklerken hızlı sentez
                    lastLiveEditTime = ImGui::GetTime();
                    break;
                }
            }
        }

        // 2. Bir hattın üstüne tıklandıysa onu seç
        if (!draggingPoint) {
            selectedContour = contourAt(mouse);

            // 3. Alan içi
            selectedRegion = -1;
            if (selectedContour < 0) {
                const Kutil::RoiPoint depthPoint = toDepth(mouse);
                for (int r = static_cast<int>(document->regions.size()) - 1; r >= 0; --r) {
                    if (document->regions[r].polygon.contains(depthPoint.x, depthPoint.y)) {
                        selectedRegion = r;
                        currentDepth = document->regions[r].depthA;
                        break;
                    }
                }
            } else {
                currentDepth = document->contours[selectedContour].level;
            }
        }
    }

    if (draggingPoint && ImGui::IsMouseDown(ImGuiMouseButton_Left) &&
        selectedContour >= 0 && selectedPoint >= 0) {
        document->contours[selectedContour].points[selectedPoint] = toDepth(mouse);
        document->touch();

        // Canlı itme: yoldaki hatlar sürükleme sırasında da yeniden hesaplanır (aralıklı).
        if (ImGui::GetTime() - lastLiveEditTime >= LIVE_EDIT_INTERVAL) {
            lastLiveEditTime = ImGui::GetTime();
            selectedContour = document->applyContourEdit(selectedContour, CONTOUR_MARGIN);
            refreshPreview();
        }
    }

    if (draggingPoint && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
        draggingPoint = false;
        document->setInteractive(false);        // bırakınca tam çözüm
        if (selectedContour >= 0) {
            selectedContour = document->applyContourEdit(selectedContour, CONTOUR_MARGIN);
        }
        refreshPreview();
    }

    if (ImGui::IsKeyPressed(ImGuiKey_Delete) && !ImGui::GetIO().WantTextInput) {
        if (selectedContour >= 0 && selectedPoint >= 0) {
            pushUndo();
            auto& points = document->contours[selectedContour].points;
            points.erase(points.begin() + selectedPoint);
            if (points.size() < 2) {
                document->contours.erase(document->contours.begin() + selectedContour);
                selectedContour = -1;
            }
            selectedPoint = -1;
            rebuildDepth();
        } else if (selectedContour >= 0) {
            pushUndo();
            document->contours.erase(document->contours.begin() + selectedContour);
            selectedContour = -1;
            rebuildDepth();
        } else if (selectedRegion >= 0) {
            pushUndo();
            document->regions.erase(document->regions.begin() + selectedRegion);
            selectedRegion = -1;
            rebuildDepth();
        }
    }
}

void DepthLayerEditor::handleDrawLineTool(bool hovered, const ImVec2& mouse) {
    const bool overImage = mouse.x >= imageMin.x && mouse.y >= imageMin.y &&
                           mouse.x <= imageMin.x + imageSize.x && mouse.y <= imageMin.y + imageSize.y;

    if (hovered && overImage && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        draftPoints.push_back(toDepth(mouse));
    }
    if ((hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) || ImGui::IsKeyPressed(ImGuiKey_Enter)) {
        finishDraft();
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Escape)) cancelDraft();
}

void DepthLayerEditor::handleRegionTool(bool hovered, const ImVec2& mouse) {
    const bool overImage = mouse.x >= imageMin.x && mouse.y >= imageMin.y &&
                           mouse.x <= imageMin.x + imageSize.x && mouse.y <= imageMin.y + imageSize.y;

    if (gradientStage > 0) {
        if (hovered && overImage && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (gradientStage == 1) {
                pendingRegion.gradientStart = toDepth(mouse);
                gradientStage = 2;
            } else {
                pendingRegion.gradientEnd = toDepth(mouse);
                pushUndo();
                document->regions.push_back(pendingRegion);
                selectedRegion = static_cast<int>(document->regions.size()) - 1;
                gradientStage = 0;
                rebuildDepth();
            }
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) cancelDraft();
        return;
    }

    if (hovered && overImage && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        draftPoints.push_back(toDepth(mouse));
    }
    if ((hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) || ImGui::IsKeyPressed(ImGuiKey_Enter)) {
        finishDraft();
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Escape)) cancelDraft();
}

void DepthLayerEditor::finishDraft() {
    if (tool == EditorTool::DRAW_LINE) {
        if (draftPoints.size() >= 2) {
            pushUndo();
            Kdepth::IsoContour contour;
            contour.level = currentDepth;
            contour.points = draftPoints;
            contour.closed = closeNewLines && draftPoints.size() >= 3;
            document->contours.push_back(std::move(contour));
            // Yeni hat kestiği hatları iter.
            selectedContour = document->applyContourEdit(static_cast<int>(document->contours.size()) - 1, CONTOUR_MARGIN);
            refreshPreview();
        }
        draftPoints.clear();
        return;
    }

    if (tool == EditorTool::REGION) {
        if (draftPoints.size() >= 3) {
            Kdepth::DepthRegion region;
            region.polygon = Kutil::RoiPolygon(draftPoints);
            region.fillMode = regionFillMode;

            if (regionFillMode == Kdepth::RegionFillMode::CONSTANT) {
                region.depthA = currentDepth;
                region.depthB = currentDepth;
                pushUndo();
                document->regions.push_back(region);
                selectedRegion = static_cast<int>(document->regions.size()) - 1;
                rebuildDepth();
            } else {
                region.depthA = gradientDepthA;
                region.depthB = gradientDepthB;
                pendingRegion = region;
                gradientStage = 1;      // ardından iki tıkla gradyan yönü
            }
        }
        draftPoints.clear();
    }
}

void DepthLayerEditor::cancelDraft() {
    draftPoints.clear();
    gradientStage = 0;
}

// =====================================================================
// YAN PANEL
// =====================================================================

bool DepthLayerEditor::renderDepthPicker(const char* id, float& value, float height) {
    // Mavi (uzak) → kırmızı (yakın) şerit; tıklayıp sürükleyerek derinlik seçilir.
    const float width = ImGui::GetContentRegionAvail().x;
    const ImVec2 min = ImGui::GetCursorScreenPos();
    const ImVec2 max(min.x + width, min.y + height);
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    constexpr int SEGMENTS = 24;
    for (int i = 0; i < SEGMENTS; ++i) {
        const float t0 = static_cast<float>(i) / SEGMENTS;
        const float t1 = static_cast<float>(i + 1) / SEGMENTS;
        drawList->AddRectFilledMultiColor(ImVec2(min.x + width * t0, min.y), ImVec2(min.x + width * t1, max.y),
                                          depthColorU32(t0), depthColorU32(t1), depthColorU32(t1), depthColorU32(t0));
    }
    drawList->AddRect(min, max, Kui::SircaTheme::u32(Kui::SircaTheme::palette().border), 3.0f);

    ImGui::InvisibleButton(id, ImVec2(width, height));
    bool changed = false;
    if (ImGui::IsItemActive()) {
        const float picked = std::clamp((ImGui::GetIO().MousePos.x - min.x) / width, 0.0f, 1.0f);
        changed = picked != value;
        value = picked;
    }

    const float markerX = min.x + width * value;
    drawList->AddTriangleFilled(ImVec2(markerX - 6.0f, max.y + 7.0f), ImVec2(markerX + 6.0f, max.y + 7.0f),
                                ImVec2(markerX, max.y), IM_COL32(255, 255, 255, 255));
    drawList->AddLine(ImVec2(markerX, min.y), ImVec2(markerX, max.y), IM_COL32(255, 255, 255, 230), 2.0f);
    ImGui::Dummy(ImVec2(0.0f, 8.0f));
    return changed;
}

void DepthLayerEditor::renderSidePanel(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    (void)state;
    (void)layerStack;
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    Kui::SircaTheme::pushFont(Kui::FontRole::TITLE);
    ImGui::TextUnformatted(tr("Fiziksel Katman"));
    Kui::SircaTheme::popFont();
    hint(tr("Neyin yakın, neyin uzak olduğunu belirler. Sanal ışık ve materyaller bu bilgiyle görüntünün biçimine uyar."));

    // Geri al / yinele (editörün kendi geçmişi)
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(5.0f, 5.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::BeginDisabled(undoStack.empty());
    if (ToolboxUI::toolButton("DepthUndo##Depth", Icon::Undo, 18.0f, false, tr("Geri al (Ctrl+Z)"))) undo();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(redoStack.empty());
    if (ToolboxUI::toolButton("DepthRedo##Depth", Icon::Redo, 18.0f, false, tr("Yinele (Ctrl+Y)"))) redo();
    ImGui::EndDisabled();
    ImGui::PopStyleVar(2);

    // ------------------------------------------------ Yöntem
    sectionTitle(tr("Başlangıç"));
    int modeIndex = document->mode == Kdepth::DepthMode::AUTOMATIC ? 0 : 1;
    if (ImGui::RadioButton(tr("Otomatik"), &modeIndex, 0) && document->mode != Kdepth::DepthMode::AUTOMATIC) {
        requestAnalysis();
    }
    ImGui::SetItemTooltip(tr("Derinliği görüntüden tahmin eder; sonra düzeltebilirsiniz."));
    ImGui::SameLine(0.0f, 18.0f);
    if (ImGui::RadioButton(tr("Elle (sıfırdan)"), &modeIndex, 1) && document->mode != Kdepth::DepthMode::MANUAL) {
        pushUndo();
        document->startManual(0.0f);
        document->synthesisSettings.anchorBorders = true;
        selectedContour = selectedRegion = selectedPoint = -1;
        rebuildDepth();
    }
    ImGui::SetItemTooltip(tr("Her yer uzak başlar; yakın alanları siz çizersiniz."));

    if (ImGui::Button(tr("Uzak / yakın ters çevir"))) {
        pushUndo();
        document->invert();
        refreshPreview();
        syncDepthFromSelection();
    }
    ImGui::SetItemTooltip(tr("Tahmin yakın yerleri uzak gösterdiyse tek tıkla düzeltir."));
    if (document->mode == Kdepth::DepthMode::MANUAL) {
        ImGui::SameLine();
        if (ImGui::Button(tr("Temizle"))) {
            pushUndo();
            document->startManual(0.0f);
            selectedContour = selectedRegion = selectedPoint = -1;
            rebuildDepth();
        }
    }

    // ------------------------------------------------ Araç
    sectionTitle(tr("Araç"));
    const char* const TOOLS[] = {tr("Seç"), tr("Sınır çiz"), tr("Alan doldur")};
    int toolIndex = static_cast<int>(tool);
    if (Kui::DialogFrame::segmented("##DepthTool", &toolIndex, TOOLS, 3)) {
        cancelDraft();
        tool = static_cast<EditorTool>(toolIndex);
        if (tool != EditorTool::SELECT) selectedContour = selectedRegion = selectedPoint = -1;
    }
    if (tool == EditorTool::DRAW_LINE) {
        Kui::SircaWidgets::toggle(tr("Kapalı sınır"), &closeNewLines);
    } else if (tool == EditorTool::REGION) {
        int fillIndex = regionFillMode == Kdepth::RegionFillMode::CONSTANT ? 0 : 1;
        if (ImGui::RadioButton(tr("Tek derinlik"), &fillIndex, 0)) regionFillMode = Kdepth::RegionFillMode::CONSTANT;
        ImGui::SameLine(0.0f, 18.0f);
        if (ImGui::RadioButton(tr("Geçişli"), &fillIndex, 1)) regionFillMode = Kdepth::RegionFillMode::GRADIENT;
    }

    // ------------------------------------------------ Derinlik
    // Seçim varsa kaydırıcı onu canlı değiştirir; yoksa çizilecek şeklin derinliğidir.
    Kdepth::IsoContour* contour = selectedContour >= 0 && selectedContour < static_cast<int>(document->contours.size())
                                      ? &document->contours[selectedContour] : nullptr;
    Kdepth::DepthRegion* region = contour == nullptr && selectedRegion >= 0 && selectedRegion < static_cast<int>(document->regions.size())
                                      ? &document->regions[selectedRegion] : nullptr;
    sectionTitle(contour != nullptr ? tr("Seçili sınırın derinliği") : region != nullptr ? tr("Seçili alanın derinliği") : tr("Derinlik"));
    if (tool == EditorTool::SELECT && contour == nullptr && region == nullptr) {
        hint(tr("Görüntüde bir sınıra ya da alana tıklayın; derinliği buradan ayarlanır. Sınırlar üzerine gelince görünür."));
    } else {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
        ImGui::TextUnformatted(tr("Uzak"));
        ImGui::SameLine(ImGui::GetContentRegionMax().x - ImGui::CalcTextSize(tr("Yakın")).x);
        ImGui::TextUnformatted(tr("Yakın"));
        ImGui::PopStyleColor();

        const bool gradient = region != nullptr ? region->fillMode == Kdepth::RegionFillMode::GRADIENT
                                                : contour == nullptr && tool == EditorTool::REGION && regionFillMode == Kdepth::RegionFillMode::GRADIENT;
        if (gradient) {
            float depthA = region != nullptr ? region->depthA : gradientDepthA;
            float depthB = region != nullptr ? region->depthB : gradientDepthB;
            ImGui::TextDisabled(tr("Başlangıç ucu"));
            bool changed = renderDepthPicker("##GradientA", depthA, 16.0f);
            ImGui::TextDisabled(tr("Bitiş ucu"));
            changed = renderDepthPicker("##GradientB", depthB, 16.0f) || changed;
            if (changed && region != nullptr) {
                beginLevelEdit();
                region->depthA = depthA;
                region->depthB = depthB;
            } else if (changed) {
                gradientDepthA = depthA;
                gradientDepthB = depthB;
            }
        } else {
            bool changed = renderDepthPicker("##CurrentDepth", currentDepth, 22.0f);
            ImGui::SetNextItemWidth(-FLT_MIN);
            changed = Kui::SircaWidgets::slider("##CurrentDepthValue", &currentDepth, 0.0f, 1.0f, "%.2f") || changed;
            if (changed && contour != nullptr) {
                beginLevelEdit();
                contour->level = currentDepth;
            } else if (changed && region != nullptr) {
                beginLevelEdit();
                region->depthA = region->depthB = currentDepth;
            }
        }
    }

    if (contour != nullptr) {
        bool closed = contour->closed;
        if (Kui::SircaWidgets::toggle(tr("Kapalı sınır"), &closed)) {
            pushUndo();
            contour->closed = closed;
            selectedContour = document->applyContourEdit(selectedContour, CONTOUR_MARGIN);
            refreshPreview();
        }
        ImGui::SameLine();
        if (selectedContour >= 0 && ImGui::Button(tr("Sil##Contour"))) {
            pushUndo();
            document->contours.erase(document->contours.begin() + selectedContour);
            selectedContour = -1;
            selectedPoint = -1;
            rebuildDepth();
        }
    } else if (region != nullptr && ImGui::Button(tr("Sil##Region"))) {
        pushUndo();
        document->regions.erase(document->regions.begin() + selectedRegion);
        selectedRegion = -1;
        rebuildDepth();
    }

    // ------------------------------------------------ Görünüm
    sectionTitle(tr("Görünüm"));
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(tr("Derinlik rengi"));
    ImGui::SameLine(118.0f);
    ToolboxUI::percentSlider("##OverlayOpacity", overlayOpacity, ImGui::GetContentRegionAvail().x);
    Kui::SircaWidgets::toggle(tr("Tüm sınırları göster"), &showContours);

    // ------------------------------------------------ Gelişmiş
    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    if (!ImGui::CollapsingHeader(tr("Gelişmiş##Depth"))) return;
    if (document->mode == Kdepth::DepthMode::AUTOMATIC) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(tr("Sınır sayısı"));
        ImGui::SameLine(118.0f);
        ImGui::SetNextItemWidth(-FLT_MIN);
        Kui::SircaWidgets::sliderInt("##LevelCount", &document->contourSettings.levelCount, 3, 16, "%d");
        if (ImGui::Button(tr("Sınırları yeniden çıkar"))) {
            pushUndo();
            document->regions.clear();
            document->extractContours();
            selectedContour = selectedRegion = selectedPoint = -1;
            rebuildDepth();
        }
        ImGui::SetItemTooltip(tr("Yukarıdaki sayıyla yeniden üretir; elle yapılan düzenlemeler silinir (Ctrl+Z ile döner)."));
        if (ImGui::Button(tr("Yeniden analiz et"))) requestAnalysis();
        ImGui::SetItemTooltip(tr("Baştan tahmin eder; elle yapılan düzenlemeler silinir (Ctrl+Z ile döner)."));
    } else {
        bool anchorBorders = document->synthesisSettings.anchorBorders;
        if (Kui::SircaWidgets::toggle(tr("Kenarları uzak tut"), &anchorBorders)) {
            pushUndo();
            document->synthesisSettings.anchorBorders = anchorBorders;
            rebuildDepth();
        }
    }
    if (ImGui::BeginListBox("##DepthShapes", ImVec2(-FLT_MIN, 150.0f))) {
        for (int r = 0; r < static_cast<int>(document->regions.size()); ++r) {
            char label[64];
            std::snprintf(label, sizeof(label), tr("Alan %d##region%d"), r + 1, r);
            if (ImGui::Selectable(label, r == selectedRegion)) {
                tool = EditorTool::SELECT;
                selectedRegion = r;
                selectedContour = selectedPoint = -1;
                currentDepth = document->regions[r].depthA;
            }
        }
        for (int c = 0; c < static_cast<int>(document->contours.size()); ++c) {
            const float level = document->contours[c].level;
            char label[64];
            std::snprintf(label, sizeof(label), tr("Sınır %d  ·  derinlik %.2f##contour%d"), c + 1, level, c);
            const ImVec2 swatch = ImGui::GetCursorScreenPos();
            ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(swatch.x, swatch.y + 4.0f), ImVec2(swatch.x + 10.0f, swatch.y + 14.0f),
                                                      depthColorU32(level), 2.0f);
            ImGui::SetCursorScreenPos(ImVec2(swatch.x + 16.0f, swatch.y));
            if (ImGui::Selectable(label, c == selectedContour)) {
                tool = EditorTool::SELECT;
                selectedContour = c;
                selectedRegion = selectedPoint = -1;
                currentDepth = level;
            }
        }
        ImGui::EndListBox();
    }
}

void DepthLayerEditor::renderFooter(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    const bool isNew = pendingDocument != nullptr;
    ImGui::Separator();
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    const float buttonWidth = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    if (Kui::DialogFrame::secondaryButton(tr("Vazgeç"), ImVec2(buttonWidth, 0.0f))) discardRequested = true;
    ImGui::SetItemTooltip(isNew ? tr("Katman oluşturulmadan kapatılır") : tr("Bu oturumdaki düzenlemeler geri alınır"));
    ImGui::SameLine();
    if (!Kui::DialogFrame::accentButton(isNew ? tr("Katmanlara ekle") : tr("Tamam"), ImVec2(buttonWidth, 0.0f))) return;

    if (isNew) {
        // Belge katman listesine taşınır; adı "Fiziksel Katman".
        layerStack.addDepthLayer(state.layers, std::move(pendingDocument));
        Kui::LayerAdjustments::selectLayer(state, state.layers.activeLayerIndex);   // Özellikler sonraki adımı gösterir
    }
    layerStack.markContentChanged();
    state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
    close();
}

// Vazgeç / X: elle düzenleme yapıldıysa önce sorulur.
void DepthLayerEditor::renderDiscardPopup(Kdata::WorkspaceStateData& state) {
    const char* const POPUP = tr("Düzenlemeler silinsin mi?##Depth");
    if (discardRequested) {
        discardRequested = false;
        if (document == nullptr || undoStack.empty()) {
            cancelAndClose(state);
            return;
        }
        ImGui::OpenPopup(POPUP);
    }
    if (!ImGui::BeginPopupModal(POPUP, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
    ImGui::TextUnformatted(tr("Bu penceredeki derinlik düzenlemeleri kaybolacak."));
    ImGui::Dummy(ImVec2(0.0f, 8.0f));
    if (Kui::DialogFrame::dangerButton(tr("Sil ve kapat"), ImVec2(130.0f, 0.0f))) {
        ImGui::CloseCurrentPopup();
        cancelAndClose(state);
    }
    ImGui::SameLine();
    if (Kui::DialogFrame::secondaryButton(tr("Düzenlemeye dön"), ImVec2(150.0f, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

} // namespace Kui
