#include "w_NotchPanel.h"
#include "Platform/Locale.h"

#include "imgui.h"
#include "AssetsManager/IconManager.h"
#include "Layers/ToolboxIconButton.h"
#include "Platform/UiScale.h"
#include "Theme/SircaTheme.h"
#include "Dialogs/DialogFrame.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dwmapi.h>
#endif

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <ctime>
#include <string>

using Kcore::tr;

namespace {

constexpr float NOTCH_WIDTH = 520.0f;
constexpr float NOTCH_EXPANDED_EXTRA = 40.0f;   // genişlerken biraz daha açılır
constexpr float BAR_HEIGHT = 46.0f;
constexpr float CORNER_RADIUS = 18.0f;
constexpr float LIST_HEADER_HEIGHT = 30.0f;
constexpr float ROW_HEIGHT = 48.0f;
constexpr float LIST_BOTTOM_PADDING = 10.0f;
constexpr int MAX_RECENT_PROJECTS = 5;

constexpr float APPEAR_SECONDS = 0.35f;
constexpr float EXPAND_DELAY_SECONDS = 0.15f;
constexpr float COLLAPSE_DELAY_SECONDS = 0.30f;
constexpr float EXPAND_SPEED = 14.0f;

constexpr float GLOW_WIDTH = 300.0f;        // dururken: ışığın penceresi (üzerine gelme alanı)
constexpr float GLOW_HEIGHT = 22.0f;
constexpr float GLOW_HALF_REST = 120.0f;    // dururken ışığın yarı genişliği
constexpr float GLOW_BREATH_SPEED = 1.4f;   // çok hafif nefes (parlaklık %85-100)

// Işık: üst kenarda ince parlak çekirdek ve aşağı doğru sönen hâle. Doğrusal geçişli dörtgenler kenarları belli bir
// yamuk gibi görünüyordu; bunun yerine sütun / satır ağı, yatayda ve dikeyde Gauss düşüşüyle çizilir.
void drawGlow(ImDrawList* drawList, float centerX, float top, float halfWidth, float coreHeight, float haloDepth,
              const ImVec4& color, float coreAlpha, float haloAlpha) {
    constexpr int COLUMNS = 32;
    constexpr int HALO_ROWS = 6;
    const ImVec2 uv = ImGui::GetFontTexUvWhitePixel();
    const auto columnX = [&](int c) { return centerX - halfWidth + 2.0f * halfWidth * static_cast<float>(c) / COLUMNS; };
    const auto columnWeight = [&](int c, float sharpness) {
        const float t = 2.0f * static_cast<float>(c) / COLUMNS - 1.0f;
        return std::exp(-sharpness * t * t);
    };
    const auto colorAt = [&](float alpha) {
        return Kui::SircaTheme::u32(Kui::SircaTheme::withAlpha(color, std::clamp(alpha, 0.0f, 1.0f)));
    };
    const auto grid = [&](int rows, float y0, float y1, auto alphaAt) {
        const int vertices = (COLUMNS + 1) * (rows + 1);
        drawList->PrimReserve(COLUMNS * rows * 6, vertices);
        const ImDrawIdx base = static_cast<ImDrawIdx>(drawList->_VtxCurrentIdx);
        for (int r = 0; r <= rows; ++r) {
            const float s = static_cast<float>(r) / static_cast<float>(rows);
            const float y = y0 + (y1 - y0) * s;
            for (int c = 0; c <= COLUMNS; ++c) drawList->PrimWriteVtx(ImVec2(columnX(c), y), uv, colorAt(alphaAt(c, s)));
        }
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < COLUMNS; ++c) {
                const ImDrawIdx a = static_cast<ImDrawIdx>(base + r * (COLUMNS + 1) + c);
                const ImDrawIdx b = static_cast<ImDrawIdx>(a + 1);
                const ImDrawIdx d = static_cast<ImDrawIdx>(a + COLUMNS + 1);
                const ImDrawIdx e = static_cast<ImDrawIdx>(d + 1);
                drawList->PrimWriteIdx(a); drawList->PrimWriteIdx(b); drawList->PrimWriteIdx(e);
                drawList->PrimWriteIdx(a); drawList->PrimWriteIdx(e); drawList->PrimWriteIdx(d);
            }
        }
    };
    if (haloAlpha > 0.001f && haloDepth > 0.5f) {
        grid(HALO_ROWS, top, top + haloDepth, [&](int c, float s) {
            const float fall = (1.0f - s) * (1.0f - s);
            return haloAlpha * columnWeight(c, 7.0f) * fall;
        });
    }
    if (coreAlpha > 0.001f) {
        // çekirdek: ortası neredeyse beyaz vurgu rengi, uçlara doğru incelip söner
        grid(1, top, top + coreHeight, [&](int c, float s) {
            return coreAlpha * columnWeight(c, 4.5f) * (1.0f - 0.35f * s);
        });
    }
}

constexpr float HOLD_SECONDS = 1.6f;        // belirişte çentik bu kadar açık kalır
constexpr float GLASS_OPACITY = 0.62f;      // likit camın saydamlığı (saydamlık açılamazsa opak)
constexpr float GLASS_OPACITY_EXPANDED = 0.9f;   // liste açıkken: arkadaki içerik yazıları yutmasın

// Saydam pencere: ImGui'nin opak temizlemesi kapalı (NoRendererClear); çizim listesinin başında alfa 0'a temizlenir.
void clearTransparent(const ImDrawList*, const ImDrawCmd*) {
    glDisable(GL_SCISSOR_TEST);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT);
}

ImU32 col(const ImVec4& color) {
    return Kui::SircaTheme::u32(color);
}

long long activityTime(const Kdata::ProjectData& project) {
    return std::max(project.lastOpenedAt, project.createdAt);
}

std::string formatRelativeTime(long long timestamp) {
    if (timestamp <= 0) return tr("tarih yok");

    const long long diff = std::max(0LL, static_cast<long long>(std::time(nullptr)) - timestamp);
    if (diff < 60) return tr("az önce");
    if (diff < 3600) return std::to_string(diff / 60) + tr(" dk önce");
    if (diff < 86400) return std::to_string(diff / 3600) + tr(" sa önce");
    if (diff < 2 * 86400) return tr("dün");
    if (diff < 7 * 86400) return std::to_string(diff / 86400) + tr(" gün önce");
    if (diff < 30 * 86400) return std::to_string(diff / (7 * 86400)) + tr(" hf önce");
    if (diff < 365 * 86400) return std::to_string(diff / (30 * 86400)) + tr(" ay önce");
    return std::to_string(diff / (365 * 86400)) + tr(" yıl önce");
}

// Metni verilen genişliğe sığdırır; taşarsa UTF-8 karakter sınırından kesip "…" ekler.
std::string fitText(const std::string& text, float maxWidth) {
    if (ImGui::CalcTextSize(text.c_str()).x <= maxWidth) return text;

    std::string cut = text;
    while (!cut.empty()) {
        do {
            cut.pop_back();
        } while (!cut.empty() && (static_cast<unsigned char>(cut.back()) & 0xC0) == 0x80);
        if (!cut.empty()) cut.pop_back();   // baş baytı da at

        const std::string candidate = cut + "…";
        if (ImGui::CalcTextSize(candidate.c_str()).x <= maxWidth) return candidate;
    }
    return "…";
}

// 0 → 1 yumuşak geçiş (uçlarda eğim sıfır).
float smoothRamp(float from, float to, float value) {
    const float t = std::clamp((value - from) / (to - from), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// firstVertex'ten sonra çizilen her şeyin (yazı, simge, düğme) saydamlığını birlikte ölçekler.
void fadeVertices(ImDrawList* drawList, int firstVertex, float alpha) {
    if (alpha >= 1.0f) return;
    for (int i = firstVertex; i < drawList->VtxBuffer.Size; ++i) {
        ImU32& color = drawList->VtxBuffer[i].col;
        const float current = static_cast<float>((color >> IM_COL32_A_SHIFT) & 0xFF);
        const ImU32 faded = static_cast<ImU32>(current * alpha + 0.5f);
        color = (color & ~IM_COL32_A_MASK) | (faded << IM_COL32_A_SHIFT);
    }
}

float easeOutCubic(float t) {
    const float inverse = 1.0f - t;
    return 1.0f - inverse * inverse * inverse;
}

// Proje küçük resmini kutuya en/boy oranını koruyarak sığdırır (dokular dikey çevrik).
void drawThumbnail(ImDrawList* drawList, const Kdata::ProjectData& project, ImVec2 min, ImVec2 max) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    drawList->AddRectFilled(min, max, col(palette.thumbnailBg), 5.0f);
    if (project.textureID == 0) return;

    const ImTextureID textureId = (ImTextureID)(intptr_t)project.textureID;
    if (project.imagePath.empty()) {
        drawList->AddImageRounded(textureId, min, max, ImVec2(0, 1), ImVec2(1, 0), IM_COL32_WHITE, 5.0f);
        return;
    }

    const float boxWidth = max.x - min.x;
    const float boxHeight = max.y - min.y;
    const float sourceWidth = project.size.x > 0 ? static_cast<float>(project.size.x) : boxWidth;
    const float sourceHeight = project.size.y > 0 ? static_cast<float>(project.size.y) : boxHeight;
    const float scale = std::min(boxWidth / sourceWidth, boxHeight / sourceHeight);
    const ImVec2 drawSize(sourceWidth * scale, sourceHeight * scale);
    const ImVec2 drawMin(min.x + (boxWidth - drawSize.x) * 0.5f, min.y + (boxHeight - drawSize.y) * 0.5f);
    drawList->AddImage(textureId, drawMin, ImVec2(drawMin.x + drawSize.x, drawMin.y + drawSize.y),
                       ImVec2(0, 1), ImVec2(1, 0));
}

} // namespace

namespace {

// Çentiğin durduğu ekranın çalışma alanı: host pencerenin merkezini içeren monitör.
void hostWorkArea(ImGuiID hostViewportId, ImVec2& workPos, ImVec2& workSize) {
    const ImGuiViewport* host = ImGui::FindViewportByID(hostViewportId);
    if (host == nullptr) host = ImGui::GetMainViewport();

    const ImVec2 hostCenter = host->GetCenter();
    workPos = host->Pos;
    workSize = host->Size;
    for (const ImGuiPlatformMonitor& monitor : ImGui::GetPlatformIO().Monitors) {
        if (hostCenter.x >= monitor.MainPos.x && hostCenter.x < monitor.MainPos.x + monitor.MainSize.x &&
            hostCenter.y >= monitor.MainPos.y && hostCenter.y < monitor.MainPos.y + monitor.MainSize.y) {
            workPos = monitor.WorkPos;
            workSize = monitor.WorkSize;
            return;
        }
    }
}

} // namespace

ImVec4 NotchPanel::restingRect(ImGuiID hostViewportId) {
    ImVec2 workPos;
    ImVec2 workSize;
    hostWorkArea(hostViewportId, workPos, workSize);
    return ImVec4(std::floor(workPos.x + (workSize.x - NOTCH_WIDTH) * 0.5f), workPos.y, NOTCH_WIDTH, BAR_HEIGHT);
}

void NotchPanel::beginExit() {
    isExiting = true;
    expandProgress = 0.0f;
}

void NotchPanel::cancelExit() {
    isExiting = false;
}

void NotchPanel::resetAnimation() {
    isExiting = false;
    appearProgress = 0.0f;
    expandProgress = 0.0f;
    hoverTime = 0.0f;
    leaveTime = 0.0f;
    isHovered = false;
    barProgress = 1.0f;
    holdTime = HOLD_SECONDS;
}

NotchPanel::Result NotchPanel::render(ImGuiID hostViewportId, unsigned int logoTextureId,
                                      const Kdata::ProjectData& activeProject,
                                      const std::vector<Kdata::ProjectData>& projects) {
    Result result;
    const ImGuiIO& io = ImGui::GetIO();
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const float deltaTime = io.DeltaTime;

    // ------------------------------------------------ son projeler (açık olan hariç)
    std::vector<const Kdata::ProjectData*> recent;
    for (const Kdata::ProjectData& project : projects) {
        if (!project.isTrashed && project.id != activeProject.id) recent.push_back(&project);
    }
    std::sort(recent.begin(), recent.end(), [](const Kdata::ProjectData* a, const Kdata::ProjectData* b) {
        return activityTime(*a) > activityTime(*b);
    });
    if (static_cast<int>(recent.size()) > MAX_RECENT_PROJECTS) recent.resize(MAX_RECENT_PROJECTS);

    // ------------------------------------------------ animasyon
    if (isExiting) {
        appearProgress = std::max(0.0f, appearProgress - deltaTime / (APPEAR_SECONDS * 0.7f));
        isHovered = false;
    } else {
        appearProgress = std::min(1.0f, appearProgress + deltaTime / APPEAR_SECONDS);
    }
    if (isHovered) {
        hoverTime += deltaTime;
        leaveTime = 0.0f;
    } else {
        leaveTime += deltaTime;
        hoverTime = 0.0f;
    }

    // Dururken ince parlama; üzerine gelince (belirişte de kısa süre) likit cam çentik açılır.
    holdTime = std::max(0.0f, holdTime - deltaTime);
    const bool wantsBar = !isExiting && (isHovered || holdTime > 0.0f || expandProgress > 0.01f ||
                                         (barProgress > 0.0f && leaveTime < COLLAPSE_DELAY_SECONDS));
    const float barTarget = wantsBar ? 1.0f : 0.0f;
    barProgress += (barTarget - barProgress) * std::min(1.0f, deltaTime * EXPAND_SPEED);
    if (std::abs(barProgress - barTarget) < 0.002f) barProgress = barTarget;

    const bool wantsExpand = !recent.empty() && barProgress > 0.9f &&
        (hoverTime > EXPAND_DELAY_SECONDS || (expandProgress > 0.0f && leaveTime < COLLAPSE_DELAY_SECONDS));
    const float expandTarget = wantsExpand ? 1.0f : 0.0f;
    expandProgress += (expandTarget - expandProgress) * std::min(1.0f, deltaTime * EXPAND_SPEED);
    if (std::abs(expandProgress - expandTarget) < 0.002f) expandProgress = expandTarget;

    const float appear = easeOutCubic(appearProgress);
    const float bar = easeOutCubic(barProgress);
    const float listHeight = LIST_HEADER_HEIGHT + ROW_HEIGHT * static_cast<float>(recent.size()) + LIST_BOTTOM_PADDING;
    const float notchWidth = NOTCH_WIDTH * (0.6f + 0.4f * appear) + NOTCH_EXPANDED_EXTRA * expandProgress;
    const float notchHeight = BAR_HEIGHT + listHeight * expandProgress;
    const ImVec2 size(
        std::floor(GLOW_WIDTH + (notchWidth - GLOW_WIDTH) * bar),
        std::floor(GLOW_HEIGHT + (notchHeight - GLOW_HEIGHT) * bar)
    );

    // ------------------------------------------------ konum: çalışma alanının ekranının üst ortası
    ImVec2 workPos;
    ImVec2 workSize;
    hostWorkArea(hostViewportId, workPos, workSize);

    const ImVec2 position(
        std::floor(workPos.x + (workSize.x - size.x) * 0.5f),
        std::floor(workPos.y - (1.0f - appear) * 12.0f)
    );

    // ------------------------------------------------ pencere
    // Kendi işletim sistemi penceresi: her zaman üstte, görev çubuğunda görünmez, başka pencereye birleşmez.
    ImGuiWindowClass windowClass;
    windowClass.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge | ImGuiViewportFlags_NoDecoration |
                                           ImGuiViewportFlags_NoTaskBarIcon | ImGuiViewportFlags_TopMost |
                                           ImGuiViewportFlags_NoFocusOnAppearing | ImGuiViewportFlags_NoRendererClear;
    ImGui::SetNextWindowClass(&windowClass);
    ImGui::SetNextWindowPos(position, ImGuiCond_Always);
    ImGui::SetNextWindowSize(size, ImGuiCond_Always);

    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                   ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoDocking |
                                   ImGuiWindowFlags_NoScrollWithMouse;

    // Zemin kendimiz çizilir (saydam pencerede likit cam, değilse opak).
    const ImVec4 background(0.0f, 0.0f, 0.0f, 0.0f);

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, std::max(0.05f, appear));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, background);

    if (ImGui::Begin(tr("Kıvılcım###KivilcimNotch"), nullptr, flags)) {
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImVec2 windowMin = ImGui::GetWindowPos();
        const ImVec2 windowMax(windowMin.x + ImGui::GetWindowSize().x, windowMin.y + ImGui::GetWindowSize().y);
        enableTransparency(ImGui::GetWindowViewport());
        drawList->AddCallback(clearTransparent, nullptr);
        drawList->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
        if (!transparent) {
            // Saydamlık yoksa pencere bölgeyle kırpılır ve zemin opaktır.
            ImVec4 opaque = palette.popupBg;
            opaque.w = 1.0f;
            drawList->AddRectFilled(windowMin, windowMax, col(opaque));
        }

        // Likit cam: üst kenar ekrana yapışık (üst köşeler ekranın dışında), alt köşeler yuvarlak.
        // Kapanırken cam üst kenara çekilir ve ışık şeridine varmadan tümüyle söner: pencere (ışığın üzerine gelme
        // alanı) kadar küçülüp orada kalırsa ışığın arkasında yarı saydam bir dikdörtgen görünür.
        const float glassFade = transparent ? smoothRamp(0.12f, 0.80f, bar) : 1.0f;
        if (bar > 0.01f && glassFade > 0.004f) {
            const float glassBottom = transparent ? std::min(windowMax.y, windowMin.y + notchHeight * bar) : windowMax.y;
            Kui::DialogFrame::drawBackdrop(drawList, ImVec2(windowMin.x, windowMin.y - CORNER_RADIUS),
                                           ImVec2(windowMax.x, glassBottom),
                                           transparent ? CORNER_RADIUS : CORNER_RADIUS * bar,
                                           (transparent ? GLASS_OPACITY + (GLASS_OPACITY_EXPANDED - GLASS_OPACITY) * expandProgress : 1.0f) * appear * glassFade,
                                           ImDrawFlags_RoundCornersBottom);
        }

        // Üst kenarda ışık: dururken tek başına (geniş, yumuşak hâleli, hafifçe nefes alır), çentikte ince vurgu.
        {
            const float rest = 1.0f - bar;
            const float breath = 0.85f + 0.15f * (0.5f + 0.5f * std::sin(static_cast<float>(ImGui::GetTime()) * GLOW_BREATH_SPEED));
            const float centerX = (windowMin.x + windowMax.x) * 0.5f;
            const float halfWidth = (90.0f + 70.0f * expandProgress) * bar + GLOW_HALF_REST * rest;
            const float coreAlpha = appear * (0.75f + 0.25f * rest * breath);
            const float haloAlpha = appear * 0.55f * rest * breath;
            drawGlow(drawList, centerX, windowMin.y, halfWidth, 2.0f + 0.5f * rest, GLOW_HEIGHT - 2.0f, palette.accent,
                     coreAlpha, haloAlpha);
        }
        if (bar < 0.85f) {
            // İnce parlama hâlinde içerik yok; yalnızca üzerine gelinmesi beklenir.
            isHovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
            if (!transparent) applyWindowShape(ImGui::GetWindowViewport(), static_cast<int>(size.x), static_cast<int>(size.y));
            ImGui::End();
            ImGui::PopStyleColor();
            ImGui::PopStyleVar(4);
            return isExiting ? Result{} : result;
        }

        // ------------------------------------------------ bar satırı
        // İçerik eşikte bir anda belirip kaybolmaz; camla birlikte açılır ve söner.
        const int contentFirstVertex = drawList->VtxBuffer.Size;
        const float contentAlpha = smoothRamp(0.85f, 0.99f, bar) * appear;
        float cursorX = windowMin.x + 20.0f;
        const float barCenterY = windowMin.y + BAR_HEIGHT * 0.5f;

        if (logoTextureId != 0) {
            if (logoAspect <= 0.0f) {
                glBindTexture(GL_TEXTURE_2D, logoTextureId);
                int textureWidth = 0;
                int textureHeight = 0;
                glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &textureWidth);
                glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &textureHeight);
                logoAspect = textureHeight > 0 ? static_cast<float>(textureWidth) / static_cast<float>(textureHeight) : 1.0f;
            }
            const float logoHeight = 22.0f;
            const float logoWidth = logoHeight * logoAspect;
            drawList->AddImage((ImTextureID)(intptr_t)logoTextureId,
                               ImVec2(cursorX, barCenterY - logoHeight * 0.5f),
                               ImVec2(cursorX + logoWidth, barCenterY + logoHeight * 0.5f),
                               ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
            cursorX += logoWidth + 10.0f;
        }

        Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
        const float textY = barCenterY - ImGui::GetTextLineHeight() * 0.5f;
        drawList->AddText(ImVec2(cursorX, textY), col(palette.text), tr("Kıvılcım"));
        cursorX += ImGui::CalcTextSize(tr("Kıvılcım")).x + 12.0f;
        Kui::SircaTheme::popFont();

        // Canlı proje noktası (yavaşça nabız atar)
        const float pulse = 0.55f + 0.45f * (0.5f + 0.5f * std::sin(static_cast<float>(ImGui::GetTime()) * 3.0f));
        drawList->AddCircleFilled(ImVec2(cursorX + 3.0f, barCenterY), 3.5f,
                                  col(Kui::SircaTheme::withAlpha(palette.accent, pulse)));
        cursorX += 14.0f;

        const float homeButtonSide = 30.0f;
        const float homeLeft = windowMax.x - homeButtonSide - 12.0f;
        const float hintIconSide = 15.0f;
        const float hintLeft = homeLeft - hintIconSide - 12.0f;

        const std::string projectName = fitText(activeProject.name, hintLeft - 10.0f - cursorX);
        drawList->AddText(ImVec2(cursorX, textY), col(palette.textMuted), projectName.c_str());

        // Son projeler ipucu: genişleyebildiğini gösterir.
        if (!recent.empty()) {
            const ImVec4 hintColor = Kui::SircaTheme::withAlpha(palette.iconTint, 0.45f + 0.55f * expandProgress);
            ToolboxUI::drawIcon(drawList, Icon::Recently,
                                ImVec2(hintLeft, barCenterY - hintIconSide * 0.5f),
                                ImVec2(hintLeft + hintIconSide, barCenterY + hintIconSide * 0.5f), col(hintColor));
        }

        // Ana ekrana dön
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(7.0f, 7.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 9.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
        ImGui::SetCursorScreenPos(ImVec2(homeLeft, barCenterY - homeButtonSide * 0.5f));
        if (ToolboxUI::toolButton("##NotchHome", Icon::Home, homeButtonSide - 14.0f, false, tr("Ana ekrana dön"))) {
            result.homeRequested = true;
        }
        ImGui::PopStyleVar(3);

        // ------------------------------------------------ son projeler
        if (expandProgress > 0.01f) {
            drawList->PushClipRect(ImVec2(windowMin.x, windowMin.y + BAR_HEIGHT), windowMax, true);

            const float listTop = windowMin.y + BAR_HEIGHT;
            const float listAlpha = std::clamp((expandProgress - 0.25f) / 0.75f, 0.0f, 1.0f);
            const float sideMargin = 14.0f;

            drawList->AddLine(ImVec2(windowMin.x + sideMargin, listTop), ImVec2(windowMax.x - sideMargin, listTop),
                              col(Kui::SircaTheme::withAlpha(palette.border, palette.border.w * listAlpha)));

            Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
            drawList->AddText(ImVec2(windowMin.x + sideMargin + 6.0f, listTop + 9.0f),
                              col(Kui::SircaTheme::withAlpha(palette.textMuted, listAlpha)), tr("Son projeler"));
            Kui::SircaTheme::popFont();

            float rowTop = listTop + LIST_HEADER_HEIGHT;
            for (const Kdata::ProjectData* project : recent) {
                const ImVec2 rowMin(windowMin.x + sideMargin, rowTop);
                const ImVec2 rowMax(windowMax.x - sideMargin, rowTop + ROW_HEIGHT - 4.0f);

                ImGui::PushID(project->id);
                ImGui::SetCursorScreenPos(rowMin);
                const bool clicked = ImGui::InvisibleButton("##NotchRecent", ImVec2(rowMax.x - rowMin.x, rowMax.y - rowMin.y));
                const bool hovered = ImGui::IsItemHovered();
                ImGui::PopID();

                if (clicked && listAlpha > 0.5f) result.openProjectId = project->id;

                if (hovered) {
                    drawList->AddRectFilled(rowMin, rowMax,
                                            col(Kui::SircaTheme::withAlpha(palette.surfaceHover, palette.surfaceHover.w * listAlpha)), 9.0f);
                }

                const float thumbHeight = rowMax.y - rowMin.y - 10.0f;
                const ImVec2 thumbMin(rowMin.x + 6.0f, rowMin.y + 5.0f);
                const ImVec2 thumbMax(thumbMin.x + thumbHeight * 16.0f / 9.0f, thumbMin.y + thumbHeight);
                drawThumbnail(drawList, *project, thumbMin, thumbMax);

                const float textLeft = thumbMax.x + 12.0f;
                const float textWidth = rowMax.x - textLeft - 10.0f;
                Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
                const float nameHeight = ImGui::GetTextLineHeight();
                const std::string name = fitText(project->name, textWidth);
                drawList->AddText(ImVec2(textLeft, rowMin.y + 6.0f),
                                  col(Kui::SircaTheme::withAlpha(hovered ? palette.accent : palette.text, listAlpha)),
                                  name.c_str());
                Kui::SircaTheme::popFont();

                Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
                const std::string meta = formatRelativeTime(activityTime(*project));
                drawList->AddText(ImVec2(textLeft, rowMin.y + 8.0f + nameHeight),
                                  col(Kui::SircaTheme::withAlpha(palette.textFaint, listAlpha)), meta.c_str());
                Kui::SircaTheme::popFont();

                rowTop += ROW_HEIGHT;
            }

            drawList->PopClipRect();
        }
        fadeVertices(drawList, contentFirstVertex, contentAlpha);

        isHovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows | ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
        if (!transparent) applyWindowShape(ImGui::GetWindowViewport(), static_cast<int>(size.x), static_cast<int>(size.y));
    } else {
        isHovered = false;
    }

    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(4);

    if (isExiting) return Result{};   // geri çekilirken tıklamalar yok sayılır
    return result;
}

// Windows: DWM arka plan bulanıklığı boş bölgeyle açılınca OpenGL çerçevesinin alfası dikkate alınır (GLFW'nin
// saydam pencerelerinde kullandığı yöntem); pencere başına bir kez. Başarısızsa çentik opak çizilir.
void NotchPanel::enableTransparency(ImGuiViewport* viewport) {
#ifdef _WIN32
    if (viewport == nullptr || viewport->PlatformHandleRaw == nullptr) return;
    if (viewport->PlatformHandleRaw == transparentWindow) return;
    transparentWindow = viewport->PlatformHandleRaw;
    transparent = false;
    BOOL composition = FALSE;
    if (FAILED(DwmIsCompositionEnabled(&composition)) || !composition) return;
    HRGN region = CreateRectRgn(0, 0, -1, -1);
    DWM_BLURBEHIND blur{};
    blur.dwFlags = DWM_BB_ENABLE | DWM_BB_BLURREGION;
    blur.fEnable = TRUE;
    blur.hRgnBlur = region;
    const HWND window = static_cast<HWND>(viewport->PlatformHandleRaw);
    transparent = SUCCEEDED(DwmEnableBlurBehindWindow(window, &blur));
    if (region != nullptr) DeleteObject(region);
    if (transparent) {
        SetWindowRgn(window, nullptr, TRUE);   // saydamlıkta yuvarlak köşeler çizimle (kenar yumuşak)
        shapedWindow = nullptr;
    }
#else
    (void)viewport;
#endif
}

void NotchPanel::applyWindowShape(ImGuiViewport* viewport, int width, int height) {
#ifdef _WIN32
    // İşletim sistemi penceresi dikdörtgendir; alt köşeleri yuvarlak bölgeyle kırpılır.
    if (viewport == nullptr || viewport->PlatformHandleRaw == nullptr) return;
    width = Kui::UiScale::toPixels(static_cast<float>(width));      // bölge gerçek pikselle verilir
    height = Kui::UiScale::toPixels(static_cast<float>(height));
    if (viewport->PlatformHandleRaw == shapedWindow && width == shapedWidth && height == shapedHeight) return;

    const int diameter = Kui::UiScale::toPixels(CORNER_RADIUS * 2.0f);
    HRGN region = CreateRoundRectRgn(0, -diameter, width + 1, height + 1, diameter, diameter);
    if (region != nullptr && SetWindowRgn(static_cast<HWND>(viewport->PlatformHandleRaw), region, TRUE) == 0) {
        DeleteObject(region);   // başarısızsa bölge bize kalır
        return;
    }

    shapedWindow = viewport->PlatformHandleRaw;
    shapedWidth = width;
    shapedHeight = height;
#else
    (void)viewport;
    (void)width;
    (void)height;
#endif
}
