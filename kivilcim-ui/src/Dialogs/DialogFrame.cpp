#include "Dialogs/DialogFrame.h"
#include "Platform/Locale.h"
#include "Layers/ToolboxIconButton.h"
#include "Theme/SircaTheme.h"
#include "Shaders/LiquidShader.cuh"
#include "TextureUtility/CudaDynamicTexture.cuh"

#include <ctime>
#include <string>
#include <cstring>
#include <algorithm>

using Kcore::tr;

namespace Kui {
namespace DialogFrame {

namespace {
constexpr float PADDING = 22.0f;
constexpr float BUTTON_HEIGHT = 34.0f;
constexpr float WINDOW_ROUNDING = 14.0f;
constexpr int BACKDROP_WIDTH = 512;
constexpr int BACKDROP_HEIGHT = 288;
constexpr float BACKDROP_SPEED = 1.4f;

CudaDynamicTexture* backdropTexture = nullptr;
int backdropFrame = -1;
float backdropTime = 0.0f;
}

void drawBackdrop(ImDrawList* drawList, const ImVec2& min, const ImVec2& max, float rounding, float opacity,
                  ImDrawFlags corners) {
    const ThemePalette& palette = SircaTheme::palette();
    if (backdropTexture == nullptr) backdropTexture = new CudaDynamicTexture(BACKDROP_WIDTH, BACKDROP_HEIGHT);

    // Doku karede bir kez akar (aynı karede birden çok pencere çizse de).
    const int frame = ImGui::GetFrameCount();
    if (frame != backdropFrame) {
        backdropFrame = frame;
        backdropTime += ImGui::GetIO().DeltaTime * BACKDROP_SPEED;
        cudaSurfaceObject_t surface = backdropTexture->map();
        Kivilcim::Shaders::launchLiquidFlowShader(surface, backdropTexture->getWidth(), backdropTexture->getHeight(),
                                                  backdropTime, 1.5f, 2.1f, make_float3(0.85f, 0.45f, 0.0f));
        backdropTexture->unmap();
    }

    opacity = std::clamp(opacity, 0.0f, 1.0f);
    const ImU32 tint = IM_COL32(255, 255, 255, static_cast<int>(opacity * 255.0f + 0.5f));
    drawList->AddImageRounded(static_cast<ImTextureID>(static_cast<intptr_t>(backdropTexture->getTextureID())), min, max,
                              ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f), tint, rounding, corners);
    // Örtü: shader hissedilir ama metnin kontrastını yutmaz.
    const float scrim = SircaTheme::mode() == Kdata::UITheme::LIGHT ? 0.90f : 0.86f;
    drawList->AddRectFilled(min, max, SircaTheme::u32(SircaTheme::withAlpha(palette.shaderScrim, scrim * opacity)), rounding, corners);
    // Çizgi de zeminle birlikte solar; yoksa saydamlaşan zeminden geriye boş bir çerçeve kalır.
    drawList->AddRect(min, max, SircaTheme::u32(SircaTheme::withAlpha(palette.panelOutline, palette.panelOutline.w * opacity)),
                      rounding, corners, 1.0f);
}

void releaseBackdrop() {
    delete backdropTexture;
    backdropTexture = nullptr;
    backdropFrame = -1;
}

void sectionHeader(const char* title) {
    const ThemePalette& palette = SircaTheme::palette();
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    SircaTheme::pushFont(FontRole::MEDIUM);
    ImGui::PushStyleColor(ImGuiCol_Text, palette.accent);
    ImGui::TextUnformatted(title);
    ImGui::PopStyleColor();
    SircaTheme::popFont();
    const ImVec2 start = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddLine(ImVec2(start.x, start.y + 1.0f),
                                        ImVec2(start.x + ImGui::GetContentRegionAvail().x, start.y + 1.0f),
                                        SircaTheme::u32(palette.border));
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
}

void open(const char* id) {
    ImGui::OpenPopup(id);
}

void placeEditor(ImGuiID viewportId, ImVec2 size) {
    const ImGuiViewport* viewport = viewportId != 0 ? ImGui::FindViewportByID(viewportId) : nullptr;
    if (viewport == nullptr) viewport = ImGui::GetMainViewport();
    ImVec2 center = viewport->GetCenter();
    for (const ImGuiPlatformMonitor& monitor : ImGui::GetPlatformIO().Monitors) {
        const ImVec2 min = monitor.WorkPos;
        const ImVec2 max(min.x + monitor.WorkSize.x, min.y + monitor.WorkSize.y);
        if (center.x < min.x || center.y < min.y || center.x >= max.x || center.y >= max.y) continue;
        size = ImVec2(std::min(size.x, monitor.WorkSize.x), std::min(size.y, monitor.WorkSize.y));
        center.x = std::clamp(center.x, min.x + size.x * 0.5f, max.x - size.x * 0.5f);
        center.y = std::clamp(center.y, min.y + size.y * 0.5f, max.y - size.y * 0.5f);
        break;
    }
    ImGui::SetNextWindowSize(size, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
}

bool begin(const char* id, ImGuiID viewportId, float width) {
    const ThemePalette& palette = SircaTheme::palette();
    const ImGuiViewport* viewport = viewportId != 0 ? ImGui::FindViewportByID(viewportId) : nullptr;
    if (viewport == nullptr) viewport = ImGui::GetMainViewport();

    ImGui::SetNextWindowViewport(viewport->ID);
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(width, 0.0f));

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, WINDOW_ROUNDING);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(PADDING, PADDING - 4.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 8.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(10.0f, 7.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 8.0f));
    ImGui::PushStyleColor(ImGuiCol_PopupBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));   // zemin drawBackdrop'tan
    ImGui::PushStyleColor(ImGuiCol_Border, palette.borderStrong);
    ImGui::PushStyleColor(ImGuiCol_ModalWindowDimBg, ImVec4(0.0f, 0.0f, 0.0f, 0.45f));

    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar;
    if (ImGui::BeginPopupModal(id, nullptr, flags)) {
        const ImVec2 position = ImGui::GetWindowPos();
        const ImVec2 size = ImGui::GetWindowSize();
        drawBackdrop(ImGui::GetWindowDrawList(), position, ImVec2(position.x + size.x, position.y + size.y), WINDOW_ROUNDING);
        return true;
    }

    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(6);
    return false;
}

void end() {
    ImGui::EndPopup();
    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(6);
}

bool header(Icon icon, const char* title, const char* subtitle, const char* closeId) {
    const ThemePalette& palette = SircaTheme::palette();
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    const float badge = 40.0f;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    drawList->AddRectFilled(origin, ImVec2(origin.x + badge, origin.y + badge),
                            SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.16f)), 11.0f);
    ToolboxUI::drawIcon(drawList, icon, ImVec2(origin.x + 9.0f, origin.y + 9.0f),
                        ImVec2(origin.x + badge - 9.0f, origin.y + badge - 9.0f), SircaTheme::u32(palette.accent));
    ImGui::Dummy(ImVec2(badge, badge));
    ImGui::SameLine(0.0f, 14.0f);

    ImGui::BeginGroup();
    SircaTheme::pushFont(FontRole::TITLE);
    ImGui::TextUnformatted(title);
    SircaTheme::popFont();
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::TextUnformatted(subtitle);
    ImGui::PopStyleColor();
    ImGui::EndGroup();

    bool closed = false;
    if (closeId != nullptr) {
        const float side = 18.0f;
        const float button = side + 12.0f;
        ImGui::SameLine();
        const float rightEdge = ImGui::GetWindowPos().x + ImGui::GetWindowSize().x - ImGui::GetStyle().WindowPadding.x;
        ImGui::SetCursorScreenPos(ImVec2(rightEdge - button, origin.y + (badge - button) * 0.5f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.0f, 6.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, button * 0.5f);
        closed = ToolboxUI::toolButton(closeId, Icon::Window_Close, side, false, tr("Kapat"));
        ImGui::PopStyleVar(2);
    }

    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    const ImVec2 lineStart = ImGui::GetCursorScreenPos();
    drawList->AddLine(ImVec2(lineStart.x - PADDING, lineStart.y),
                      ImVec2(lineStart.x + ImGui::GetContentRegionAvail().x + PADDING, lineStart.y),
                      SircaTheme::u32(palette.border));
    ImGui::Dummy(ImVec2(0.0f, 8.0f));
    return closed;
}

std::string dateText(long long seconds) {
    const std::time_t time = static_cast<std::time_t>(seconds);
    std::tm local{};
#ifdef _WIN32
    if (localtime_s(&local, &time) != 0) return "";
#else
    if (localtime_r(&time, &local) == nullptr) return "";
#endif
    char text[32];
    std::strftime(text, sizeof(text), "%d.%m.%Y %H:%M", &local);
    return text;
}

void fieldLabel(const char* text) {
    SircaTheme::pushFont(FontRole::SMALL);
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
    SircaTheme::popFont();
}

bool segmented(const char* id, int* selected, const char* const* labels, int count, float width) {
    const ThemePalette& palette = SircaTheme::palette();
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const float totalWidth = width > 0.0f ? width : ImGui::GetContentRegionAvail().x;
    const float height = ImGui::GetFrameHeight();
    const float itemWidth = totalWidth / static_cast<float>(count);
    const ImVec2 origin = ImGui::GetCursorScreenPos();

    drawList->AddRectFilled(origin, ImVec2(origin.x + totalWidth, origin.y + height), SircaTheme::u32(palette.frameBg),
                            height * 0.5f);

    bool changed = false;
    ImGui::PushID(id);
    for (int i = 0; i < count; ++i) {
        const ImVec2 min(origin.x + itemWidth * i, origin.y);
        const ImVec2 max(min.x + itemWidth, origin.y + height);
        ImGui::SetCursorScreenPos(min);
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("##Segment", ImVec2(itemWidth, height)) && *selected != i) {
            *selected = i;
            changed = true;
        }
        const bool hovered = ImGui::IsItemHovered();
        ImGui::PopID();

        const bool active = *selected == i;
        if (active) {
            drawList->AddRectFilled(ImVec2(min.x + 2.0f, min.y + 2.0f), ImVec2(max.x - 2.0f, max.y - 2.0f),
                                    SircaTheme::u32(palette.accent), height * 0.5f - 2.0f);
        } else if (hovered) {
            drawList->AddRectFilled(ImVec2(min.x + 2.0f, min.y + 2.0f), ImVec2(max.x - 2.0f, max.y - 2.0f),
                                    SircaTheme::u32(palette.frameBgHovered), height * 0.5f - 2.0f);
        }
        const char* end = std::strstr(labels[i], "##");   // "##" sonrası görünmez (ImGui kuralı)
        const ImVec2 textSize = ImGui::CalcTextSize(labels[i], end);
        drawList->AddText(ImVec2(min.x + (itemWidth - textSize.x) * 0.5f, min.y + (height - textSize.y) * 0.5f),
                          SircaTheme::u32(active ? palette.onAccent : palette.text), labels[i], end);
    }
    ImGui::PopID();
    ImGui::SetCursorScreenPos(origin);
    ImGui::Dummy(ImVec2(totalWidth, height));
    return changed;
}

void preview(unsigned int textureId, float imageAspect, const ImVec2& size,
             float uvLeft, float uvTop, float uvRight, float uvBottom) {
    const ThemePalette& palette = SircaTheme::palette();
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 end(origin.x + size.x, origin.y + size.y);
    drawList->AddRectFilled(origin, end, SircaTheme::u32(palette.thumbnailBg), 10.0f);

    if (textureId != 0 && imageAspect > 0.0f) {
        float width = size.x - 16.0f;
        float height = width / imageAspect;
        if (height > size.y - 16.0f) {
            height = size.y - 16.0f;
            width = height * imageAspect;
        }
        const ImVec2 min(origin.x + (size.x - width) * 0.5f, origin.y + (size.y - height) * 0.5f);
        const ImVec2 max(min.x + width, min.y + height);
        // Doku dikey çevrik: v = 1 - y
        drawList->AddImageRounded(static_cast<ImTextureID>(static_cast<intptr_t>(textureId)), min, max,
                                  ImVec2(uvLeft, 1.0f - uvTop), ImVec2(uvRight, 1.0f - uvBottom), IM_COL32_WHITE, 4.0f);
        drawList->AddRect(min, max, SircaTheme::u32(palette.border), 4.0f);
    }
    drawList->AddRect(origin, end, SircaTheme::u32(palette.border), 10.0f);
    ImGui::Dummy(size);
}

// Verilen genişlik çeviriye dar gelirse düğme metne göre büyür.
static ImVec2 fitted(const char* label, const ImVec2& size) {
    if (size.x <= 0.0f) return size;
    const float needed = ImGui::CalcTextSize(label, nullptr, true).x + ImGui::GetStyle().FramePadding.x * 2.0f;
    return ImVec2(std::max(size.x, needed), size.y);
}

bool accentButton(const char* label, const ImVec2& size) {
    const ThemePalette& palette = SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_Button, palette.accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.accentHover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, palette.accentActive);
    ImGui::PushStyleColor(ImGuiCol_Text, palette.onAccent);
    const bool pressed = ImGui::Button(label, fitted(label, size));
    ImGui::PopStyleColor(4);
    return pressed;
}

bool secondaryButton(const char* label, const ImVec2& size) {
    const ThemePalette& palette = SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_Button, palette.button);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.buttonHovered);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, palette.buttonActive);
    const bool pressed = ImGui::Button(label, fitted(label, size));
    ImGui::PopStyleColor(3);
    return pressed;
}

bool dangerButton(const char* label, const ImVec2& size) {
    const ThemePalette& palette = SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_Button, palette.danger);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, SircaTheme::withAlpha(palette.danger, 0.85f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, SircaTheme::withAlpha(palette.danger, 0.7f));
    ImGui::PushStyleColor(ImGuiCol_Text, palette.onAccent);
    const bool pressed = ImGui::Button(label, fitted(label, size));
    ImGui::PopStyleColor(4);
    return pressed;
}

bool footer(const char* info, const char* confirmLabel, bool confirmEnabled, bool& cancelled, const char* cancelLabel,
            bool destructive) {
    const ThemePalette& palette = SircaTheme::palette();
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    const ImVec2 lineStart = ImGui::GetCursorScreenPos();
    drawList->AddLine(ImVec2(lineStart.x - PADDING, lineStart.y),
                      ImVec2(lineStart.x + ImGui::GetContentRegionAvail().x + PADDING, lineStart.y),
                      SircaTheme::u32(palette.border));
    ImGui::Dummy(ImVec2(0.0f, 8.0f));

    const ImVec2 cancelSize(std::max(104.0f, ImGui::CalcTextSize(cancelLabel).x + 28.0f), BUTTON_HEIGHT);
    const ImVec2 confirmSize(std::max(130.0f, ImGui::CalcTextSize(confirmLabel).x + 36.0f), BUTTON_HEIGHT);
    const float buttonsWidth = cancelSize.x + confirmSize.x + ImGui::GetStyle().ItemSpacing.x;
    const float rowStart = ImGui::GetCursorPosX();
    const float available = ImGui::GetContentRegionAvail().x;

    if (info != nullptr && info[0] != '\0') {
        const float infoWidth = available - buttonsWidth - 12.0f;
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (BUTTON_HEIGHT - ImGui::GetTextLineHeight()) * 0.5f);
        SircaTheme::pushFont(FontRole::SMALL);
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
        ImGui::PushClipRect(ImGui::GetCursorScreenPos(),
                            ImVec2(ImGui::GetCursorScreenPos().x + infoWidth, ImGui::GetCursorScreenPos().y + 40.0f), true);
        ImGui::TextUnformatted(info);
        ImGui::PopClipRect();
        ImGui::PopStyleColor();
        SircaTheme::popFont();
        ImGui::SameLine();
    }
    ImGui::SetCursorPosX(rowStart + available - buttonsWidth);
    const float rowTop = lineStart.y - ImGui::GetWindowPos().y + 8.0f + ImGui::GetStyle().ItemSpacing.y;
    ImGui::SetCursorPosY(rowTop);

    cancelled = secondaryButton(cancelLabel, cancelSize) || ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    ImGui::SameLine();
    ImGui::SetCursorPosY(rowTop);   // soldaki bilgi metni satırın hizasını kaydırır
    ImGui::BeginDisabled(!confirmEnabled);
    const bool confirmed = (destructive ? dangerButton(confirmLabel, confirmSize) : accentButton(confirmLabel, confirmSize)) ||
                           (confirmEnabled && !ImGui::GetIO().WantTextInput &&
                            (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)));
    ImGui::EndDisabled();
    return confirmed && !cancelled;
}

} // namespace DialogFrame
} // namespace Kui
