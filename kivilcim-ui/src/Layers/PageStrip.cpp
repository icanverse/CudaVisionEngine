#include "Layers/PageStrip.h"
#include "Platform/Locale.h"

#include "CanvasPanel.h"
#include "Layers/ToolboxIconButton.h"
#include "Plugins/PluginUi.h"
#include "Theme/SircaTheme.h"
#include "Audio/AudioPlayer.h"
#include "Presentation/PresentationAudio.h"
#include "Presentation/PageMotionPlayer.h"
#include "Presentation/PresentationFeature.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using Kcore::tr;

namespace {

constexpr float THUMB_HEIGHT = 58.0f;
constexpr float THUMB_MIN_WIDTH = 44.0f;
constexpr float THUMB_MAX_WIDTH = 118.0f;
constexpr float STRIP_PADDING = 6.0f;
constexpr float BAR_HEIGHT = 32.0f;
constexpr float ICON = 18.0f;
constexpr float MIN_ZOOM = 0.10f;   // CanvasPanel ile aynı sınırlar
constexpr float MAX_ZOOM = 32.0f;
constexpr const char* PAGE_PAYLOAD = "SIRCA_SAYFA";

constexpr float MUSIC_LANE = 12.0f;   // küçük resimlerin altındaki ince müzik şeridi

// Müzik şeridi yalnızca sunum araçları (OZELLIK sunum) açıkken yer kaplar.
float stripHeight() {
    return THUMB_HEIGHT + STRIP_PADDING * 2.0f + 6.0f + (Kui::PresentationFeature::available() ? MUSIC_LANE : 0.0f);
}

// İki küçük resim arasında geçiş düğmesi: sonraki sayfanın giriş geçişi ve eklentilerin "sayfa arası" öğeleri.
constexpr float BETWEEN_GAP = 22.0f;

// Geçiş simgesi: üst üste binen iki sayfa (geçiş seçiliyse öndeki dolu).
void drawTransitionGlyph(ImDrawList* drawList, const ImVec2& center, ImU32 color, bool filled) {
    const ImVec2 backMin(center.x - 6.5f, center.y - 4.0f), backMax(center.x + 1.5f, center.y + 4.0f);
    const ImVec2 frontMin(center.x - 1.5f, center.y - 4.0f), frontMax(center.x + 6.5f, center.y + 4.0f);
    drawList->AddRect(backMin, backMax, color, 1.5f, 0, 1.2f);
    if (filled) drawList->AddRectFilled(frontMin, frontMax, color, 1.5f);
    else drawList->AddRect(frontMin, frontMax, color, 1.5f, 0, 1.2f);
}

float aspectOf(const Kdata::PageData& page) {
    if (page.width > 0 && page.height > 0) return static_cast<float>(page.width) / static_cast<float>(page.height);
    if (page.thumbWidth > 0 && page.thumbHeight > 0) return static_cast<float>(page.thumbWidth) / page.thumbHeight;
    return 16.0f / 9.0f;
}

// Etkin sayfa ekrandaki birleştirmeyle (canlı), diğerleri küçük resimleriyle çizilir.
unsigned int textureOf(const Kdata::WorkspaceStateData& state, int index) {
    const Kdata::PageData& page = state.pages.pages[index];
    if (index == state.pages.activeIndex && state.project.proxyID != 0) return state.project.proxyID;
    return page.thumbnail;
}

// Küçük resim: zemin, görüntü (satır 0 alt kenar), numara, etkin sayfa çerçevesi.
void drawThumbnail(ImDrawList* drawList, const Kdata::WorkspaceStateData& state, int index, const ImVec2& min,
                   const ImVec2& max, bool hovered) {
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const bool active = index == state.pages.activeIndex;
    drawList->AddRectFilled(min, max, Kui::SircaTheme::u32(palette.thumbnailBg), 5.0f);
    if (const unsigned int texture = textureOf(state, index); texture != 0) {
        drawList->AddImageRounded((ImTextureID)(intptr_t)texture, min, max, ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f),
                                  IM_COL32_WHITE, 5.0f);
    }
    if (active) {
        drawList->AddRect(ImVec2(min.x - 2.0f, min.y - 2.0f), ImVec2(max.x + 2.0f, max.y + 2.0f),
                          Kui::SircaTheme::u32(palette.accent), 7.0f, 0, 2.0f);
    } else {
        drawList->AddRect(min, max, Kui::SircaTheme::u32(hovered ? palette.borderStrong : palette.border), 5.0f);
    }

    char number[16];
    std::snprintf(number, sizeof(number), "%d", index + 1);
    Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
    const ImVec2 size = ImGui::CalcTextSize(number);
    const ImVec2 badgeMin(min.x + 3.0f, max.y - size.y - 5.0f);
    const ImVec2 badgeMax(badgeMin.x + size.x + 8.0f, max.y - 3.0f);
    drawList->AddRectFilled(badgeMin, badgeMax, IM_COL32(0, 0, 0, 150), 4.0f);
    drawList->AddText(ImVec2(badgeMin.x + 4.0f, badgeMin.y + 1.0f), IM_COL32(255, 255, 255, 235), number);
    if (!state.pages.pages[index].audioPath.empty() && Kui::PresentationFeature::available()) {
        // sesli sayfa: sol üstte hoparlör
        const ImVec2 iconMin(min.x + 3.0f, min.y + 3.0f);
        drawList->AddRectFilled(iconMin, ImVec2(iconMin.x + 18.0f, iconMin.y + 16.0f), IM_COL32(0, 0, 0, 150), 4.0f);
        Kui::PresentationAudio::drawSpeaker(drawList, ImVec2(iconMin.x + 9.5f, iconMin.y + 8.0f), 11.0f, IM_COL32(255, 255, 255, 235));
    }
    if (state.pages.pages[index].modified || (active && state.history.canUndo)) {
        // kaydedilmemiş değişiklik noktası
        drawList->AddCircleFilled(ImVec2(max.x - 7.0f, min.y + 7.0f), 3.0f, Kui::SircaTheme::u32(palette.accent));
    }
    Kui::SircaTheme::popFont();
}

bool smallIconButton(const char* id, Icon icon, const char* tooltip, bool selected = false) {
    const bool pressed = ToolboxUI::toolButton(id, icon, ICON, selected, tooltip);
    return pressed;
}

} // namespace

float PageStrip::height(const Kdata::WorkspaceStateData& state) {
    const Kdata::PagesData& pages = state.pages;
    return BAR_HEIGHT + (pages.presentation && pages.stripOpen && !pages.gridView ? stripHeight() : 0.0f);
}

void PageStrip::toggleFocusMode(Kdata::WorkspaceStateData* state) {
    Kdata::PagesData& pages = state->pages;
    Kdata::ToolbarVisibility& toolbars = state->editors.toolbars;
    if (!pages.focusMode) {
        pages.focusSavedToolbars = toolbars;
        toolbars.baseBar = toolbars.contextBar = toolbars.leftPanel = false;
        toolbars.rightPanel = toolbars.properties = toolbars.layers = toolbars.assistant = false;
        pages.focusMode = true;
    } else {
        toolbars = pages.focusSavedToolbars;
        pages.focusMode = false;
    }
}

void PageStrip::render(Kdata::WorkspaceStateData* state, float left, float right, float bottom) {
    if (state == nullptr || state->pages.pages.empty()) return;
    Kdata::PagesData& pages = state->pages;

    // Esc odak modundan / ızgaradan çıkar; Page Up / Page Down sayfa değiştirir.
    const ImGuiIO& io = ImGui::GetIO();
    if (!io.WantTextInput && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId) &&
        state->editors.activeEditor == Kdata::ExclusiveEditor::NONE) {
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            if (pages.gridView) pages.gridView = false;
            else if (pages.focusMode) toggleFocusMode(state);
        }
        if (!pages.presentation) {
            // sayfa kısayolları yalnızca sunumda
        } else if (ImGui::IsKeyPressed(ImGuiKey_PageDown, false) && pages.activeIndex + 1 < pages.count()) {
            pages.ask(Kdata::PageRequest::SWITCH_TO, pages.activeIndex + 1);
        } else if (ImGui::IsKeyPressed(ImGuiKey_PageUp, false) && pages.activeIndex > 0) {
            pages.ask(Kdata::PageRequest::SWITCH_TO, pages.activeIndex - 1);
        }
    }

    const float width = std::max(right - left, 200.0f);
    const float panelHeight = height(*state);
    ImGui::SetCursorPos(ImVec2(left, bottom - panelHeight));
    // Şeffaf, kenarlıksız: küçük resimler ve bar doğrudan çalışma alanının üstünde durur.
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    if (ImGui::BeginChild("Sayfa_Paneli", ImVec2(width, panelHeight), ImGuiChildFlags_None,
                          ToolboxUI::floatingPanelFlags() | ImGuiWindowFlags_NoBackground)) {
        if (pages.presentation && pages.stripOpen && !pages.gridView) renderStrip(state, width);
        renderBar(state, width);
        renderPopups(state);
    }
    ImGui::EndChild();
    ImGui::PopStyleVar(2);
}

void PageStrip::renderStrip(Kdata::WorkspaceStateData* state, float width) {
    Kdata::PagesData& pages = state->pages;
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    ImGui::SetCursorPos(ImVec2(STRIP_PADDING, STRIP_PADDING));
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, 6.0f);
    if (ImGui::BeginChild("Sayfa_Seridi", ImVec2(width - STRIP_PADDING * 2.0f, stripHeight() - STRIP_PADDING), ImGuiChildFlags_None,
                          ImGuiWindowFlags_HorizontalScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                              ImGuiWindowFlags_NoBackground)) {
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImGuiIO& io = ImGui::GetIO();
        if (ImGui::IsWindowHovered() && io.MouseWheel != 0.0f) {
            ImGui::SetScrollX(ImGui::GetScrollX() - io.MouseWheel * 60.0f);
        }

        const float gap = BETWEEN_GAP;
        // Sayfa arası simgesi: geçiş seçici (sunum araçları) ve / veya eklentilerin SAYFA_ARASI öğeleri.
        const bool tools = Kui::PresentationFeature::available();
        const bool betweenPages = tools || !Kui::PluginUi::visible(Kplugin::UiPoint::BETWEEN_PAGES).empty();
        float x = 2.0f;
        std::vector<ImVec2> thumbSpans;   // küçük resimlerin yatay aralığı (müzik şeridi için)
        thumbSpans.reserve(static_cast<std::size_t>(pages.count()));
        ImVec2 contextAnchor;   // sağ tıklanan sayfanın üst kenarı
        for (int i = 0; i < pages.count(); ++i) {
            const Kdata::PageData& page = pages.pages[i];
            const float thumbWidth = std::clamp(THUMB_HEIGHT * aspectOf(page), THUMB_MIN_WIDTH, THUMB_MAX_WIDTH);
            thumbSpans.push_back(ImVec2(x, x + thumbWidth));
            ImGui::SetCursorPos(ImVec2(x, 2.0f));
            ImGui::PushID(page.id);
            ImGui::InvisibleButton("sayfa", ImVec2(thumbWidth, THUMB_HEIGHT));
            const bool hovered = ImGui::IsItemHovered();
            // Bırakınca geçilir; sürükleme (sıralama) sayfayı değiştirmez.
            if (ImGui::IsItemDeactivated() && hovered && ImGui::GetIO().MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] < 25.0f &&
                i != pages.activeIndex) {
                pages.ask(Kdata::PageRequest::SWITCH_TO, i);
            }
            if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                contextIndex = i;
                openMenu = true;   // menü sayfa kimliğinin dışında açılır
            }
            if (hovered) ImGui::SetItemTooltip("%d. %s", i + 1, page.name.c_str());

            // Sürükleyerek sıralama
            if (ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceNoPreviewTooltip)) {
                ImGui::SetDragDropPayload(PAGE_PAYLOAD, &i, sizeof(int));
                ImGui::EndDragDropSource();
            }
            if (ImGui::BeginDragDropTarget()) {
                if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(PAGE_PAYLOAD)) {
                    const int from = *static_cast<const int*>(payload->Data);
                    if (from != i) pages.ask(Kdata::PageRequest::MOVE_PAGE, from, i);
                }
                ImGui::EndDragDropTarget();
            }

            const ImVec2 min = ImGui::GetItemRectMin();
            const ImVec2 max = ImGui::GetItemRectMax();
            const float thumbTop = min.y;
            if (i == contextIndex) contextAnchor = ImVec2((min.x + max.x) * 0.5f, min.y);
            drawThumbnail(drawList, *state, i, min, max, hovered);
            if (ImGui::GetDragDropPayload() != nullptr && hovered) {
                drawList->AddLine(ImVec2(min.x - gap * 0.5f, min.y), ImVec2(min.x - gap * 0.5f, max.y),
                                  Kui::SircaTheme::u32(palette.accent), 2.0f);
            }
            if (i == pages.activeIndex && lastActiveIndex != pages.activeIndex) {
                ImGui::SetScrollHereX(0.5f);
                lastActiveIndex = pages.activeIndex;
            }
            ImGui::PopID();

            // Sayfa arası: sonraki sayfanın giriş geçişi
            if (betweenPages && i + 1 < pages.count()) {
                const Kdata::PageData& nextPage = pages.pages[i + 1];
                ImGui::SetCursorPos(ImVec2(x + thumbWidth + 1.0f, 2.0f + (THUMB_HEIGHT - BETWEEN_GAP) * 0.5f));
                ImGui::PushID(page.id);
                if (ImGui::InvisibleButton("arasi", ImVec2(BETWEEN_GAP - 2.0f, BETWEEN_GAP))) {
                    transitionPageId = nextPage.id;
                    transitionAnchor = ImVec2((ImGui::GetItemRectMin().x + ImGui::GetItemRectMax().x) * 0.5f, thumbTop);
                    openTransition = true;
                }
                const bool betweenHovered = ImGui::IsItemHovered();
                const bool chosen = tools && !nextPage.transition.id.empty();
                if (betweenHovered && !tools) {
                    ImGui::SetItemTooltip(tr("Eklenti işlemleri"));
                } else if (betweenHovered) {
                    const Krender::TransitionDefinition* definition = Kui::transitionOf(nextPage);
                    if (definition != nullptr) {
                        ImGui::SetItemTooltip(tr("Geçiş: %s · %.1f sn"), definition->displayName().c_str(), nextPage.transition.duration);
                    } else {
                        ImGui::SetItemTooltip(chosen ? tr("Geçişin eklentisi kurulu değil") : tr("Geçiş ekle"));
                    }
                }
                const ImVec2 betweenMin = ImGui::GetItemRectMin();
                const ImVec2 betweenMax = ImGui::GetItemRectMax();
                const ImVec2 center((betweenMin.x + betweenMax.x) * 0.5f, (betweenMin.y + betweenMax.y) * 0.5f);
                if (betweenHovered) drawList->AddCircleFilled(center, BETWEEN_GAP * 0.5f, Kui::SircaTheme::u32(palette.buttonHovered));
                const ImVec4 tint = chosen ? palette.accent : betweenHovered ? palette.iconTint
                                                                              : Kui::SircaTheme::withAlpha(palette.textFaint, 0.6f);
                drawTransitionGlyph(drawList, center, Kui::SircaTheme::u32(tint), chosen);
                ImGui::PopID();
            }
            x += thumbWidth + gap;
        }
        if (tools) renderMusicLane(state, thumbSpans);

        if (openMenu) {
            ImGui::OpenPopup("Sayfa_Menusu");
            openMenu = false;
        }

        // "+": boş sayfa ya da görselden
        ImGui::SetCursorPos(ImVec2(x, 2.0f));
        ImGui::PushStyleColor(ImGuiCol_Button, palette.button);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.buttonHovered);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, palette.buttonActive);
        if (ImGui::Button("##sayfa_ekle", ImVec2(THUMB_HEIGHT, THUMB_HEIGHT))) ImGui::OpenPopup("Sayfa_Ekle");
        ImGui::PopStyleColor(3);
        ImGui::SetItemTooltip(tr("Sayfa ekle"));
        {
            const ImVec2 min = ImGui::GetItemRectMin();
            const ImVec2 max = ImGui::GetItemRectMax();
            const ImVec2 center((min.x + max.x) * 0.5f, (min.y + max.y) * 0.5f);
            ToolboxUI::drawIcon(drawList, Icon::Add, ImVec2(center.x - 11.0f, center.y - 11.0f),
                                ImVec2(center.x + 11.0f, center.y + 11.0f), Kui::SircaTheme::u32(palette.iconTint));
        }
        if (ImGui::BeginPopup("Sayfa_Ekle")) {
            if (ImGui::MenuItem(tr("Boş sayfa"))) pages.ask(Kdata::PageRequest::ADD_BLANK, pages.activeIndex + 1);
            if (ImGui::MenuItem(tr("Görselden sayfa..."))) pages.ask(Kdata::PageRequest::ADD_IMAGES, pages.activeIndex + 1);
            ImGui::EndPopup();
        }

        if (ImGui::BeginPopup("Sayfa_Menusu")) {
            if (pages.valid(contextIndex)) {
                ImGui::TextDisabled("%d. %s", contextIndex + 1, pages.pages[contextIndex].name.c_str());
                ImGui::Separator();
                if (ImGui::MenuItem(tr("Çoğalt"))) pages.ask(Kdata::PageRequest::DUPLICATE_PAGE, contextIndex);
                if (ImGui::MenuItem(tr("Yeniden adlandır..."))) {
                    std::snprintf(renameBuffer, sizeof(renameBuffer), "%s", pages.pages[contextIndex].name.c_str());
                    openRename = true;
                }
                if (ImGui::MenuItem(tr("Sola taşı"), nullptr, false, contextIndex > 0)) {
                    pages.ask(Kdata::PageRequest::MOVE_PAGE, contextIndex, contextIndex - 1);
                }
                if (ImGui::MenuItem(tr("Sağa taşı"), nullptr, false, contextIndex + 1 < pages.count())) {
                    pages.ask(Kdata::PageRequest::MOVE_PAGE, contextIndex, contextIndex + 1);
                }
                if (tools) {
                    ImGui::Separator();
                    if (ImGui::MenuItem(contextIndex > 0 ? tr("Geçiş...") : tr("Açılış geçişi..."))) {
                        transitionPageId = pages.pages[contextIndex].id;
                        transitionAnchor = contextAnchor;
                        openTransition = true;
                    }
                    if (ImGui::BeginMenu(tr("Hareketli fotoğraf"))) {
                        Kui::PageMotionPlayer::menuItems(*state, contextIndex);
                        ImGui::EndMenu();
                    }
                    renderAudioMenu(state, contextIndex);
                }
                ImGui::Separator();
                renderTransferMenu(state, contextIndex);
                ImGui::Separator();
                if (ImGui::MenuItem(tr("Sil..."), nullptr, false, pages.count() > 1)) openRemove = true;
            }
            ImGui::EndPopup();
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
}

// Küçük resimlerin altında ince müzik şeridi: müzik varsa tüm sayfaların altından geçen vurgu renginde bir çizgi
// (başında hoparlör), sesli sayfaların altında kısa açık renkli bir parça. Tıklayınca Sunum ayarları açılır.
void PageStrip::renderMusicLane(Kdata::WorkspaceStateData* state, const std::vector<ImVec2>& thumbSpans) {
    if (thumbSpans.empty()) return;
    Kdata::PagesData& pages = state->pages;
    const Kdata::PresentationSettings& settings = pages.settings;
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    const float laneTop = 2.0f + THUMB_HEIGHT + 3.0f;
    const float left = thumbSpans.front().x;
    const float right = thumbSpans.back().y;
    ImGui::SetCursorPos(ImVec2(left, laneTop));
    ImGui::InvisibleButton("##muzik_seridi", ImVec2(std::max(right - left, 1.0f), MUSIC_LANE));
    const bool hovered = ImGui::IsItemHovered();
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) pages.settingsOpen = true;
    const ImVec2 min = ImGui::GetItemRectMin();
    const ImVec2 max = ImGui::GetItemRectMax();
    const float centerY = (min.y + max.y) * 0.5f;

    const bool hasMusic = !settings.musicPath.empty();
    Kui::AudioPlayer& player = Kui::AudioPlayer::instance();
    const bool musicPlaying = hasMusic && ((player.isPlaying(Kui::AudioPlayer::Channel::PREVIEW) &&
                                            player.currentPath(Kui::AudioPlayer::Channel::PREVIEW) == settings.musicPath) ||
                                           player.isPlaying(Kui::AudioPlayer::Channel::MUSIC));
    const float iconSize = 9.0f;
    const float lineStart = min.x + iconSize + 5.0f;
    if (hasMusic) {
        const ImVec4 color = Kui::SircaTheme::withAlpha(palette.accent, hovered ? 1.0f : 0.8f);
        const float thickness = hovered ? 3.0f : 2.0f;
        drawList->AddLine(ImVec2(lineStart, centerY), ImVec2(max.x, centerY), Kui::SircaTheme::u32(color), thickness);
        if (musicPlaying) {
            // çalarken çizgi boyunca kayan parıltı
            const float t = static_cast<float>(std::fmod(ImGui::GetTime() * 0.35, 1.0));
            const float glowX = lineStart + (max.x - lineStart) * t;
            drawList->AddCircleFilled(ImVec2(glowX, centerY), 3.5f, IM_COL32(255, 255, 255, 220));
        }
        Kui::PresentationAudio::drawSpeaker(drawList, ImVec2(min.x + iconSize * 0.5f + 1.0f, centerY), iconSize,
                                            Kui::SircaTheme::u32(color));
    } else {
        // müzik yok: soluk kesikli çizgi
        const ImU32 faint = Kui::SircaTheme::u32(Kui::SircaTheme::withAlpha(palette.textFaint, hovered ? 0.7f : 0.3f));
        for (float dash = lineStart; dash < max.x; dash += 8.0f) {
            drawList->AddLine(ImVec2(dash, centerY), ImVec2(std::min(dash + 4.0f, max.x), centerY), faint, 1.0f);
        }
        Kui::PresentationAudio::drawSpeaker(drawList, ImVec2(min.x + iconSize * 0.5f + 1.0f, centerY), iconSize, faint, true);
    }
    // Sayfa sesleri: kendi sayfasının altında kısa parça
    for (int i = 0; i < pages.count() && i < static_cast<int>(thumbSpans.size()); ++i) {
        if (pages.pages[i].audioPath.empty()) continue;
        const float a = std::max(min.x + thumbSpans[i].x - left + 4.0f, lineStart);
        const float b = min.x + thumbSpans[i].y - left - 4.0f;
        if (b <= a) continue;
        drawList->AddLine(ImVec2(a, centerY + 3.5f), ImVec2(b, centerY + 3.5f), Kui::SircaTheme::u32(Kui::SircaTheme::withAlpha(palette.text, 0.75f)),
                          2.0f);
    }

    if (hovered) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        if (hasMusic) {
            ImGui::SetTooltip(tr("Müzik: %s · %%%d%s\nTıkla: Sunum ayarları"), Kui::PresentationAudio::fileName(settings.musicPath).c_str(),
                              static_cast<int>(settings.musicVolume * 100.0f + 0.5f), settings.musicLoop ? tr(" · döngü") : "");
        } else {
            ImGui::SetTooltip(tr("Arka plan müziği yok\nTıkla: müzik ve sayfa sesleri (Sunum ayarları)"));
        }
    }
}

// Sayfa sesi: ekle / değiştir, dinle, kaldır (gösterimde sayfa açılınca çalar).
void PageStrip::renderAudioMenu(Kdata::WorkspaceStateData* state, int pageIndex) {
    Kdata::PagesData& pages = state->pages;
    Kdata::PageData& page = pages.pages[pageIndex];
    Kui::AudioPlayer& player = Kui::AudioPlayer::instance();
    if (ImGui::MenuItem(page.audioPath.empty() ? tr("Ses ekle...") : tr("Sesi değiştir..."))) {
        std::string error;
        const std::string imported = Kui::PresentationAudio::pickAndImport(state->project, tr("Sayfa sesi seç"), error);
        if (!imported.empty()) {
            page.audioPath = imported;
            pages.structureModified = true;
        } else if (!error.empty()) {
            state->documents.message = error;
            state->documents.messageError = true;
            state->documents.messageUntil = ImGui::GetTime() + 4.0;
        }
    }
    if (!page.audioPath.empty()) {
        const bool playing = player.isPlaying(Kui::AudioPlayer::Channel::PREVIEW) &&
                             player.currentPath(Kui::AudioPlayer::Channel::PREVIEW) == page.audioPath;
        if (ImGui::MenuItem(playing ? tr("Sesi durdur") : tr("Sesi dinle"), Kui::PresentationAudio::fileName(page.audioPath).c_str())) {
            if (playing) player.stop(Kui::AudioPlayer::Channel::PREVIEW);
            else player.play(Kui::AudioPlayer::Channel::PREVIEW, page.audioPath, page.audioVolume, false);
        }
        if (ImGui::MenuItem(tr("Sesi kaldır"))) {
            if (playing) player.stop(Kui::AudioPlayer::Channel::PREVIEW);
            page.audioPath.clear();
            pages.structureModified = true;
        }
    }
}

void PageStrip::renderBar(Kdata::WorkspaceStateData* state, float width) {
    Kdata::PagesData& pages = state->pages;
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const float top = height(*state) - BAR_HEIGHT;
    const float rowCenter = top + BAR_HEIGHT * 0.5f;
    const float buttonSide = ICON + ToolboxUI::BUTTON_PADDING * 2.0f;
    const float buttonY = rowCenter - buttonSide * 0.5f;

    Kui::SircaTheme::pushFont(Kui::FontRole::SMALL);
    const float textY = rowCenter - ImGui::GetTextLineHeight() * 0.5f;

    // Sağdan sola: yardım, odak modu, ızgara, sayaç, "Sayfalar", yüzde, yakınlaştırma.
    float x = width - 8.0f;
    const auto place = [&](float itemWidth, float y) {
        x -= itemWidth;
        ImGui::SetCursorPos(ImVec2(x, y));
        x -= 4.0f;
    };

    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ToolboxUI::BUTTON_PADDING, ToolboxUI::BUTTON_PADDING));
    place(buttonSide, buttonY);
    if (smallIconButton("##kisayollar", Icon::Help, tr("Kısayollar"))) openHelp = true;
    place(buttonSide, buttonY);
    if (smallIconButton("##odak", pages.focusMode ? Icon::Fullscreen_Exit : Icon::Fullscreen,
                        pages.focusMode ? tr("Panelleri göster (Esc)") : tr("Odak modu: panelleri gizle"), pages.focusMode)) {
        toggleFocusMode(state);
    }
    // Eklenti düğmeleri (ALT_BAR): odak modunun solunda, sağdan sola.
    for (const Kplugin::UiItem& item : Kui::PluginUi::visible(Kplugin::UiPoint::BOTTOM_BAR)) {
        place(buttonSide, buttonY);
        const std::string id = "##eklenti_" + item.id;
        const std::string tooltip = item.displayName() + tr("  (eklenti)");
        if (ToolboxUI::toolButton(id.c_str(), Kui::PluginUi::icon(item), Kui::PluginUi::texture(item), ICON, false, tooltip.c_str())) {
            Kui::PluginUi::call(item, item.procedure);
        }
    }
    if (pages.presentation) {
    place(buttonSide, buttonY);
    if (smallIconButton("##izgara", Icon::Grid, tr("Tüm sayfalar"), pages.gridView)) pages.gridView = !pages.gridView;
    if (Kui::PresentationFeature::available()) {
        place(buttonSide, buttonY);
        if (smallIconButton("##sunum_ayarlari", Icon::Settings, tr("Sunum ayarları: slayt boyutu, müzik, sayfa sesleri"), pages.settingsOpen)) {
            pages.settingsOpen = true;
        }
        place(buttonSide, buttonY);
        if (smallIconButton("##gosterim", Icon::Play, tr("Gösterimi bu sayfadan başlat (F5: baştan)"))) {
            pages.showRequested = true;
            pages.showFromCurrent = true;
        }
    } else {
        // Eklenti yok: Eklentiler sayfasına götüren ipucu (belgede gizli kalan sunum verisi varsa vurgulu).
        const bool hidden = Kui::PresentationFeature::hasData(pages);
        const char* label = tr("Sunum araçlarını ekle");
        const float hintWidth = ImGui::CalcTextSize(label).x + 16.0f;
        place(hintWidth, buttonY);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.buttonHovered);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, palette.buttonActive);
        ImGui::PushStyleColor(ImGuiCol_Text, hidden ? palette.accent : palette.textMuted);
        if (ImGui::Button(label, ImVec2(hintWidth, buttonSide))) Kui::PresentationFeature::openPluginPage(*state);
        ImGui::PopStyleColor(4);
        ImGui::SetItemTooltip("%s", hidden ? tr("Bu belgede müzik, sayfa sesi ya da geçiş var; Sunum eklentisi olmadan görünmez.\n"
                                             "Veriler belgede korunur. Tıkla: Eklentiler sayfası")
                                           : tr("Tam ekran gösterim, müzik ve geçişler Sunum eklentisiyle gelir.\n"
                                             "Tıkla: Eklentiler sayfası"));
    }

    char counter[32];
    std::snprintf(counter, sizeof(counter), "%d / %d", pages.activeIndex + 1, pages.count());
    const float counterWidth = ImGui::CalcTextSize(counter).x;
    place(counterWidth + 6.0f, textY);
    ImGui::TextColored(palette.textMuted, "%s", counter);

    // "Sayfalar": şeridi açar / kapatır
    const char* pagesLabel = tr("Sayfalar");
    const float labelWidth = ImGui::CalcTextSize(pagesLabel).x;
    const float pagesButtonWidth = ICON + labelWidth + 22.0f;
    place(pagesButtonWidth, buttonY);
    {
        const bool open = pages.stripOpen && !pages.gridView;
        ImGui::PushStyleColor(ImGuiCol_Button, open ? palette.surfaceSelected : ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.buttonHovered);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, palette.buttonActive);
        if (ImGui::Button("##sayfalar", ImVec2(pagesButtonWidth, buttonSide))) {
            if (pages.gridView) {
                pages.gridView = false;
                pages.stripOpen = true;
            } else {
                pages.stripOpen = !pages.stripOpen;
            }
        }
        ImGui::PopStyleColor(3);
        ImGui::SetItemTooltip(open ? tr("Sayfa şeridini gizle") : tr("Sayfa şeridini göster"));
        const ImVec2 min = ImGui::GetItemRectMin();
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        ToolboxUI::drawIcon(drawList, Icon::Layers, ImVec2(min.x + 6.0f, min.y + ToolboxUI::BUTTON_PADDING),
                            ImVec2(min.x + 6.0f + ICON, min.y + ToolboxUI::BUTTON_PADDING + ICON),
                            Kui::SircaTheme::u32(palette.iconTint));
        drawList->AddText(ImVec2(min.x + 12.0f + ICON, textY + (min.y - buttonY)), Kui::SircaTheme::u32(palette.text), pagesLabel);
    }
    }   // sunum

    // Yakınlaştırma: logaritmik kaydırıcı + yüzde
    char percent[16];
    std::snprintf(percent, sizeof(percent), tr("%%%.0f"), state->viewport.zoomLevel * 100.0f);
    const float percentWidth = ImGui::CalcTextSize("%3200").x;
    place(percentWidth, textY);
    ImGui::TextColored(palette.textMuted, "%s", percent);
    const float sliderWidth = std::clamp(width * 0.14f, 70.0f, 150.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4.0f, 2.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_GrabRounding, 8.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, 12.0f);
    const float sliderHeight = ImGui::GetFrameHeight();
    place(sliderWidth, rowCenter - sliderHeight * 0.5f);
    ImGui::SetNextItemWidth(sliderWidth);
    float zoom = state->viewport.zoomLevel;
    if (ImGui::SliderFloat("##yakinlastirma", &zoom, MIN_ZOOM, MAX_ZOOM, "", ImGuiSliderFlags_Logarithmic)) {
        state->viewport.zoomLevel = std::clamp(zoom, MIN_ZOOM, MAX_ZOOM);
    }
    ImGui::SetItemTooltip(tr("Yakınlaştırma (çift tık tuvalde: sığdır)"));
    ImGui::PopStyleVar(3);
    const float rightBlock = x;
    ImGui::PopStyleVar();

    // Sol: sayfa adı, görünen boyut, araç ipucu (sığdığı kadar)
    const Kdata::PageData& page = pages.pages[pages.activeIndex];
    char info[160];
    if (state->project.projectWidth > 0 && state->project.projectHeight > 0) {
        const int shownWidth = static_cast<int>(std::lround(state->project.projectWidth * state->crop.width()));
        const int shownHeight = static_cast<int>(std::lround(state->project.projectHeight * state->crop.height()));
        std::snprintf(info, sizeof(info), "%d × %d%s", shownWidth, shownHeight, state->crop.isCropped() ? tr("  ·  kırpıldı") : "");
    } else {
        info[0] = '\0';
    }
    float leftX = 12.0f;
    const auto leftText = [&](const char* text, const ImVec4& color) {
        const float textWidth = ImGui::CalcTextSize(text).x;
        if (leftX + textWidth > rightBlock - 12.0f) return false;
        ImGui::SetCursorPos(ImVec2(leftX, textY));
        ImGui::TextColored(color, "%s", text);
        leftX += textWidth + 14.0f;
        return true;
    };
    const Kdata::DocumentTabsData& documents = state->documents;
    const bool showMessage = !documents.message.empty() && ImGui::GetTime() < documents.messageUntil;
    const std::string& title = pages.presentation ? page.name : state->project.name;
    if (leftText(title.c_str(), palette.accent) && leftText(info, palette.textMuted)) {
        if (showMessage) {
            // Sığmayan ileti kısaltılır (hiç görünmemesindense); tamamı ipucunda.
            const float room = rightBlock - 12.0f - leftX;
            std::string shown = documents.message;
            const bool cut = ImGui::CalcTextSize(shown.c_str()).x > room;
            while (cut && !shown.empty() && ImGui::CalcTextSize((shown + "…").c_str()).x > room) {
                do shown.pop_back();   // UTF-8 karakterini bölmeden
                while (!shown.empty() && (static_cast<unsigned char>(documents.message[shown.size()]) & 0xC0) == 0x80);
            }
            if (!shown.empty()) leftText((cut ? shown + "…" : shown).c_str(), documents.messageError ? palette.danger : palette.text);
            if (cut && !shown.empty()) ImGui::SetItemTooltip("%s", documents.message.c_str());
        }
        else if (state->selection.hasSelection()) leftText(tr("Seçim var: işlemler yalnız seçili alanda çalışır  ·  Esc: seçimi kaldır"), palette.textMuted);
        else if (state->layers.maskEditing) leftText(tr("Maske düzenleniyor: kırmızı yerler gizli  ·  Esc: bitir"), palette.textMuted);
        else leftText(CanvasPanel::hintFor(state->tools.activeCanvasTool), palette.textFaint);
    }
    Kui::SircaTheme::popFont();
}

// "Başka belgeye aktar": açık diğer belgeler; her biri için yeni sayfa / katman, kopya / bağlantılı.
void PageStrip::renderTransferMenu(Kdata::WorkspaceStateData* state, int pageIndex) {
    Kdata::DocumentTabsData& documents = state->documents;
    const bool any = std::any_of(documents.tabs.begin(), documents.tabs.end(),
                                 [state](const Kdata::DocumentTab& tab) { return tab.projectId != state->project.id; });
    if (!ImGui::BeginMenu(tr("Başka belgeye aktar"), any)) {
        if (!any) ImGui::SetItemTooltip(tr("Önce hedef belgeyi de açın (üst barda sekmesi olsun)."));
        return;
    }
    for (const Kdata::DocumentTab& tab : documents.tabs) {
        if (tab.projectId == state->project.id) continue;
        ImGui::PushID(tab.projectId);
        if (ImGui::BeginMenu(tab.name.c_str())) {
            const auto item = [&](const char* label, bool asLayer, bool linked, const char* tip) {
                if (ImGui::MenuItem(label)) documents.transfer = Kdata::TransferRequest{pageIndex, tab.projectId, asLayer, linked};
                ImGui::SetItemTooltip("%s", tip);
            };
            item(tr("Yeni sayfa olarak"), false, false, tr("Sayfanın şimdiki hali hedefe yeni sayfa olur."));
            item(tr("Yeni sayfa olarak (bağlantılı)"), false, true, tr("Bu sayfa kaydedildikçe hedefteki sayfa da yenilenir."));
            ImGui::Separator();
            item(tr("Katman olarak"), true, false, tr("Hedefin etkin sayfasına, ortalanmış ayrı bir katman olur."));
            item(tr("Katman olarak (bağlantılı)"), true, true, tr("Bu sayfa kaydedildikçe hedefteki katman da yenilenir (yeri korunur)."));
            ImGui::EndMenu();
        }
        ImGui::PopID();
    }
    ImGui::EndMenu();
}

void PageStrip::renderPopups(Kdata::WorkspaceStateData* state) {
    Kdata::PagesData& pages = state->pages;
    if (openRename) {
        ImGui::OpenPopup(tr("Sayfayı yeniden adlandır"));
        openRename = false;
    }
    if (openRemove) {
        ImGui::OpenPopup("Sayfa silinsin mi?");
        openRemove = false;
    }
    if (openHelp) {
        ImGui::OpenPopup(tr("Kısayollar"));
        openHelp = false;
    }

    if (openTransition) {
        ImGui::OpenPopup("Sayfa_Gecisi");
        openTransition = false;
    }
    // Şeridin üstünde durur (küçük resimler görünür kalsın), çalışma alanı penceresinden taşmaz.
    const ImGuiViewport* viewport = ImGui::GetWindowViewport();
    const float half = Kui::TransitionPicker::WIDTH * 0.5f + 8.0f;
    const float anchorX = std::clamp(transitionAnchor.x, viewport->Pos.x + half, std::max(viewport->Pos.x + half, viewport->Pos.x + viewport->Size.x - half));
    ImGui::SetNextWindowPos(ImVec2(anchorX, transitionAnchor.y - 10.0f), ImGuiCond_Always, ImVec2(0.5f, 1.0f));
    ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, 0.0f), ImVec2(FLT_MAX, std::max(200.0f, transitionAnchor.y - viewport->Pos.y - 20.0f)));
    ImGui::SetNextWindowSize(ImVec2(Kui::TransitionPicker::WIDTH, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 12.0f));
    if (ImGui::BeginPopup("Sayfa_Gecisi")) {
        const auto found = std::find_if(pages.pages.begin(), pages.pages.end(),
                                        [this](const Kdata::PageData& page) { return page.id == transitionPageId; });
        const bool escape = !ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Escape, false);
        if (found == pages.pages.end() || escape) {
            ImGui::CloseCurrentPopup();
        } else {
            const int index = static_cast<int>(found - pages.pages.begin());
            const bool tools = Kui::PresentationFeature::available();
            if (tools) transitionPicker.render(*state, index);
            // Eklentilerin sayfa arası öğeleri (SAYFA_ARASI)
            const std::vector<Kplugin::UiItem>& items = Kui::PluginUi::visible(Kplugin::UiPoint::BETWEEN_PAGES);
            if (index > 0 && !items.empty()) {
                if (tools) ImGui::Separator();
                for (const Kplugin::UiItem& item : items) {
                    const std::string label = item.displayName() + "##" + item.id;
                    if (ImGui::MenuItem(label.c_str())) {
                        Kui::PluginUi::call(item, item.procedure,
                                            {Kscript::ScriptArgument::ofPage(pages.pages[index - 1].id),
                                             Kscript::ScriptArgument::ofPage(pages.pages[index].id)});
                    }
                    ImGui::SetItemTooltip(tr("Eklenti"));
                }
            }
        }
        ImGui::EndPopup();
    } else {
        transitionPicker.close();
    }
    ImGui::PopStyleVar();

    if (ImGui::BeginPopup(tr("Sayfayı yeniden adlandır"))) {
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(240.0f);
        const bool entered = ImGui::InputText("##sayfa_adi", renameBuffer, sizeof(renameBuffer), ImGuiInputTextFlags_EnterReturnsTrue);
        if ((entered || ImGui::Button(tr("Tamam"))) && renameBuffer[0] != '\0') {
            pages.ask(Kdata::PageRequest::RENAME_PAGE, contextIndex, -1, renameBuffer);
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("Vazgeç"))) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    if (ImGui::BeginPopup("Sayfa silinsin mi?")) {
        if (pages.valid(contextIndex)) {
            ImGui::Text(tr("\"%s\" sayfası silinecek."), pages.pages[contextIndex].name.c_str());
            ImGui::TextDisabled(tr("Bu işlem geri alınamaz; kayıtta sayfanın dosyaları da silinir."));
            const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
            ImGui::PushStyleColor(ImGuiCol_Button, palette.danger);
            if (ImGui::Button(tr("Sil"))) {
                pages.ask(Kdata::PageRequest::REMOVE_PAGE, contextIndex);
                ImGui::CloseCurrentPopup();
            }
            ImGui::PopStyleColor();
            ImGui::SameLine();
        }
        if (ImGui::Button(tr("Vazgeç"))) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    if (ImGui::BeginPopup(tr("Kısayollar"))) {
        const char* const rows[][2] = {
            {"Ctrl+Z / Ctrl+Y", tr("Geri al / yinele")},
            {"Ctrl+S", tr("Kaydet")},
            {"Ctrl+Shift+S", tr("Farklı kaydet")},
            {"Ctrl+Shift+E", tr("Dışa aktar")},
            {"Ctrl+A / Ctrl+D", tr("Tümünü seç / seçimi kaldır")},
            {"Ctrl+C / X / V", tr("Kopyala / kes / yapıştır")},
            {"Ctrl+J / Ctrl+Shift+J", tr("Seçimi yeni katmana kopyala / kes")},
            {"Delete", tr("Seçili pikselleri / ayarı / katmanı sil")},
            {"Esc", tr("Seçimi kaldır / maske düzenlemeyi bitir")},
            {"Page Up / Page Down", tr("Önceki / sonraki sayfa")},
            {tr("Fare tekerleği"), tr("Yakınlaştır")},
            {tr("Orta tuş"), tr("Tuvali kaydır")},
            {tr("Çift tık (tuval)"), tr("Sığdır")},
            {"Esc", tr("Odak modundan / ızgaradan çık")},
        };
        ImGui::TextUnformatted(tr("Kısayollar"));
        ImGui::Separator();
        if (ImGui::BeginTable("kisayol_tablosu", 2, ImGuiTableFlags_SizingFixedFit)) {
            for (const auto& row : rows) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextDisabled("%s", row[0]);
                ImGui::TableSetColumnIndex(1);
                ImGui::TextUnformatted(row[1]);
            }
            ImGui::EndTable();
        }
        ImGui::EndPopup();
    }
}

void PageStrip::renderGrid(Kdata::WorkspaceStateData* state, const ImVec2& min, const ImVec2& max) {
    if (state == nullptr || !state->pages.gridView || !state->pages.presentation) return;
    Kdata::PagesData& pages = state->pages;
    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();

    ImGui::SetCursorPos(min);
    ToolboxUI::pushFloatingPanelStyle();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, palette.dockPanelBg);   // tuval arkada görünmesin
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18.0f, 16.0f));
    const ImVec2 size(std::max(max.x - min.x, 100.0f), std::max(max.y - min.y, 100.0f));
    if (ImGui::BeginChild("Sayfa_Izgarasi", size, ImGuiChildFlags_Borders, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoTitleBar)) {
        Kui::SircaTheme::pushFont(Kui::FontRole::TITLE);
        ImGui::TextUnformatted(tr("Tüm sayfalar"));
        Kui::SircaTheme::popFont();
        ImGui::Dummy(ImVec2(0.0f, 6.0f));

        constexpr float CELL_HEIGHT = 150.0f;
        constexpr float CELL_GAP = 18.0f;
        const float cellWidth = CELL_HEIGHT * 16.0f / 9.0f;
        const float available = ImGui::GetContentRegionAvail().x;
        const int columns = std::max(1, static_cast<int>((available + CELL_GAP) / (cellWidth + CELL_GAP)));
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImVec2 origin = ImGui::GetCursorPos();

        for (int i = 0; i < pages.count(); ++i) {
            const int column = i % columns;
            const int row = i / columns;
            const ImVec2 cell(origin.x + column * (cellWidth + CELL_GAP), origin.y + row * (CELL_HEIGHT + 30.0f + CELL_GAP));
            ImGui::SetCursorPos(cell);
            ImGui::PushID(pages.pages[i].id);
            ImGui::InvisibleButton("hucre", ImVec2(cellWidth, CELL_HEIGHT + 26.0f));
            const bool hovered = ImGui::IsItemHovered();
            if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
                if (i != pages.activeIndex) pages.ask(Kdata::PageRequest::SWITCH_TO, i);
                pages.gridView = false;
            }
            const ImVec2 cellMin = ImGui::GetItemRectMin();
            // Küçük resim hücreye oranıyla sığdırılır.
            const float aspect = aspectOf(pages.pages[i]);
            float thumbWidth = cellWidth;
            float thumbHeight = cellWidth / aspect;
            if (thumbHeight > CELL_HEIGHT) {
                thumbHeight = CELL_HEIGHT;
                thumbWidth = CELL_HEIGHT * aspect;
            }
            const ImVec2 thumbMin(cellMin.x + (cellWidth - thumbWidth) * 0.5f, cellMin.y + (CELL_HEIGHT - thumbHeight) * 0.5f);
            drawThumbnail(drawList, *state, i, thumbMin, ImVec2(thumbMin.x + thumbWidth, thumbMin.y + thumbHeight), hovered);
            const char* name = pages.pages[i].name.c_str();
            const float nameWidth = ImGui::CalcTextSize(name).x;
            drawList->PushClipRect(ImVec2(cellMin.x, cellMin.y + CELL_HEIGHT), ImVec2(cellMin.x + cellWidth, cellMin.y + CELL_HEIGHT + 26.0f), true);
            drawList->AddText(ImVec2(cellMin.x + std::max(0.0f, (cellWidth - nameWidth) * 0.5f), cellMin.y + CELL_HEIGHT + 6.0f),
                              Kui::SircaTheme::u32(i == pages.activeIndex ? palette.accent : palette.text), name);
            drawList->PopClipRect();
            ImGui::PopID();
        }
        const int rows = (pages.count() + columns - 1) / columns;
        ImGui::SetCursorPos(ImVec2(origin.x, origin.y + rows * (CELL_HEIGHT + 30.0f + CELL_GAP)));
        ImGui::Dummy(ImVec2(1.0f, 1.0f));
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
    ToolboxUI::popFloatingPanelStyle();
}
