#include "w_LeftPanel.h"
#include "Platform/Locale.h"
#include "Persistence/ProjectStore.h"
#include "Persistence/FileDialogs.h"
#include "Dialogs/DialogFrame.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <thread>
#include <utility>

#include "imgui.h"
#include "imgui_internal.h"
#include "w_RightPanel.h"
#include "w_TopPanel.h"

#include "Layers/ToolboxIconButton.h"
#include "Persistence/AppPaths.h"
#include "Persistence/KvlcmSerializer.h"
#include "Presentation/PresentationTemplate.h"
#include "Plugins/PluginManagerView.h"
#include "TextureUtility/TextureUtility.h"
#include "Theme/SircaTheme.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#endif

using Kcore::tr;

namespace {

constexpr float PANEL_MARGIN = 15.0f;
constexpr float FOOTER_SPACE = 22.0f;
constexpr float HERO_HEIGHT = 132.0f;
constexpr float MIN_TILE_WIDTH = 200.0f;
constexpr float TILE_GAP = 16.0f;
constexpr float TILE_CAPTION_HEIGHT = 46.0f;
constexpr float TILE_ROW_GAP = 20.0f;
constexpr float TOOLBAR_ROW_HEIGHT = 42.0f;      // dar pencerede araç satırı ikiye bölünür
constexpr std::size_t CARDS_PER_FRAME = 8;       // bir karede ekran kartına yüklenen küçük resim
constexpr float ACTION_STRIP_HEIGHT = 34.0f;
constexpr float ACTION_ICON_SIZE = 18.0f;
constexpr float STRIP_BUTTON_PADDING = 5.0f;
constexpr float TILE_ROUNDING = 6.0f;
constexpr float HOVER_SPEED = 14.0f;

using Kui::FontRole;
using Kui::SircaTheme;

const Kui::ThemePalette& pal() {
    return SircaTheme::palette();
}

ImU32 col(const ImVec4& color) {
    return SircaTheme::u32(color);
}

// Eylem seridi her temada koyu oldugu icin ikonlari beyaz kalir.
const ImVec4 STRIP_ICON = ImVec4(1.0f, 1.0f, 1.0f, 0.95f);


long long nowSeconds() {
    return static_cast<long long>(std::time(nullptr));
}

long long activityTime(const Kdata::ProjectData& project) {
    return std::max(project.lastOpenedAt, project.createdAt);
}

std::string formatRelativeTime(long long timestamp) {
    if (timestamp <= 0) {
        return tr("tarih yok");
    }

    const long long diff = std::max(0LL, nowSeconds() - timestamp);
    if (diff < 60) return tr("az önce");
    if (diff < 3600) return std::to_string(diff / 60) + tr(" dk önce");
    if (diff < 86400) return std::to_string(diff / 3600) + tr(" sa önce");
    if (diff < 2 * 86400) return tr("dün");
    if (diff < 7 * 86400) return std::to_string(diff / 86400) + tr(" gün önce");
    if (diff < 30 * 86400) return std::to_string(diff / (7 * 86400)) + tr(" hf önce");
    if (diff < 365 * 86400) return std::to_string(diff / (30 * 86400)) + tr(" ay önce");
    return std::to_string(diff / (365 * 86400)) + tr(" yıl önce");
}

std::string sizeLabel(const Kdata::ProjectData& project) {
    int width = project.projectWidth;
    int height = project.projectHeight;

    if (!project.imagePath.empty() && project.size.x > 0 && project.size.y > 0) {
        width = project.size.x;
        height = project.size.y;
    }

    return std::to_string(width) + "×" + std::to_string(height);
}

// Arama anahtarı: büyük/küçük harf ve Türkçe harf farkı gözetmez ("istanbul", "ISTANBUL" → "İstanbul").
std::string searchKey(const std::string& text) {
    const std::pair<const char*, char> FOLDS[] = {
        {"İ", 'i'}, {"ı", 'i'}, {"Ş", 's'}, {"ş", 's'}, {"Ğ", 'g'}, {"ğ", 'g'}, {"Ü", 'u'}, {"ü", 'u'},
        {"Ö", 'o'}, {"ö", 'o'}, {"Ç", 'c'}, {"ç", 'c'}, {"Â", 'a'}, {"â", 'a'}, {"Î", 'i'}, {"î", 'i'},
        {"Û", 'u'}, {"û", 'u'},
    };
    std::string key;
    key.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        const auto fold = std::find_if(std::begin(FOLDS), std::end(FOLDS), [&](const auto& entry) {
            return text.compare(i, 2, entry.first) == 0;   // hepsi UTF-8'de iki bayt
        });
        if (fold != std::end(FOLDS)) {
            key += fold->second;
            i += 2;
        } else {
            const unsigned char c = static_cast<unsigned char>(text[i++]);
            key += c < 0x80 ? static_cast<char>(std::tolower(c)) : static_cast<char>(c);
        }
    }
    return key;
}

// Ada göre sıralama Türkçe alfabeyle (c < ç, ı < i); sayılar değerine göre ("Proje 2" < "Proje 10").
bool nameBefore(const std::string& left, const std::string& right) {
#ifdef _WIN32
    const std::wstring a = Kui::FileDialogs::fromUtf8(left).wstring();
    const std::wstring b = Kui::FileDialogs::fromUtf8(right).wstring();
    const int order = CompareStringEx(L"tr-TR", LINGUISTIC_IGNORECASE | SORT_DIGITSASNUMBERS, a.c_str(),
                                      static_cast<int>(a.size()), b.c_str(), static_cast<int>(b.size()),
                                      nullptr, nullptr, 0);
    if (order != 0) return order == CSTR_LESS_THAN;
#endif
    return searchKey(left) < searchKey(right);
}

// Araç satırındaki öğeleri yüksekliklerinden bağımsız olarak aynı orta çizgiye yerleştirir.
void placeOnRow(float centerY, float height) {
    ImGui::SetCursorScreenPos(ImVec2(ImGui::GetCursorScreenPos().x, centerY - height * 0.5f));
    ImGui::GetCurrentWindow()->DC.CurrLineTextBaseOffset = 0.0f;
}

// Metin verilen genisligi asarsa sonunu "..." ile keser.
std::string ellipsize(const std::string& text, float maxWidth) {
    if (ImGui::CalcTextSize(text.c_str()).x <= maxWidth) {
        return text;
    }

    std::string result = text;
    while (!result.empty() && ImGui::CalcTextSize((result + "...").c_str()).x > maxWidth) {
        result.pop_back();
        // UTF-8 cok baytli karakterin ortasinda kalmamak icin devam baytlarini da at
        while (!result.empty() && (static_cast<unsigned char>(result.back()) & 0xC0) == 0x80) {
            result.pop_back();
        }
        if (!result.empty() && (static_cast<unsigned char>(result.back()) & 0xC0) == 0xC0) {
            result.pop_back();
        }
    }
    return result + "...";
}

// Thumbnail texture'lari dikey cevrilmis yuklenir (uv 0,1 -> 1,0).
// Gorsel projeleri en-boy oranini koruyarak kutuya sigdirilir, bos tuvaller kutuyu doldurur.
void drawThumbnail(ImDrawList* drawList, const Kdata::ProjectData& project, ImVec2 min, ImVec2 max, bool loading) {
    drawList->AddRectFilled(min, max, col(pal().thumbnailBg), 6.0f);

    if (project.textureID == 0) {
        if (loading) return;   // birazdan gelir; boş zemin yeter
        const char* label = tr("Görsel yok");
        const ImVec2 textSize = ImGui::CalcTextSize(label);
        drawList->AddText(
            ImVec2((min.x + max.x - textSize.x) * 0.5f, (min.y + max.y - textSize.y) * 0.5f),
            col(pal().textMuted),
            label
        );
        return;
    }

    const ImTextureID textureId = (ImTextureID)(intptr_t)project.textureID;

    if (project.imagePath.empty()) {
        drawList->AddImageRounded(textureId, min, max, ImVec2(0, 1), ImVec2(1, 0), IM_COL32_WHITE, 6.0f);
        return;
    }

    const float boxWidth = max.x - min.x;
    const float boxHeight = max.y - min.y;
    const float sourceWidth = project.size.x > 0 ? static_cast<float>(project.size.x) : boxWidth;
    const float sourceHeight = project.size.y > 0 ? static_cast<float>(project.size.y) : boxHeight;
    const float scale = std::min(boxWidth / sourceWidth, boxHeight / sourceHeight);
    const float drawWidth = sourceWidth * scale;
    const float drawHeight = sourceHeight * scale;
    const ImVec2 drawMin(min.x + (boxWidth - drawWidth) * 0.5f, min.y + (boxHeight - drawHeight) * 0.5f);

    drawList->AddImage(
        textureId,
        drawMin,
        ImVec2(drawMin.x + drawWidth, drawMin.y + drawHeight),
        ImVec2(0, 1),
        ImVec2(1, 0)
    );
}

// Solda ikon, yaninda yazi olan ikincil buton.
bool iconTextButton(const char* id, Icon icon, const char* label, const ImVec2& size) {
    const ImVec2 position = ImGui::GetCursorScreenPos();
    const std::string fullLabel = std::string("       ") + label + "##" + id;

    ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2(0.0f, 0.5f));
    const bool pressed = ImGui::Button(fullLabel.c_str(), size);
    ImGui::PopStyleVar();

    const float iconSize = 16.0f;
    const ImVec2 iconMin(position.x + 10.0f, position.y + (size.y - iconSize) * 0.5f);
    ToolboxUI::drawIcon(
        ImGui::GetWindowDrawList(),
        icon,
        iconMin,
        ImVec2(iconMin.x + iconSize, iconMin.y + iconSize),
        col(pal().iconTint)
    );
    return pressed;
}

bool accentButton(const char* label, const ImVec2& size) {
    ImGui::PushStyleColor(ImGuiCol_Button, pal().accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, pal().accentHover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, pal().accentActive);
    ImGui::PushStyleColor(ImGuiCol_Text, pal().onAccent);
    const bool pressed = ImGui::Button(label, size);
    ImGui::PopStyleColor(4);
    return pressed;
}

void centerNextPopup() {
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
}

} // namespace

// =====================================================================
// CIZIM
// =====================================================================

void LeftPanel::render(float displayWidth, float displayHeight) {
    (void)displayWidth;
    (void)displayHeight;

    ImGuiViewport* viewport = ImGui::GetMainViewport();
    const float top = TopPanel::getPanelHeight() + 12.0f;
    const float panelWidth = std::max(
        320.0f,
        viewport->Size.x - RightPanel::getPanelWidth() - PANEL_MARGIN * 3.0f
    );
    const float panelHeight = std::max(200.0f, viewport->Size.y - top - PANEL_MARGIN - FOOTER_SPACE);

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16.0f, 14.0f));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, pal().panelBg);

    ImGui::SetNextWindowViewport(viewport->ID);
    ImGui::SetNextWindowPos(ImVec2(viewport->Pos.x + PANEL_MARGIN, viewport->Pos.y + top), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(panelWidth, panelHeight), ImGuiCond_Always);

    const ImGuiWindowFlags flags =
        ImGuiWindowFlags_NoResize
        | ImGuiWindowFlags_NoCollapse
        | ImGuiWindowFlags_NoMove
        | ImGuiWindowFlags_NoTitleBar
        | ImGuiWindowFlags_NoDocking
        | ImGuiWindowFlags_NoScrollbar
        | ImGuiWindowFlags_NoScrollWithMouse;

    ImGui::Begin("##WelcomeLibrary", nullptr, flags);

    renderHero();
    renderLibraryNotice();
    ImGui::Dummy(ImVec2(0.0f, 14.0f));
    renderToolbar();
    ImGui::Dummy(ImVec2(0.0f, 8.0f));

    if (showPlugins) {
        Kui::PluginManagerView::instance().render(true);
    } else {
        ImGui::BeginChild("##LibraryGrid", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
        renderGrid();
        ImGui::EndChild();
    }

    renderPopups();

    ImGui::End();
    ImGui::PopStyleColor(1);
    ImGui::PopStyleVar(3);
}

void LeftPanel::renderHero() {
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec2 heroMin = ImGui::GetCursorScreenPos();
    const float heroWidth = ImGui::GetContentRegionAvail().x;
    const ImVec2 heroMax(heroMin.x + heroWidth, heroMin.y + HERO_HEIGHT);

    drawList->AddRectFilled(heroMin, heroMax, col(pal().surface), 10.0f);
    drawList->AddRect(heroMin, heroMax, col(pal().border), 10.0f);

    const Kdata::ProjectData* recent = findMostRecent();
    const float inner = 14.0f;

    if (recent == nullptr) {
        ImGui::SetCursorScreenPos(ImVec2(heroMin.x + 20.0f, heroMin.y + 18.0f));
        SircaTheme::pushFont(FontRole::TITLE);
        ImGui::TextUnformatted(tr("Hoş geldin"));
        SircaTheme::popFont();

        ImGui::SetCursorScreenPos(ImVec2(heroMin.x + 20.0f, ImGui::GetCursorScreenPos().y + 2.0f));
        ImGui::TextColored(
            pal().textMuted,
            tr("İlk projeni başlatmak için bu pencereye bir görsel bırak ya da boş bir tuval seç.")
        );

        ImGui::SetCursorScreenPos(ImVec2(heroMin.x + 20.0f, heroMax.y - inner - 30.0f));
        if (iconTextButton("HeroQuickOpen", Icon::Open, tr("Görsel aç   Ctrl+O"), ImVec2(180.0f, 30.0f)) && onQuickOpenRequested) {
            onQuickOpenRequested();
        }
    } else {
        const float thumbHeight = HERO_HEIGHT - inner * 2.0f;
        const float thumbWidth = thumbHeight * 16.0f / 9.0f;
        const ImVec2 thumbMin(heroMin.x + inner, heroMin.y + inner);
        // Dar pencerede resim yerini düğmelere bırakır.
        constexpr float THUMBNAIL_MIN_HERO = 570.0f;
        const bool showThumb = heroWidth >= THUMBNAIL_MIN_HERO;
        if (showThumb) drawThumbnail(drawList, *recent, thumbMin, ImVec2(thumbMin.x + thumbWidth, thumbMin.y + thumbHeight),
                      pendingCards.contains(recent->id));

        const float textX = showThumb ? thumbMin.x + thumbWidth + 18.0f : heroMin.x + 20.0f;
        const float textWidth = heroMax.x - textX - inner;

        ImGui::SetCursorScreenPos(ImVec2(textX, heroMin.y + 16.0f));
        SircaTheme::pushFont(FontRole::SMALL);
        ImGui::TextColored(pal().textMuted, tr("Kaldığın yerden devam et"));
        SircaTheme::popFont();

        ImGui::SetCursorScreenPos(ImVec2(textX, ImGui::GetCursorScreenPos().y + 2.0f));
        SircaTheme::pushFont(FontRole::TITLE);
        ImGui::TextUnformatted(ellipsize(recent->name, textWidth).c_str());
        SircaTheme::popFont();

        ImGui::SetCursorScreenPos(ImVec2(textX, ImGui::GetCursorScreenPos().y + 2.0f));
        const std::string meta = sizeLabel(*recent) + "  ·  " + formatRelativeTime(activityTime(*recent));
        SircaTheme::pushFont(FontRole::SMALL);
        ImGui::TextColored(pal().textMuted, "%s", meta.c_str());
        SircaTheme::popFont();

        ImGui::SetCursorScreenPos(ImVec2(textX, heroMax.y - inner - 30.0f));
        const int recentId = recent->id;
        // Kart seçiliyken Enter seçili kartı açar.
        if (accentButton(selectedId < 0 ? tr("Aç   (Enter)##HeroOpen") : tr("Aç##HeroOpen"), ImVec2(130.0f, 30.0f))) {
            requestOpen(recentId);
        }
        ImGui::SameLine(0.0f, 10.0f);
        if (iconTextButton("HeroQuickOpen", Icon::Open, tr("Görsel aç   Ctrl+O"), ImVec2(180.0f, 30.0f)) && onQuickOpenRequested) {
            onQuickOpenRequested();
        }
    }

    ImGui::SetCursorScreenPos(ImVec2(heroMin.x, heroMax.y));
    ImGui::Dummy(ImVec2(heroWidth, 0.0f));
}

// Başlık yerine tıklanabilir sekmeler: seçili olan başlık renginde, diğeri soluk.
bool LeftPanel::renderSectionTabs() {
    bool changed = false;
    const auto tab = [&](const char* label, bool active, const char* id) {
        SircaTheme::pushFont(FontRole::TITLE);
        const ImVec2 size = ImGui::CalcTextSize(label);
        const ImVec2 position = ImGui::GetCursorScreenPos();
        const bool pressed = ImGui::InvisibleButton(id, size);
        const bool hovered = ImGui::IsItemHovered();
        ImGui::GetWindowDrawList()->AddText(position, col(active ? pal().text : hovered ? pal().textMuted : pal().textFaint), label);
        if (active) {
            ImGui::GetWindowDrawList()->AddLine(ImVec2(position.x, position.y + size.y + 3.0f),
                                                ImVec2(position.x + size.x, position.y + size.y + 3.0f), col(pal().accent), 2.0f);
        }
        if (hovered && !active) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        SircaTheme::popFont();
        return pressed && !active;
    };
    if (tab(showTrash ? tr("Çöp kutusu") : tr("Kütüphane"), !showPlugins, "##TabLibrary")) {
        showPlugins = false;
        changed = true;
    }
    ImGui::SameLine(0.0f, 18.0f);
    if (tab(tr("Eklentiler"), showPlugins, "##TabPlugins")) {
        showPlugins = true;
        changed = true;
    }
    return changed;
}

void LeftPanel::renderToolbar() {
    const int libraryCount = static_cast<int>(projectStack.size()) - trashCount();

    const float rowTop = ImGui::GetCursorScreenPos().y;
    renderSectionTabs();
    float rowCenter = rowTop + SircaTheme::fontSize(FontRole::TITLE) * 0.5f + 1.0f;
    ImGui::SameLine(0.0f, 12.0f);
    if (showPlugins) {
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 5.0f);
        Kui::PluginManagerView& plugins = Kui::PluginManagerView::instance();
        ImGui::TextColored(pal().textMuted, tr("%d eklenti"), plugins.pluginCount());
        ImGui::SameLine(0.0f, 24.0f);
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() - 7.0f);
        plugins.renderActions();
        return;
    }
    // Dar pencerede (ör. %150 ölçekli 1920×1080 ekran) proje sayısı yerini arama kutusuna bırakır.
    constexpr float COUNT_MIN_WIDTH = 840.0f;
    const bool showCount = showTrash || ImGui::GetWindowWidth() >= COUNT_MIN_WIDTH;
    if (showCount) {
        placeOnRow(rowCenter, ImGui::GetTextLineHeight());
        ImGui::TextColored(pal().textMuted, tr("%d proje"), showTrash ? trashCount() : libraryCount);
    }
    if (!showTrash) {
        if (showCount) ImGui::SameLine(0.0f, 16.0f);
        renderFilter(rowCenter);
    }

    // Sag tarafa yaslanan kontroller
    const float sortWidth = 140.0f;
    const float iconButtonWidth = ACTION_ICON_SIZE + ImGui::GetStyle().FramePadding.x * 2.0f;
    const float spacing = 8.0f;

    ImGui::SameLine();
    float available = ImGui::GetContentRegionAvail().x;
    // Arama kutusu kalan alana göre daralır (süzgeç düğmeleriyle dar pencerede taşmasın).
    const float fixedWidth = sortWidth + iconButtonWidth * 2.0f + spacing * 3.0f;
    if (available < fixedWidth + 102.0f) {
        ImGui::SetCursorScreenPos(ImVec2(ImGui::GetWindowPos().x + ImGui::GetStyle().WindowPadding.x, rowTop + TOOLBAR_ROW_HEIGHT));
        rowCenter += TOOLBAR_ROW_HEIGHT;
        available = ImGui::GetContentRegionAvail().x;
    }
    const float searchWidth = std::clamp(available - fixedWidth - 12.0f, 90.0f, 220.0f);
    const float controlsWidth = searchWidth + fixedWidth;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, available - controlsWidth));
    const float iconButtonHeight = ACTION_ICON_SIZE + ImGui::GetStyle().FramePadding.y * 2.0f;

    placeOnRow(rowCenter, ImGui::GetFrameHeight());
    ImGui::SetNextItemWidth(searchWidth);
    ImGui::InputTextWithHint("##LibrarySearch", tr("Projelerde ara"), searchBuffer, IM_ARRAYSIZE(searchBuffer));

    ImGui::SameLine(0.0f, spacing);
    placeOnRow(rowCenter, ImGui::GetFrameHeight());
    ImGui::SetNextItemWidth(sortWidth);
    int sortIndex = static_cast<int>(sortMode);
    const char* const SORT_LABELS[] = { tr("Son açılan"), tr("Oluşturma tarihi"), tr("Ad") };
    if (ImGui::Combo("##LibrarySort", &sortIndex, SORT_LABELS, IM_ARRAYSIZE(SORT_LABELS))) {
        sortMode = static_cast<SortMode>(sortIndex);
    }

    ImGui::SameLine(0.0f, spacing);
    placeOnRow(rowCenter, iconButtonHeight);
    if (ToolboxUI::iconButton("##FavFilter", Icon::Star, ImVec2(ACTION_ICON_SIZE, ACTION_ICON_SIZE),
                              showFavoritesOnly ? pal().accent : pal().iconTint)) {
        showFavoritesOnly = !showFavoritesOnly;
    }
    ImGui::SetItemTooltip(showFavoritesOnly ? tr("Tüm projeleri göster") : tr("Yalnızca favoriler"));

    ImGui::SameLine(0.0f, spacing);
    placeOnRow(rowCenter, iconButtonHeight);
    if (ToolboxUI::iconButton("##TrashToggle", Icon::Delete, ImVec2(ACTION_ICON_SIZE, ACTION_ICON_SIZE),
                              showTrash ? pal().accent : pal().iconTint)) {
        showTrash = !showTrash;
    }
    ImGui::SetItemTooltip(showTrash ? tr("Kütüphaneye dön") : tr("Çöp kutusu (%d)"), trashCount());

    if (!showTrash) return;
    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    if (trashCount() > 0) {
        if (iconTextButton("EmptyTrash", Icon::Delete, tr("Çöp kutusunu boşalt"), ImVec2(190.0f, 28.0f))) {
            deleteRequested = true;
            deleteTargetId = -1;
        }
        ImGui::SameLine(0.0f, 12.0f);
    }
    renderFindButton();
    if (trashCount() > 0) {
        ImGui::TextColored(pal().textMuted, tr("Kalıcı silme yalnızca kütüphaneden kaldırır; diskteki dosyalara dokunulmaz."));
    }
}

void LeftPanel::renderFindButton() {
    if (iconTextButton("FindProjects", Icon::Recently, tr("Listede olmayanları bul"), ImVec2(220.0f, 28.0f)) && onFindProjects) {
        onFindProjects();
    }
    ImGui::SetItemTooltip("%s", tr("Bilgisayarda duran ama kütüphanede görünmeyen projeler"));
}

void LeftPanel::renderGrid() {
    const std::vector<int> indices = visibleProjectIndices();
    const bool presentations = !showTrash && libraryFilter == LibraryFilter::PRESENTATIONS;
    if (presentations) {
        renderTemplates();
        ImGui::Dummy(ImVec2(0.0f, 6.0f));
        SircaTheme::pushFont(FontRole::MEDIUM);
        ImGui::TextColored(pal().textMuted, tr("Sunumlarım"));
        SircaTheme::popFont();
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
    }

    gridOrder.clear();
    for (const int index : indices) gridOrder.push_back(projectStack[index].id);
    if (std::find(gridOrder.begin(), gridOrder.end(), selectedId) == gridOrder.end()) selectedId = -1;

    if (indices.empty()) {
        const char* message = showTrash
            ? tr("Çöp kutusu boş.")
            : (searchBuffer[0] != '\0' || showFavoritesOnly)
                ? tr("Filtreyle eşleşen proje yok.")
                : presentations ? tr("Henüz sunum yok. Yukarıdaki şablonlardan biriyle başlayabilirsin.")
                : libraryFilter == LibraryFilter::IMAGES ? tr("Henüz görsel çalışma yok.")
                : tr("Kütüphane boş. Sağdaki alandan ilk projeni oluştur.");
        ImGui::Dummy(ImVec2(0.0f, 24.0f));
        ImGui::TextColored(pal().textMuted, "%s", message);
        if (!showTrash && projectStack.empty()) {
            ImGui::Dummy(ImVec2(0.0f, 6.0f));
            renderFindButton();
        }
        return;
    }

    const float available = ImGui::GetContentRegionAvail().x;
    const int columns = std::max(1, static_cast<int>((available + TILE_GAP) / (MIN_TILE_WIDTH + TILE_GAP)));
    const float tileWidth = (available - TILE_GAP * static_cast<float>(columns - 1)) / static_cast<float>(columns);
    const float tileHeight = tileWidth * 9.0f / 16.0f;

    // Yalnızca görünen satırlar çizilir; yer ise tüm satırlar için ayrılır (kaydırma çubuğu doğru kalır).
    gridColumns = columns;
    const float rowHeight = tileHeight + TILE_CAPTION_HEIGHT;
    const float pitch = rowHeight + TILE_ROW_GAP;
    const int rows = (static_cast<int>(indices.size()) + columns - 1) / columns;
    const ImVec2 origin = ImGui::GetCursorScreenPos();

    if (scrollToSelected) {
        scrollToSelected = false;
        const auto found = std::find(gridOrder.begin(), gridOrder.end(), selectedId);
        if (found != gridOrder.end()) {
            const int row = static_cast<int>(found - gridOrder.begin()) / columns;
            const float top = origin.y - ImGui::GetWindowPos().y + ImGui::GetScrollY() + pitch * static_cast<float>(row);
            const float view = ImGui::GetWindowHeight();
            if (top < ImGui::GetScrollY()) ImGui::SetScrollY(row == 0 ? 0.0f : top - 4.0f);
            else if (top + rowHeight > ImGui::GetScrollY() + view) ImGui::SetScrollY(top + rowHeight - view + 4.0f);
        }
    }

    for (int row = 0; row < rows; ++row) {
        const float rowY = origin.y + pitch * static_cast<float>(row);
        if (!ImGui::IsRectVisible(ImVec2(origin.x, rowY), ImVec2(origin.x + available, rowY + rowHeight))) continue;
        for (int column = 0; column < columns; ++column) {
            const std::size_t k = static_cast<std::size_t>(row) * columns + column;
            if (k >= indices.size()) break;
            ImGui::SetCursorScreenPos(ImVec2(origin.x + (tileWidth + TILE_GAP) * static_cast<float>(column), rowY));
            renderTile(projectStack[indices[k]], tileWidth, tileHeight);
        }
    }
    ImGui::SetCursorScreenPos(origin);
    ImGui::Dummy(ImVec2(available, pitch * static_cast<float>(rows) - TILE_ROW_GAP));
}

void LeftPanel::renderTile(Kdata::ProjectData& project, float tileWidth, float tileHeight) {
    ImGui::PushID(project.id);
    ImGui::BeginGroup();

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec2 tileMin = ImGui::GetCursorScreenPos();
    const ImVec2 tileMax(tileMin.x + tileWidth, tileMin.y + tileHeight);

    // Hover animasyonu: kenar, gölge, alt gradyan ve şerit birlikte belirir.
    // AllowWhenBlockedByActiveItem: fare basılıyken (kart ya da şerit butonu aktifken)
    // pencere "hover değil" sayılıyordu; kart sönüyor, şerit o karede hiç
    // çizilmediği için butonun tıklaması bırakınca kayboluyordu.
    const bool hovered = ImGui::IsMouseHoveringRect(tileMin, tileMax) &&
                         ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
    float& hoverAmount = tileHover[project.id];
    const float hoverTarget = hovered ? 1.0f : 0.0f;
    hoverAmount += (hoverTarget - hoverAmount) * std::min(1.0f, ImGui::GetIO().DeltaTime * HOVER_SPEED);
    if (std::fabs(hoverAmount - hoverTarget) < 0.01f) hoverAmount = hoverTarget;
    const bool showStrip = hovered && hoverAmount > 0.3f;

    // Tıklama alanları çakışmaz: şerit görünürken kart yalnızca şeridin üstünde
    // tıklanır, şerit alanı yalnızca butonlarındır (üst üste binen butonlara
    // tıklamak eskiden kartı açıyor ya da hiç yanıt vermiyordu).
    const float hitHeight = showStrip ? tileHeight - ACTION_STRIP_HEIGHT : tileHeight;
    const bool tileClicked = ImGui::InvisibleButton("##Tile", ImVec2(tileWidth, hitHeight));

    // Sağ tık (kart ya da yazısı) ve menü tuşu aynı menüyü açar.
    if (ImGui::IsWindowHovered() && ImGui::IsMouseReleased(ImGuiMouseButton_Right) &&
        ImGui::IsMouseHoveringRect(tileMin, ImVec2(tileMax.x, tileMax.y + TILE_CAPTION_HEIGHT))) {
        selectedId = project.id;
        ImGui::OpenPopup("##TileMenu");
    } else if (contextMenuId == project.id) {
        contextMenuId = -1;
        ImGui::OpenPopup("##TileMenu");
        ImGui::SetNextWindowPos(ImVec2(tileMin.x + tileWidth * 0.5f, tileMin.y + tileHeight * 0.5f));
    }
    renderTileMenu(project);

    // Kart hafifçe kalkar: alt gölge
    if (hoverAmount > 0.0f) {
        for (int layer = 0; layer < 3; ++layer) {
            const float spread = 2.0f + layer * 3.0f;
            drawList->AddRectFilled(ImVec2(tileMin.x - spread * 0.5f, tileMin.y + spread),
                                    ImVec2(tileMax.x + spread * 0.5f, tileMax.y + spread),
                                    IM_COL32(0, 0, 0, static_cast<int>(28.0f * hoverAmount)), TILE_ROUNDING + spread);
        }
    }

    drawThumbnail(drawList, project, tileMin, tileMax, pendingCards.contains(project.id));

    // Sunum rozeti: sol üstte sayfa simgesi ve sayfa sayısı.
    if (project.isPresentation) {
        char pages[16];
        std::snprintf(pages, sizeof(pages), "%d", project.pageCount);
        SircaTheme::pushFont(FontRole::SMALL);
        const ImVec2 textSize = ImGui::CalcTextSize(pages);
        const ImVec2 badgeMin(tileMin.x + 8.0f, tileMin.y + 8.0f);
        const ImVec2 badgeMax(badgeMin.x + 26.0f + textSize.x, badgeMin.y + 20.0f);
        drawList->AddRectFilled(badgeMin, badgeMax, IM_COL32(0, 0, 0, 150), 10.0f);
        ToolboxUI::drawIcon(drawList, Icon::Layers, ImVec2(badgeMin.x + 5.0f, badgeMin.y + 3.0f),
                            ImVec2(badgeMin.x + 19.0f, badgeMin.y + 17.0f), IM_COL32(255, 255, 255, 230));
        drawList->AddText(ImVec2(badgeMin.x + 21.0f, badgeMin.y + (20.0f - textSize.y) * 0.5f), IM_COL32(255, 255, 255, 230), pages);
        SircaTheme::popFont();
    }

    if (project.isFavorite && hoverAmount < 0.5f) {
        ToolboxUI::drawIcon(drawList, Icon::Star,
                            ImVec2(tileMax.x - 26.0f, tileMin.y + 8.0f), ImVec2(tileMax.x - 8.0f, tileMin.y + 26.0f),
                            col(SircaTheme::withAlpha(pal().accent, 1.0f - hoverAmount * 2.0f)));
    }

    bool actionClicked = false;

    if (hoverAmount > 0.0f) {
        // Alt kısım kararır (şerit okunur), üstte ince vurgu kenarı
        const float gradientTop = tileMax.y - ACTION_STRIP_HEIGHT * 1.9f;
        const float solidTop = tileMax.y - TILE_ROUNDING;
        const ImU32 clear = IM_COL32(0, 0, 0, 0);
        const ImU32 dark = IM_COL32(0, 0, 0, static_cast<int>(175.0f * hoverAmount));
        drawList->AddRectFilledMultiColor(ImVec2(tileMin.x, gradientTop), ImVec2(tileMax.x, solidTop),
                                          clear, clear, dark, dark);
        drawList->AddRectFilled(ImVec2(tileMin.x, solidTop), tileMax, dark, TILE_ROUNDING, ImDrawFlags_RoundCornersBottom);
        drawList->AddRect(ImVec2(tileMin.x - 1.0f, tileMin.y - 1.0f), ImVec2(tileMax.x + 1.0f, tileMax.y + 1.0f),
                          col(SircaTheme::withAlpha(pal().accent, hoverAmount)), TILE_ROUNDING + 1.0f, 0, 1.5f);
    }

    if (project.id == selectedId) {
        drawList->AddRect(ImVec2(tileMin.x + 1.0f, tileMin.y + 1.0f), ImVec2(tileMax.x - 1.0f, tileMax.y - 1.0f),
                          col(pal().accent), TILE_ROUNDING, 0, 3.0f);
    }

    if (showStrip) {
        const float stripAlpha = std::clamp((hoverAmount - 0.3f) / 0.7f, 0.0f, 1.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_Alpha, stripAlpha);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(1.0f, 1.0f, 1.0f, 0.20f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(1.0f, 1.0f, 1.0f, 0.32f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(STRIP_BUTTON_PADDING, STRIP_BUTTON_PADDING));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, ACTION_ICON_SIZE * 0.5f + STRIP_BUTTON_PADDING);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);

        const ImVec2 iconSize(ACTION_ICON_SIZE, ACTION_ICON_SIZE);
        const float buttonSide = ACTION_ICON_SIZE + STRIP_BUTTON_PADDING * 2.0f;
        const float stripY = tileMax.y - ACTION_STRIP_HEIGHT + (ACTION_STRIP_HEIGHT - buttonSide) * 0.5f;
        ImGui::SetCursorScreenPos(ImVec2(tileMin.x + 6.0f, stripY));

        if (!showTrash) {
            if (ToolboxUI::iconButton("##Fav", Icon::Star, iconSize, project.isFavorite ? pal().accent : STRIP_ICON)) {
                toggleFavorite(project.id);
                actionClicked = true;
            }
            ImGui::SetItemTooltip(project.isFavorite ? tr("Favorilerden çıkar") : tr("Favorilere ekle"));

            ImGui::SameLine(0.0f, 2.0f);
            if (ToolboxUI::iconButton("##Rename", Icon::Rename, iconSize, STRIP_ICON)) {
                beginRename(project);
                actionClicked = true;
            }
            ImGui::SetItemTooltip(tr("Yeniden adlandır"));

            ImGui::SameLine(0.0f, 2.0f);
            if (ToolboxUI::iconButton("##Reveal", Icon::Folder, iconSize, STRIP_ICON)) {
                showInExplorer(project);
                actionClicked = true;
            }
            ImGui::SetItemTooltip(tr("Klasörde göster"));

            ImGui::SameLine(0.0f, 2.0f);
            if (ToolboxUI::iconButton("##Trash", Icon::Delete, iconSize, STRIP_ICON)) {
                moveToTrash(project.id);
                actionClicked = true;
            }
            ImGui::SetItemTooltip(tr("Çöp kutusuna taşı"));
        } else {
            if (ToolboxUI::iconButton("##Restore", Icon::Undo, iconSize, STRIP_ICON)) {
                restoreFromTrash(project.id);
                actionClicked = true;
            }
            ImGui::SetItemTooltip(tr("Geri yükle"));

            ImGui::SameLine(0.0f, 2.0f);
            if (ToolboxUI::iconButton("##DeleteForever", Icon::Delete, iconSize, pal().danger)) {
                askDelete(project.id);
                actionClicked = true;
            }
            ImGui::SetItemTooltip(tr("Kalıcı olarak sil"));
        }

        ImGui::PopStyleVar(3);
        ImGui::PopStyleColor(3);

        if (!showTrash) {
            const ImVec2 openSize(60.0f, buttonSide);
            ImGui::SetCursorScreenPos(ImVec2(tileMax.x - openSize.x - 8.0f, stripY));
            ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, buttonSide * 0.5f);
            if (accentButton(tr("Aç##TileOpen"), openSize)) {
                requestOpen(project.id);
                actionClicked = true;
            }
            ImGui::PopStyleVar();
        }
        ImGui::PopStyleVar();   // Alpha
    }

    // Bu karede silinen/geri yuklenen proje uzerinde islem yapilmaz.
    if (tileClicked && !actionClicked && !showTrash) {
        requestOpen(project.id);
    }

    // --- Baslik ve meta bilgisi ---
    ImGui::SetCursorScreenPos(ImVec2(tileMin.x, tileMax.y + 6.0f));
    SircaTheme::pushFont(FontRole::MEDIUM);
    ImGui::TextUnformatted(ellipsize(project.name, tileWidth).c_str());
    SircaTheme::popFont();

    const std::string meta = showTrash
        ? sizeLabel(project) + tr("  ·  silindi ") + formatRelativeTime(project.trashedAt)
        : (project.isPresentation ? std::to_string(project.pageCount) + tr(" sayfa  ·  ") : sizeLabel(project) + "  ·  ") +
              formatRelativeTime(activityTime(project));
    SircaTheme::pushFont(FontRole::SMALL);
    ImGui::TextColored(pal().textMuted, "%s", ellipsize(meta, tileWidth).c_str());
    SircaTheme::popFont();

    ImGui::SetCursorScreenPos(ImVec2(tileMin.x, tileMax.y + TILE_CAPTION_HEIGHT));
    ImGui::Dummy(ImVec2(tileWidth, 0.0f));

    ImGui::EndGroup();
    ImGui::PopID();
}

void LeftPanel::renderTileMenu(Kdata::ProjectData& project) {
    if (!ImGui::BeginPopup("##TileMenu")) return;
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::CloseCurrentPopup();
    if (showTrash) {
        if (ImGui::MenuItem(tr("Geri yükle"))) restoreFromTrash(project.id);
        ImGui::Separator();
        if (ImGui::MenuItem(tr("Kalıcı olarak sil..."), "Delete")) askDelete(project.id);
    } else {
        if (ImGui::MenuItem(tr("Aç"), "Enter")) requestOpen(project.id);
        if (ImGui::MenuItem(project.isFavorite ? tr("Favorilerden çıkar") : tr("Favorilere ekle"))) toggleFavorite(project.id);
        if (ImGui::MenuItem(tr("Yeniden adlandır..."), "F2")) beginRename(project);
        if (ImGui::MenuItem(tr("Klasörde göster"))) showInExplorer(project);
        ImGui::Separator();
        if (ImGui::MenuItem(tr("Çöp kutusuna taşı"), "Delete")) moveToTrash(project.id);
    }
    ImGui::EndPopup();
}

void LeftPanel::beginRename(const Kdata::ProjectData& project) {
    renameRequested = true;
    renameTargetId = project.id;
    std::snprintf(renameBuffer, sizeof(renameBuffer), "%s", project.name.c_str());
}

void LeftPanel::askDelete(int projectId) {
    deleteRequested = true;
    deleteTargetId = projectId;
}

// Çöpe taşınan kartın yerine gelen kart seçili kalır.
void LeftPanel::removeSelected() {
    if (showTrash) {
        askDelete(selectedId);
        return;
    }
    const int removed = selectedId;
    const auto found = std::find(gridOrder.begin(), gridOrder.end(), removed);
    selectedId = found == gridOrder.end() || gridOrder.size() < 2 ? -1
               : std::next(found) != gridOrder.end() ? *std::next(found) : *std::prev(found);
    moveToTrash(removed);
}

void LeftPanel::handleKeyboard() {
    const bool enter = ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false);
    if (showPlugins || gridOrder.empty()) {
        if (enter) openMostRecent();
        return;
    }

    const auto found = std::find(gridOrder.begin(), gridOrder.end(), selectedId);
    const int current = found == gridOrder.end() ? -1 : static_cast<int>(found - gridOrder.begin());
    int step = 0;
    if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) step = 1;
    else if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) step = -1;
    else if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) step = gridColumns;
    else if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) step = -gridColumns;
    if (step != 0) {
        const int last = static_cast<int>(gridOrder.size()) - 1;
        int target = current < 0 ? 0 : current + step;
        // Alt satır daha kısaysa son karta inilir; ilk ve son satırdan dışarı çıkılmaz.
        if (target > last) target = step > 1 && current / gridColumns < last / gridColumns ? last : current;
        if (target < 0) target = current;
        selectedId = gridOrder[target];
        scrollToSelected = true;
        return;
    }

    if (current < 0) {
        if (enter) openMostRecent();
        return;
    }
    Kdata::ProjectData* project = getProjectByID(selectedId);
    if (project == nullptr) return;
    if (enter && !showTrash) requestOpen(selectedId);
    else if (ImGui::IsKeyPressed(ImGuiKey_F2, false) && !showTrash) beginRename(*project);
    else if (ImGui::IsKeyPressed(ImGuiKey_Delete, false)) removeSelected();
    else if (ImGui::IsKeyPressed(ImGuiKey_Menu, false) || ImGui::IsKeyChordPressed(ImGuiMod_Shift | ImGuiKey_F10)) {
        contextMenuId = selectedId;
        scrollToSelected = true;
    } else if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) selectedId = -1;
}

void LeftPanel::renderPopups() {
    // Açılır pencereler Sırça çerçevesini kullanır (Ayarlar ve dosya pencereleriyle aynı imza).
    constexpr const char* RENAME_ID = "##RenameProject";
    constexpr const char* DELETE_ID = "##DeleteProject";

    // --- Yeniden adlandirma ---
    if (renameRequested) {
        Kui::DialogFrame::open(RENAME_ID);
        renameRequested = false;
    }

    if (Kui::DialogFrame::begin(RENAME_ID, ImGui::GetMainViewport()->ID, 420.0f)) {
        Kui::DialogFrame::header(Icon::Rename, tr("Yeniden adlandır"), tr("Proje kütüphanede bu adla görünür."));

        if (ImGui::IsWindowAppearing()) {
            ImGui::SetKeyboardFocusHere();
        }
        Kui::DialogFrame::fieldLabel(tr("Proje adı"));
        ImGui::SetNextItemWidth(-FLT_MIN);
        const bool submitted = ImGui::InputText("##RenameInput", renameBuffer, IM_ARRAYSIZE(renameBuffer),
                                                ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);

        bool cancelled = false;
        const bool saveClicked = Kui::DialogFrame::footer("", tr("Kaydet"), renameBuffer[0] != '\0', cancelled);

        if (submitted || saveClicked) {
            std::string newName = renameBuffer;
            newName.erase(0, newName.find_first_not_of(" \t"));
            newName.erase(newName.find_last_not_of(" \t") + 1);

            Kdata::ProjectData* project = getProjectByID(renameTargetId);
            if (project != nullptr && !newName.empty()) {
                project->name = newName;
                Kui::ProjectStore::saveLabel(*project);
                saveWorkspace();
            }
            ImGui::CloseCurrentPopup();
        } else if (cancelled) {
            ImGui::CloseCurrentPopup();
        }

        Kui::DialogFrame::end();
    }

    // --- Kalici silme onayi ---
    if (deleteRequested) {
        Kui::DialogFrame::open(DELETE_ID);
        deleteRequested = false;
    }

    if (Kui::DialogFrame::begin(DELETE_ID, ImGui::GetMainViewport()->ID, 460.0f)) {
        Kui::DialogFrame::header(Icon::Delete, tr("Kalıcı olarak sil"), tr("Kaynak görsel ve proje klasöründeki dosyalar silinmez."));

        ImGui::PushTextWrapPos(0.0f);
        if (deleteTargetId < 0) {
            ImGui::Text(tr("Çöp kutusundaki %d proje kütüphaneden tamamen kaldırılsın mı?"), trashCount());
        } else if (const Kdata::ProjectData* project = getProjectByID(deleteTargetId)) {
            ImGui::Text(tr("\"%s\" kütüphaneden tamamen kaldırılsın mı?"), project->name.c_str());
        }
        ImGui::PopTextWrapPos();

        bool cancelled = false;
        const bool confirmClicked = Kui::DialogFrame::footer("", tr("Sil"), true, cancelled, tr("Vazgeç"), true);

        if (confirmClicked) {
            if (deleteTargetId < 0) {
                emptyTrash();
            } else {
                deletePermanently(deleteTargetId);
            }
            ImGui::CloseCurrentPopup();
        } else if (cancelled) {
            ImGui::CloseCurrentPopup();
        }

        Kui::DialogFrame::end();
    }
}

// =====================================================================
// SORGULAR
// =====================================================================

const Kdata::ProjectData* LeftPanel::findMostRecent() const {
    const Kdata::ProjectData* best = nullptr;

    for (const auto& project : projectStack) {
        if (project.isTrashed) continue;
        if (best == nullptr || activityTime(project) > activityTime(*best)) {
            best = &project;
        }
    }
    return best;
}

std::vector<int> LeftPanel::visibleProjectIndices() const {
    const std::string query = searchKey(searchBuffer);
    std::vector<int> indices;

    for (std::size_t i = 0; i < projectStack.size(); ++i) {
        const auto& project = projectStack[i];
        if (project.isTrashed != showTrash) continue;
        if (!showTrash && showFavoritesOnly && !project.isFavorite) continue;
        if (!showTrash && libraryFilter == LibraryFilter::IMAGES && project.isPresentation) continue;
        if (!showTrash && libraryFilter == LibraryFilter::PRESENTATIONS && !project.isPresentation) continue;
        if (!query.empty() && searchKey(project.name).find(query) == std::string::npos) continue;
        indices.push_back(static_cast<int>(i));
    }

    const auto& stack = projectStack;
    const SortMode mode = showTrash ? SortMode::LAST_OPENED : sortMode;

    std::stable_sort(indices.begin(), indices.end(), [&stack, mode, this](int a, int b) {
        const auto& left = stack[a];
        const auto& right = stack[b];
        if (showTrash) return left.trashedAt > right.trashedAt;
        switch (mode) {
            case SortMode::CREATED: return left.createdAt > right.createdAt;
            case SortMode::NAME: return nameBefore(left.name, right.name);
            case SortMode::LAST_OPENED:
            default: return activityTime(left) > activityTime(right);
        }
    });

    return indices;
}

int LeftPanel::trashCount() const {
    return static_cast<int>(std::count_if(projectStack.begin(), projectStack.end(),
                                          [](const Kdata::ProjectData& p) { return p.isTrashed; }));
}

std::string LeftPanel::getNextUntitledName() const {
    return tr("İsimsiz proje ") + std::to_string(projectCounter);
}

// =====================================================================
// EYLEMLER
// =====================================================================

void LeftPanel::requestOpen(int projectId) {
    if (onProjectOpenRequested) {
        onProjectOpenRequested(projectId);
    }
}

bool LeftPanel::openMostRecent() {
    const Kdata::ProjectData* recent = findMostRecent();
    if (recent == nullptr) {
        return false;
    }
    requestOpen(recent->id);
    return true;
}

void LeftPanel::markProjectOpened(int projectId) {
    if (Kdata::ProjectData* project = getProjectByID(projectId)) {
        project->lastOpenedAt = nowSeconds();
        Kui::ProjectStore::saveLabel(*project);   // künyesi olmayan eski kayıtlar da adını alır
        saveWorkspace();
    }
}

void LeftPanel::toggleFavorite(int projectId) {
    if (Kdata::ProjectData* project = getProjectByID(projectId)) {
        project->isFavorite = !project->isFavorite;
        saveWorkspace();
    }
}

void LeftPanel::moveToTrash(int projectId) {
    if (Kdata::ProjectData* project = getProjectByID(projectId)) {
        project->isTrashed = true;
        project->trashedAt = nowSeconds();
        saveWorkspace();
        std::cout << "[Kivilcim UI] Proje cop kutusuna tasindi: " << projectId << std::endl;
    }
}

void LeftPanel::restoreFromTrash(int projectId) {
    if (Kdata::ProjectData* project = getProjectByID(projectId)) {
        project->isTrashed = false;
        project->trashedAt = 0;
        saveWorkspace();
    }
}

void LeftPanel::deletePermanently(int projectId) {
    const auto it = std::find_if(projectStack.begin(), projectStack.end(),
                                 [projectId](const Kdata::ProjectData& p) { return p.id == projectId; });
    if (it == projectStack.end()) {
        return;
    }

    Kui::ProjectStore::saveLabel(*it, true);   // dosyaları diskte kalır; açılışta yeniden önerilmez
    TextureUtility::deleteTexture(it->textureID);
    pendingCards.erase(projectId);
    projectStack.erase(it);
    saveWorkspace();
    std::cout << "[Kivilcim UI] Proje kutuphaneden kaldirildi: " << projectId << std::endl;
}

void LeftPanel::emptyTrash() {
    for (const auto& project : projectStack) {
        if (project.isTrashed) {
            Kui::ProjectStore::saveLabel(project, true);
            TextureUtility::deleteTexture(project.textureID);
        }
    }

    projectStack.erase(
        std::remove_if(projectStack.begin(), projectStack.end(),
                       [](const Kdata::ProjectData& p) { return p.isTrashed; }),
        projectStack.end()
    );
    saveWorkspace();
}

void LeftPanel::showInExplorer(const Kdata::ProjectData& project) const {
    // Yollar UTF-8 (Kui::FileDialogs); görsel varsa Gezgin'de seçili gösterilir, yoksa proje klasörü açılır.
    std::error_code error;
    if (!project.imagePath.empty() && std::filesystem::exists(Kui::FileDialogs::fromUtf8(project.imagePath), error)) {
        Kui::FileDialogs::revealInExplorer(project.imagePath);
    } else if (!project.kvlcmDir.empty() && std::filesystem::exists(Kui::FileDialogs::fromUtf8(project.kvlcmDir), error)) {
        Kui::FileDialogs::revealInExplorer(project.kvlcmDir);
    } else {
        std::cout << "[Kivilcim UI] Gosterilecek klasor bulunamadi: " << project.name << std::endl;
    }
}

// =====================================================================
// KALICILIK
// =====================================================================

int LeftPanel::reserveProjectId(const std::string& projectsFolder) {
    Kdata::ProjectData candidate(0, "", "");
    candidate.kvlcmDir = projectsFolder;
    std::error_code error;
    for (candidate.id = projectCounter; std::filesystem::exists(Kui::ProjectStore::projectFolder(candidate), error); ++candidate.id) {}
    projectCounter = candidate.id + 1;
    return candidate.id;
}

int LeftPanel::addProjectToStack(Kdata::ProjectData newProject) {
    if (newProject.id == 0) {
        newProject.id = reserveProjectId(newProject.kvlcmDir);
    }
    else if (newProject.id >= projectCounter) {
        projectCounter = newProject.id + 1;
    }

    if (newProject.name == "İsimsiz-1" || newProject.name.empty()) {
        newProject.name = tr("İsimsiz proje ") + std::to_string(newProject.id);
    }

    const int assignedId = newProject.id;
    projectStack.insert(projectStack.begin(), newProject);
    std::cout << "[Kivilcim UI] Proje eklendi: " << newProject.name << std::endl;
    return assignedId;
}

int LeftPanel::adoptProjects(const std::vector<Kui::FoundProject>& found) {
    int failed = 0;
    // Eskiden yeniye: en yeni kayıt yığının başına gelir.
    for (auto it = found.rbegin(); it != found.rend(); ++it) {
        Kdata::ProjectData project = it->project;
        const bool taken = std::any_of(projectStack.begin(), projectStack.end(),
                                       [&project](const Kdata::ProjectData& other) { return other.id == project.id; });
        if (taken) {
            const std::filesystem::path source = Kui::ProjectStore::projectFolder(project);
            project.id = reserveProjectId(project.kvlcmDir);
            std::error_code error;
            std::filesystem::rename(source, Kui::ProjectStore::projectFolder(project), error);
            if (error) {
                std::cerr << "[Kivilcim UI] Proje klasoru tasinamadi: " << error.message() << std::endl;
                ++failed;
                continue;
            }
        }
        if (project.imagePath.empty()) {
            project.textureID = TextureUtility::createSolidColor(project.bgColor[0], project.bgColor[1], project.bgColor[2]);
        }
        Kui::ProjectStore::saveLabel(project);
        pendingCards.insert(addProjectToStack(project));
    }
    saveWorkspace();

    // Kartlar arka planda okunur; önceki okuma sürüyorsa kalanlar yeniden sıraya girer.
    loader.stop();
    std::vector<Kdata::ProjectData> queue;
    for (const Kdata::ProjectData& project : projectStack) {
        if (pendingCards.contains(project.id)) queue.push_back(project);
    }
    loader.start(std::move(queue));
    return failed;
}

void LeftPanel::loadWorkspace() {
    loader.stop();
    pendingCards.clear();
    projectStack.clear();

    using Serializer = Kivilcim::KvlcmSerializer;
    const std::string libraryPath = Kui::AppPaths::libraryFile();
    Serializer::LibraryState state = Serializer::LibraryState::OK;
    std::vector<Kdata::ProjectData> savedProjects = Serializer::loadLibrary(libraryPath, &state);
    // Virüs tarayıcısı / eşitleme aracı dosyayı kısa süre kilitlemiş olabilir.
    for (int attempt = 0; attempt < 3 && state == Serializer::LibraryState::UNREADABLE; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        savedProjects = Serializer::loadLibrary(libraryPath, &state);
    }
    if (state == Serializer::LibraryState::UNREADABLE || state == Serializer::LibraryState::DAMAGED) {
        preserveLibraryFile = true;
        Serializer::LibraryState backupState = Serializer::LibraryState::MISSING;
        std::vector<Kdata::ProjectData> backup =
            Serializer::loadLibrary(Serializer::libraryBackup(libraryPath), &backupState);
        // Bozuk dosyadan kurtarılanlar daha yenidir; yedek yalnızca daha çok proje içeriyorsa kullanılır.
        if (backup.size() > savedProjects.size()) {
            savedProjects = std::move(backup);
            libraryNotice = tr("Proje listesi okunamadı, son yedekten geri yüklendi. En son değişiklikler eksik olabilir.");
        } else if (!savedProjects.empty()) {
            libraryNotice = tr("Proje listesi hasarlıydı; okunabilen projeler kurtarıldı. Eski dosyanın kopyası saklanacak.");
        } else {
            libraryNotice = tr("Proje listesi okunamadı ve yedeği yok. Dosya silinmedi; projelerin klasörlerinde duruyor.");
        }
    }
    // Eski sürümler yolları ANSI (sistem kod sayfası) yazıyordu; bellekte yollar hep UTF-8.
    // Kütüphane bir sonraki kayıtta UTF-8 yazılır.
    for (Kdata::ProjectData& project : savedProjects) {
        project.imagePath = Kui::FileDialogs::systemToUtf8(project.imagePath);
        project.kvlcmDir = Kui::FileDialogs::systemToUtf8(project.kvlcmDir);
    }

    for (auto it = savedProjects.rbegin(); it != savedProjects.rend(); ++it) {
        Kdata::ProjectData& project = *it;

        // Görselli projelerin resmi ve sayfa özeti arka planda okunur (LibraryLoader).
        if (project.imagePath.empty()) {
            project.textureID = TextureUtility::createSolidColor(
                project.bgColor[0], project.bgColor[1], project.bgColor[2]
            );
        }
        pendingCards.insert(addProjectToStack(project));
    }

    // En son çalışılanlar önce: ekranda ilk görünenler onlardır.
    std::vector<Kdata::ProjectData> queue = projectStack;
    std::stable_sort(queue.begin(), queue.end(), [](const Kdata::ProjectData& left, const Kdata::ProjectData& right) {
        return activityTime(left) > activityTime(right);
    });
    loader.start(std::move(queue));
}

void LeftPanel::update() {
    if (pendingCards.empty()) return;
    for (const Kui::LibraryLoader::Result& result : loader.takeResults(CARDS_PER_FRAME)) {
        for (Kdata::ProjectData& project : projectStack) {
            if (project.id == result.projectId) applyCard(project, result);
        }
    }
}

void LeftPanel::finishLoading(Kdata::ProjectData& project) {
    if (pendingCards.contains(project.id)) applyCard(project, Kui::LibraryLoader::read(project));
}

void LeftPanel::applyCard(Kdata::ProjectData& project, const Kui::LibraryLoader::Result& result) {
    if (pendingCards.erase(project.id) == 0) return;   // proje bu arada açıldı ve o anda okundu
    if (!result.pixels.empty()) {
        project.textureID = TextureUtility::createTextureFromPixels(
            result.pixels.data(), Kui::LibraryLoader::WIDTH, Kui::LibraryLoader::HEIGHT
        );
        if (project.textureID > 0) project.size = { result.originalWidth, result.originalHeight };
    }
    project.isPresentation = result.presentation;
    project.pageCount = result.pageCount;
}

void LeftPanel::setPageSummary(int projectId, bool presentation, int pageCount) {
    if (Kdata::ProjectData* project = getProjectByID(projectId)) {
        project->isPresentation = presentation;
        project->pageCount = std::max(1, pageCount);
    }
}

// "Tümü | Görseller | Sunumlar": bitişik, yuvarlak köşeli seçim düğmeleri.
void LeftPanel::renderFilter(float rowCenter) {
    const char* LABELS[] = {tr("Tümü"), tr("Görseller"), tr("Sunumlar")};
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(2.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 12.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(12.0f, 4.0f));
    for (int i = 0; i < 3; ++i) {
        const bool active = static_cast<int>(libraryFilter) == i;
        ImGui::PushStyleColor(ImGuiCol_Button, active ? pal().accent : SircaTheme::withAlpha(pal().text, 0.06f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, active ? pal().accentHover : SircaTheme::withAlpha(pal().text, 0.12f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, active ? pal().accentActive : SircaTheme::withAlpha(pal().text, 0.18f));
        ImGui::PushStyleColor(ImGuiCol_Text, active ? ImVec4(1.0f, 1.0f, 1.0f, 1.0f) : pal().textMuted);
        const std::string label = std::string(LABELS[i]) + "##LibraryFilter";
        if (i > 0) ImGui::SameLine();
        placeOnRow(rowCenter, ImGui::GetFrameHeight());
        if (ImGui::Button(label.c_str())) libraryFilter = static_cast<LibraryFilter>(i);
        ImGui::PopStyleColor(4);
    }
    ImGui::PopStyleVar(3);
}

// Sunumlar süzgecinde: kurulu eklentilerin şablonları; tıklayınca şablondan yeni sunum.
void LeftPanel::renderTemplates() {
    const std::vector<Kui::PresentationTemplate>& templates = Kui::PresentationTemplates::available();
    SircaTheme::pushFont(FontRole::MEDIUM);
    const char* title = tr("Hazır şablonlar");
    const ImVec2 titleSize = ImGui::CalcTextSize(title);
    const ImVec2 titlePosition = ImGui::GetCursorScreenPos();
    if (ImGui::InvisibleButton("##TemplatesToggle", ImVec2(titleSize.x + 22.0f, titleSize.y))) templatesOpen = !templatesOpen;
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    ImGui::RenderArrow(drawList, ImVec2(titlePosition.x, titlePosition.y + titleSize.y * 0.15f), col(pal().textMuted),
                       templatesOpen ? ImGuiDir_Down : ImGuiDir_Right, 0.7f);
    drawList->AddText(ImVec2(titlePosition.x + 18.0f, titlePosition.y), col(hovered ? pal().text : pal().textMuted), title);
    SircaTheme::popFont();
    ImGui::SameLine(0.0f, 10.0f);
    SircaTheme::pushFont(FontRole::SMALL);
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 2.0f);
    ImGui::TextColored(pal().textFaint, tr("%d şablon · eklentilerden"), static_cast<int>(templates.size()));
    SircaTheme::popFont();
    if (!templatesOpen) return;

    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    if (templates.empty()) {
        ImGui::TextColored(pal().textMuted, tr("Kurulu şablon yok. Şablonlar eklentilerle gelir (içerik türü sunum_sablonu)."));
        return;
    }

    constexpr float CARD_HEIGHT = 92.0f;
    constexpr float CARD_GAP = 12.0f;
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, 6.0f);
    ImGui::BeginChild("##TemplateRow", ImVec2(0.0f, CARD_HEIGHT + 44.0f), ImGuiChildFlags_None,
                      ImGuiWindowFlags_HorizontalScrollbar | ImGuiWindowFlags_NoBackground);
    if (ImGui::IsWindowHovered() && ImGui::GetIO().MouseWheel != 0.0f) {
        ImGui::SetScrollX(ImGui::GetScrollX() - ImGui::GetIO().MouseWheel * 60.0f);
    }
    ImDrawList* rowDraw = ImGui::GetWindowDrawList();
    for (std::size_t i = 0; i < templates.size(); ++i) {
        const Kui::PresentationTemplate& entry = templates[i];
        const float aspect = static_cast<float>(entry.width) / static_cast<float>(std::max(1, entry.height));
        const float cardWidth = std::clamp(CARD_HEIGHT * aspect, 60.0f, 220.0f);
        if (i > 0) ImGui::SameLine(0.0f, CARD_GAP);
        ImGui::BeginGroup();
        ImGui::PushID(static_cast<int>(i));
        const ImVec2 min = ImGui::GetCursorScreenPos();
        const ImVec2 max(min.x + cardWidth, min.y + CARD_HEIGHT);
        const bool clicked = ImGui::InvisibleButton("##Template", ImVec2(cardWidth, CARD_HEIGHT));
        const bool cardHovered = ImGui::IsItemHovered();
        Kui::PresentationTemplates::drawMiniature(rowDraw, entry, entry.pages.front(), min, max);
        rowDraw->AddRect(ImVec2(min.x - 1.0f, min.y - 1.0f), ImVec2(max.x + 1.0f, max.y + 1.0f),
                         col(cardHovered ? pal().accent : SircaTheme::withAlpha(pal().text, 0.12f)), 5.0f, 0,
                         cardHovered ? 1.5f : 1.0f);
        if (cardHovered) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SetTooltip(tr("%s\n%d sayfa · %d × %d%s%s"), entry.displayName().c_str(), static_cast<int>(entry.pages.size()),
                              entry.width, entry.height, entry.description().empty() ? "" : "\n",
                              entry.description().c_str());
        }
        if (clicked && onTemplateChosen) onTemplateChosen(entry.id);
        SircaTheme::pushFont(FontRole::SMALL);
        ImGui::TextUnformatted(ellipsize(entry.displayName(), cardWidth).c_str());
        ImGui::TextColored(pal().textFaint, tr("%d sayfa"), static_cast<int>(entry.pages.size()));
        SircaTheme::popFont();
        ImGui::PopID();
        ImGui::EndGroup();
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
}

void LeftPanel::saveWorkspace() {
    using Serializer = Kivilcim::KvlcmSerializer;
    const std::string libraryPath = Kui::AppPaths::libraryFile();
    const bool wasPreserving = preserveLibraryFile;
    if (preserveLibraryFile) {
        // Sağlam okunamayan liste ezilmez: önce tarihli bir kopyası ayrılır, ayrılamazsa kayıt yapılmaz.
        std::error_code error;
        const std::filesystem::path original = Kui::FileDialogs::fromUtf8(libraryPath);
        if (std::filesystem::exists(original, error)) {
            const std::filesystem::path copy =
                Kui::FileDialogs::fromUtf8(libraryPath + ".bozuk-" + std::to_string(nowSeconds()));
            error.clear();
            std::filesystem::copy_file(original, copy, std::filesystem::copy_options::overwrite_existing, error);
            if (error) {
                libraryNotice = tr("Proje listesi dosyasına erişilemiyor; değişiklikler listeye kaydedilmedi.");
                return;
            }
        }
        preserveLibraryFile = false;
    }
    // Bozuk dosya sağlam yedeğin üzerine yazılmaz.
    if (!Serializer::saveLibrary(".kvlcm-project-library", libraryPath, projectStack, !wasPreserving)) {
        preserveLibraryFile = wasPreserving;
        libraryNotice = tr("Proje listesi kaydedilemedi. Diskte yer ve yazma izni olduğundan emin ol.");
    }
}

void LeftPanel::renderLibraryNotice() {
    if (libraryNotice.empty()) return;
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    const bool dismissed = ImGui::Button(tr("Tamam##LibraryNotice"));
    ImGui::SameLine(0.0f, 10.0f);
    ImGui::PushStyleColor(ImGuiCol_Text, pal().accent);
    ImGui::TextWrapped("%s", libraryNotice.c_str());
    ImGui::PopStyleColor();
    if (dismissed) libraryNotice.clear();
}
