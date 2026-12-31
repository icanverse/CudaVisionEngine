#include "Plugins/PluginManagerView.h"
#include "Platform/Locale.h"

#include "Dialogs/DialogFrame.h"
#include "Layers/ToolboxIconButton.h"
#include "Persistence/FileDialogs.h"
#include "Plugin/ContentRegistry.h"
#include "Plugin/FeatureRegistry.h"
#include "Plugins/PluginIcons.h"
#include "Render/AdjustmentRegistry.h"
#include "Render/TransitionRegistry.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <system_error>
#include <thread>

using Kcore::tr;

namespace Kui {

namespace {

using Kplugin::Origin;
using Kplugin::PluginInfo;
using Kplugin::PluginRegistry;
using Kplugin::Status;

constexpr float ROW_HEIGHT = 54.0f;
constexpr float ROW_ICON = 28.0f;
constexpr float ROW_ROUNDING = 8.0f;
constexpr float DETAIL_WIDTH = 360.0f;
constexpr double STATUS_SECONDS = 6.0;
constexpr float CATALOG_ROW_HEIGHT = 74.0f;
constexpr float CATALOG_ACTION_WIDTH = 150.0f;

const ThemePalette& pal() {
    return SircaTheme::palette();
}

ImU32 col(const ImVec4& color) {
    return SircaTheme::u32(color);
}

std::string utf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

std::string lowerAscii(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

ImVec4 statusColor(const PluginInfo& plugin) {
    switch (plugin.status) {
        case Status::ACTIVE:   return pal().accent;
        case Status::DISABLED: return pal().textMuted;
        case Status::FAILED:   return pal().danger;
    }
    return pal().textMuted;
}

// Yeniden başlatınca ne olacak (boş: değişiklik yok).
std::string pendingNote(const PluginInfo& plugin) {
    if (plugin.removed) return tr("Yeniden başlatınca kaldırılacak");
    if (plugin.updatePending) return tr("Yeniden başlatınca güncellenecek");
    if (plugin.origin == Origin::BUILTIN) return {};
    const bool off = PluginRegistry::isSwitchedOff(plugin.manifest.id);
    if (off && !plugin.switchedOff && plugin.status == Status::ACTIVE) return tr("Yeniden başlatınca kapanacak");
    if (!off && plugin.switchedOff) return tr("Yeniden başlatınca açılacak");
    return {};
}

const char* contentKindName(const std::string& kind) {
    if (kind == Kplugin::ContentKinds::PRESET) return tr("Ön ayar");
    if (kind == Kplugin::ContentKinds::LUT) return "LUT";
    if (kind == "betik") return tr("Betik");
    if (kind == "materyal") return tr("Materyal");
    if (kind == "firca") return tr("Fırça ucu");
    if (kind == Kplugin::ContentKinds::ASSISTANT) return tr("Sırça sözleri");
    if (kind == Kplugin::ContentKinds::PRESENTATION_TEMPLATE) return tr("Sunum şablonu");
    return tr("İçerik");
}

// Ayrıntı kartında etiket + değer satırı.
void field(const char* label, const std::string& value) {
    ImGui::PushStyleColor(ImGuiCol_Text, pal().textMuted);
    ImGui::TextUnformatted(label);
    ImGui::PopStyleColor();
    ImGui::SameLine(110.0f);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(value.empty() ? "-" : value.c_str());
    ImGui::PopTextWrapPos();
}

bool textButton(const char* id, Icon icon, const char* label) {
    const float iconSize = 15.0f;
    const std::string full = std::string("      ") + label + "##" + id;
    const ImVec2 size(ImGui::CalcTextSize(full.c_str(), nullptr, true).x + ImGui::GetStyle().FramePadding.x * 2.0f,
                      ImGui::GetFrameHeight());
    ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2(0.0f, 0.5f));
    const bool pressed = ImGui::Button(full.c_str(), size);
    ImGui::PopStyleVar();
    const ImVec2 position = ImGui::GetItemRectMin();   // satır hizasından sonra düğmenin gerçek yeri
    const ImVec2 iconMin(position.x + 9.0f, position.y + (size.y - iconSize) * 0.5f);
    ToolboxUI::drawIcon(ImGui::GetWindowDrawList(), icon, iconMin, ImVec2(iconMin.x + iconSize, iconMin.y + iconSize),
                        col(pal().iconTint));
    return pressed;
}

std::string sizeText(std::uint64_t bytes) {
    if (bytes < 1024) return std::to_string(bytes) + " B";
    if (bytes < 1024 * 1024) return std::to_string((bytes + 512) / 1024) + " KB";
    const std::uint64_t tenths = (bytes * 10 + 512 * 1024) / (1024 * 1024);
    return std::to_string(tenths / 10) + "," + std::to_string(tenths % 10) + " MB";
}

// Kataloğun nereden geldiği, kısaca (tam adres ipucunda).
std::string sourceLabel(const std::string& source) {
    if (source.find("github.com/icanverse/K-v-lc-m-Plugins/") != std::string::npos) return tr("Kıvılcım eklenti deposu");
    return source;
}

} // namespace

struct PluginManagerView::CatalogJob {
    std::string source;
    Kplugin::Catalog catalog;
    std::string error;
    std::vector<std::string> skipped;
    std::atomic<bool> done{false};
};

struct PluginManagerView::PackageJob {
    std::string source;
    Kplugin::CatalogEntry entry;
    Kplugin::DownloadProgress progress;
    Kplugin::PackagePreview preview;
    std::atomic<bool> done{false};
};

PluginManagerView& PluginManagerView::instance() {
    static PluginManagerView view;
    return view;
}

void PluginManagerView::showPlugin(const std::string& id) {
    refresh();
    for (const PluginInfo& plugin : plugins) {
        if (plugin.manifest.id != id || plugin.removed) continue;
        tab = 0;
        search[0] = '\0';
        selectedId = id;
        selectedFolder = utf8(plugin.folder);
        return;
    }
    tab = 1;
    std::snprintf(search, sizeof(search), "%s", id.c_str());
    if (!catalogLoaded && !catalogJob) startCatalog();
}

int PluginManagerView::pluginCount() const {
    return static_cast<int>(plugins.size());
}

bool PluginManagerView::restartNeeded() const {
    return std::any_of(plugins.begin(), plugins.end(), [](const PluginInfo& plugin) { return !pendingNote(plugin).empty(); });
}

void PluginManagerView::refresh() {
    plugins = PluginRegistry::plugins();
}

void PluginManagerView::showStatus(const std::string& text, bool error) {
    statusText = tr(text);
    statusError = error;
    statusUntil = ImGui::GetTime() + STATUS_SECONDS;
}

const PluginInfo* PluginManagerView::selected() const {
    for (const PluginInfo& plugin : plugins) {
        if (plugin.manifest.id == selectedId && utf8(plugin.folder) == selectedFolder) return &plugin;
    }
    return nullptr;
}

void PluginManagerView::beginInstall(const std::string& sourceUtf8) {
    if (sourceUtf8.empty()) return;   // iptal
    Kplugin::PluginInstaller::discard(preview);
    preview = Kplugin::PluginInstaller::inspect(FileDialogs::fromUtf8(sourceUtf8));
    if (!preview.valid) {
        showStatus(tr("Kurulamadı: ") + preview.error, true);
        Kplugin::PluginInstaller::discard(preview);
        return;
    }
    installRequested = true;
}

// ---------------------------------------------------------------- araç çubuğu
void PluginManagerView::renderActions() {
    refresh();
    // Tüm öğeler aynı üst kenarda (ImGui SameLine metin taban çizgisine göre kaydırabiliyor).
    const float rowY = ImGui::GetCursorPosY();
    const auto next = [rowY](float spacing) {
        ImGui::SameLine(0.0f, spacing);
        ImGui::SetCursorPosY(rowY);
    };
    if (textButton("PluginInstallFolder", Icon::Folder, tr("Klasörden kur"))) {
        beginInstall(FileDialogs::pickFolder("", tr("Eklenti klasörünü seç")));
    }
    ImGui::SetItemTooltip(tr("İçinde eklenti.kvlcm-eklenti olan bir klasör"));
    next(8.0f);
    if (textButton("PluginInstallZip", Icon::Import, tr("Zip'ten kur"))) {
        beginInstall(FileDialogs::openFile("", tr("Eklenti arşivini seç"), tr("Eklenti arşivi"), ".zip"));
    }
    next(8.0f);
    if (textButton("PluginOpenFolder", Icon::Open, tr("Eklenti klasörü"))) {
        const std::filesystem::path folder = PluginRegistry::userFolder();
        std::error_code code;
        std::filesystem::create_directories(folder, code);
        FileDialogs::revealInExplorer(utf8(folder));
    }
    ImGui::SetItemTooltip("%s", FileDialogs::locationOnDisk(utf8(PluginRegistry::userFolder())).c_str());
    next(8.0f);
    if (textButton("PluginRescan", Icon::Refresh, tr("Yeniden tara"))) {
        const int loaded = PluginRegistry::rescan();
        refresh();
        showStatus(loaded > 0 ? std::to_string(loaded) + tr(" yeni eklenti yüklendi") : tr("Yeni eklenti bulunamadı"), false);
    }
    ImGui::SetItemTooltip(tr("Eklenti klasörlerine elle eklenen paketleri yükler"));
    next(12.0f);
    ImGui::SetNextItemWidth(std::max(120.0f, ImGui::GetContentRegionAvail().x));
    ImGui::InputTextWithHint("##PluginSearch", tr("Eklentilerde ara"), search, IM_ARRAYSIZE(search));
}

// ---------------------------------------------------------------- liste ve ayrıntı
void PluginManagerView::render(bool wide) {
    refresh();
    pollJobs();
    hostViewport = ImGui::GetWindowViewport()->ID;

    const char* const TABS[] = {tr("Kurulu"), tr("Keşfet")};
    const int previousTab = tab;
    DialogFrame::segmented("##PluginTabs", &tab, TABS, 2, 220.0f);
    if (tab == 1 && previousTab != 1 && !catalogLoaded && !catalogJob) startCatalog();
    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    if (tab == 1) {
        renderStatus();
        const ImVec2 area = ImGui::GetContentRegionAvail();
        renderDiscover(area.x, area.y);
        renderPopups();
        return;
    }
    if (selected() == nullptr && !plugins.empty()) {
        selectedId = plugins.front().manifest.id;
        selectedFolder = utf8(plugins.front().folder);
    }

    renderStatus();

    const ImVec2 available = ImGui::GetContentRegionAvail();
    if (wide) {
        const float detailWidth = std::min(DETAIL_WIDTH, available.x * 0.45f);
        renderList(available.x - detailWidth - 16.0f, available.y);
        ImGui::SameLine(0.0f, 16.0f);
        ImGui::BeginChild("##PluginDetail", ImVec2(detailWidth, available.y), ImGuiChildFlags_Borders);
        if (const PluginInfo* plugin = selected()) renderDetail(*plugin);
        ImGui::EndChild();
    } else {
        const float listHeight = std::max(140.0f, available.y * 0.45f);
        renderList(available.x, listHeight);
        ImGui::Dummy(ImVec2(0.0f, 8.0f));
        ImGui::BeginChild("##PluginDetail", ImVec2(0.0f, 0.0f), ImGuiChildFlags_Borders);
        if (const PluginInfo* plugin = selected()) renderDetail(*plugin);
        ImGui::EndChild();
    }

    renderPopups();
}

// İleti satırı yüksekliği sabittir: ileti gelip gidince liste kaymasın (tıklama yanlış satıra düşmesin).
void PluginManagerView::renderStatus() {
    const bool hasStatus = !statusText.empty() && ImGui::GetTime() < statusUntil;
    const char* text = hasStatus ? statusText.c_str()
                       : restartNeeded() ? tr("Bazı değişiklikler Sırça yeniden başlatılınca geçerli olacak.") : "";
    const ImVec4 color = hasStatus ? (statusError ? pal().danger : pal().accent) : pal().textMuted;
    const ImVec2 start = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const float height = ImGui::GetTextLineHeight() + 6.0f;
    ImGui::PushClipRect(start, ImVec2(start.x + width, start.y + height), true);
    ImGui::GetWindowDrawList()->AddText(ImVec2(start.x, start.y + 1.0f), col(color), text);
    ImGui::PopClipRect();
    ImGui::Dummy(ImVec2(width, height));
    if (hasStatus && ImGui::IsItemHovered() && ImGui::CalcTextSize(text).x > width) ImGui::SetTooltip("%s", text);
}

void PluginManagerView::renderList(float width, float height) {
    ImGui::BeginChild("##PluginList", ImVec2(width, height), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    const std::string query = lowerAscii(search);
    int shown = 0;
    for (const PluginInfo& plugin : plugins) {
        if (!query.empty()) {
            const std::string haystack = lowerAscii(plugin.manifest.nameTr + " " + plugin.manifest.nameEn + " " +
                                                    plugin.manifest.id + " " + plugin.manifest.publisher);
            if (haystack.find(query) == std::string::npos) continue;
        }
        renderRow(plugin, ImGui::GetContentRegionAvail().x);
        ++shown;
    }
    if (shown == 0) {
        ImGui::Dummy(ImVec2(0.0f, 12.0f));
        ImGui::TextColored(pal().textMuted, "%s", plugins.empty() ? tr("Kurulu eklenti yok.") : tr("Aramayla eşleşen eklenti yok."));
    }
    ImGui::EndChild();
}

void PluginManagerView::renderRow(const PluginInfo& plugin, float width) {
    const std::string folder = utf8(plugin.folder);
    const bool isSelected = plugin.manifest.id == selectedId && folder == selectedFolder;
    ImGui::PushID((plugin.manifest.id + "|" + folder).c_str());

    const ImVec2 rowMin = ImGui::GetCursorScreenPos();
    const ImVec2 rowMax(rowMin.x + width, rowMin.y + ROW_HEIGHT);
    ImGui::SetNextItemAllowOverlap();
    if (ImGui::InvisibleButton("##Row", ImVec2(width, ROW_HEIGHT))) {
        selectedId = plugin.manifest.id;
        selectedFolder = folder;
    }
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(rowMin, rowMax,
                            col(isSelected ? pal().surfaceSelected : hovered ? pal().surfaceHover : pal().surface),
                            ROW_ROUNDING);
    if (isSelected) drawList->AddRect(rowMin, rowMax, col(pal().accent), ROW_ROUNDING);

    // İkon
    const ImVec2 iconMin(rowMin.x + 12.0f, rowMin.y + (ROW_HEIGHT - ROW_ICON) * 0.5f);
    PluginIcons::draw(drawList, PluginIcons::texture(PluginIcons::iconFile(plugin)), PluginIcons::fallback(plugin), iconMin,
                      ImVec2(iconMin.x + ROW_ICON, iconMin.y + ROW_ICON),
                      col(plugin.status == Status::ACTIVE ? pal().iconTint : pal().textFaint));

    // Ad + sürüm, altında kademe · kaynak · durum
    const float textX = iconMin.x + ROW_ICON + 12.0f;
    const float toggleSpace = 64.0f;
    const float textWidth = rowMax.x - textX - toggleSpace;
    ImGui::PushClipRect(ImVec2(textX, rowMin.y), ImVec2(textX + std::max(0.0f, textWidth), rowMax.y), true);
    SircaTheme::pushFont(FontRole::MEDIUM);
    const std::string title = plugin.manifest.displayName().empty() ? plugin.manifest.id : plugin.manifest.displayName();
    drawList->AddText(ImVec2(textX, rowMin.y + 9.0f), col(pal().text), title.c_str());
    const float titleWidth = ImGui::CalcTextSize(title.c_str()).x;
    SircaTheme::popFont();
    SircaTheme::pushFont(FontRole::SMALL);
    drawList->AddText(ImVec2(textX + titleWidth + 8.0f, rowMin.y + 11.0f), col(pal().textMuted),
                      plugin.manifest.version.text().c_str());

    const std::string pending = pendingNote(plugin);
    const std::string meta = std::string(Kplugin::tierName(plugin.manifest.tier)) + "  ·  " + Kplugin::originName(plugin.origin);
    float x = textX;
    const float metaY = rowMin.y + ROW_HEIGHT - 22.0f;
    drawList->AddText(ImVec2(x, metaY), col(pal().textMuted), meta.c_str());
    x += ImGui::CalcTextSize(meta.c_str()).x;
    const std::string state = std::string("  ·  ") + (pending.empty() ? Kplugin::statusName(plugin.status) : pending.c_str());
    drawList->AddText(ImVec2(x, metaY), col(pending.empty() ? statusColor(plugin) : pal().accent), state.c_str());
    SircaTheme::popFont();
    ImGui::PopClipRect();

    // Aç/kapat (yerleşik ve kaldırılmış olanlarda yok)
    if (plugin.origin != Origin::BUILTIN && !plugin.removed) {
        bool on = !PluginRegistry::isSwitchedOff(plugin.manifest.id);
        const float toggleHeight = ImGui::GetFrameHeight();
        ImGui::SetCursorScreenPos(ImVec2(rowMax.x - toggleSpace + 12.0f, rowMin.y + (ROW_HEIGHT - toggleHeight) * 0.5f));
        if (SircaWidgets::toggle("##Enabled", &on)) {
            std::string error;
            if (PluginRegistry::setSwitchedOff(plugin.manifest.id, !on, error)) {
                // Bu oturumdaki durumuna geri döndüyse bekleyen değişiklik kalmaz.
                const bool backToCurrent = plugin.switchedOff == !on;
                showStatus(backToCurrent ? title + tr(": değişiklik geri alındı")
                                         : title + (on ? tr(" açılacak") : tr(" kapanacak")) + tr(" (yeniden başlatınca)"), false);
            } else {
                showStatus(tr("Değiştirilemedi: ") + error, true);
            }
        }
        ImGui::SetItemTooltip(on ? tr("Açık: açılışta yüklenir") : tr("Kapalı: açılışta yüklenmez"));
    }

    ImGui::SetCursorScreenPos(ImVec2(rowMin.x, rowMax.y + 6.0f));
    ImGui::Dummy(ImVec2(width, 0.0f));
    ImGui::PopID();
}

void PluginManagerView::renderDetail(const PluginInfo& plugin) {
    const Kplugin::Manifest& manifest = plugin.manifest;

    // Başlık: büyük ikon + ad + sürüm
    const float iconSize = 40.0f;
    const ImVec2 start = ImGui::GetCursorScreenPos();
    PluginIcons::draw(ImGui::GetWindowDrawList(), PluginIcons::texture(PluginIcons::iconFile(plugin)),
                      PluginIcons::fallback(plugin), start, ImVec2(start.x + iconSize, start.y + iconSize),
                      col(pal().iconTint));
    ImGui::SetCursorScreenPos(ImVec2(start.x + iconSize + 12.0f, start.y));
    ImGui::BeginGroup();
    SircaTheme::pushFont(FontRole::TITLE);
    ImGui::TextUnformatted(manifest.displayName().empty() ? manifest.id.c_str() : manifest.displayName().c_str());
    SircaTheme::popFont();
    ImGui::TextColored(pal().textMuted, "%s  ·  %s", manifest.version.text().c_str(),
                       manifest.publisher.empty() ? tr("yayıncı belirtilmemiş") : manifest.publisher.c_str());
    ImGui::EndGroup();
    ImGui::SetCursorScreenPos(ImVec2(start.x, std::max(ImGui::GetCursorScreenPos().y, start.y + iconSize) + 8.0f));

    if (!manifest.description().empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(manifest.description().c_str());
        ImGui::PopTextWrapPos();
        ImGui::Dummy(ImVec2(0.0f, 4.0f));
    }

    // Durum kutusu: hata / devre dışı nedeni, bekleyen değişiklik
    const std::string pending = pendingNote(plugin);
    if (plugin.status != Status::ACTIVE || !plugin.message.empty() || !pending.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, plugin.status == Status::FAILED ? pal().danger : pal().textMuted);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::Text("%s%s%s", Kplugin::statusName(plugin.status), plugin.message.empty() ? "" : ": ", tr(plugin.message).c_str());
        if (!pending.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, pal().accent);
            ImGui::TextUnformatted(pending.c_str());
            ImGui::PopStyleColor();
        }
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
        ImGui::Dummy(ImVec2(0.0f, 4.0f));
    }

    DialogFrame::sectionHeader(tr("Bilgiler"));
    field(tr("Kimlik"), manifest.id);
    field(tr("Kademe"), std::string(Kplugin::tierName(manifest.tier)) + (manifest.backend.empty() ? "" : " (" + manifest.backend + ")"));
    field(tr("Kaynak"), Kplugin::originName(plugin.origin));
    field(tr("Lisans"), manifest.license.empty() ? tr("Belirtilmemiş") : manifest.license);
    field(tr("Motor API"), std::to_string(manifest.engineApi));
    if (plugin.origin != Origin::BUILTIN) {
        field(tr("Paket özeti"), plugin.digestVerified ? tr("Doğrulandı") : manifest.digest.empty() ? tr("Yok") : tr("Doğrulanmadı"));
        field(tr("İmza"), manifest.signature.empty() ? tr("İmzasız") : tr("Var (doğrulama henüz yok)"));
        field(tr("Klasör"), FileDialogs::locationOnDisk(utf8(plugin.folder)));
    }

    // Getirdikleri: etkin eklentide kayıt defterlerinden, değilse manifestten
    DialogFrame::sectionHeader(tr("Getirdikleri"));
    int contributions = 0;
    if (plugin.status == Status::ACTIVE) {
        for (const Krender::AdjustmentDefinition* definition : Krender::AdjustmentRegistry::all()) {
            if (definition->pluginId != manifest.id) continue;
            ImGui::BulletText(tr("Ayar: %s (%d parametre)"), definition->displayName().c_str(),
                              static_cast<int>(definition->parameters.size()));
            ++contributions;
        }
        for (const Krender::TransitionDefinition* transition : Krender::TransitionRegistry::all()) {
            if (transition->pluginId != manifest.id) continue;
            ImGui::BulletText(tr("Sayfa geçişi: %s"), transition->displayName().c_str());
            ++contributions;
        }
        for (const Kplugin::ContentItem& item : Kplugin::ContentRegistry::all()) {
            if (item.pluginId != manifest.id) continue;
            ImGui::BulletText("%s: %s", contentKindName(item.kind), item.displayName().c_str());
            ++contributions;
        }
        for (const Kplugin::FeatureItem& item : Kplugin::FeatureRegistry::all()) {
            if (item.pluginId != manifest.id) continue;
            ImGui::BulletText(tr("Özellik: %s"), Kplugin::FeatureRegistry::displayName(item.feature));
            ++contributions;
        }
    } else {
        for (const Kplugin::Contribution& contribution : manifest.contributions) {
            if (contribution.point == "OZELLIK") {
                const std::string feature = contribution.arguments.empty() ? std::string() : contribution.arguments[0];
                const std::string shown = Kplugin::FeatureRegistry::displayName(feature);
                ImGui::BulletText(tr("Özellik: %s"), (shown.empty() ? feature : shown).c_str());
                ++contributions;
                continue;
            }
            const std::string name = contribution.arguments.size() > 1 ? contribution.arguments[1]
                                     : contribution.arguments.empty() ? std::string() : contribution.arguments[0];
            ImGui::BulletText("%s %s", contribution.point == "AYAR" ? tr("Ayar:") : contribution.point == "GECIS" ? tr("Sayfa geçişi:") : tr("İçerik:"), name.c_str());
            ++contributions;
        }
    }
    if (contributions == 0) ImGui::TextColored(pal().textMuted, tr("Katkı yok"));

    // Eylemler
    ImGui::Dummy(ImVec2(0.0f, 8.0f));
    if (!plugin.folder.empty() && textButton("PluginReveal", Icon::Folder, tr("Klasörde göster"))) {
        FileDialogs::revealInExplorer(utf8(plugin.folder));
    }
    if (plugin.origin == Origin::USER && !plugin.removed) {
        ImGui::SameLine(0.0f, 8.0f);
        if (DialogFrame::dangerButton(tr("Kaldır##PluginRemove"), ImVec2(90.0f, ImGui::GetFrameHeight()))) {
            uninstallId = manifest.id;
            uninstallRequested = true;
        }
    } else if (plugin.origin != Origin::USER) {
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
        ImGui::TextColored(pal().textMuted, "%s", plugin.origin == Origin::BUILTIN
                                                       ? tr("Yerleşik eklenti: kapatılamaz ve kaldırılamaz.")
                                                       : tr("Programla gelir: kaldırılamaz, kapatılabilir."));
    }
}

// ---------------------------------------------------------------- Keşfet
void PluginManagerView::startCatalog() {
    auto job = std::make_shared<CatalogJob>();
    job->source = Kplugin::catalogSource();
    catalogJob = job;
    std::thread([job]() {
        Kplugin::fetchCatalog(job->source, job->catalog, job->error, &job->skipped);
        job->done = true;
    }).detach();
}

void PluginManagerView::startPackage(const Kplugin::CatalogEntry& entry) {
    auto job = std::make_shared<PackageJob>();
    job->source = catalogFrom;
    job->entry = entry;
    packageJob = job;
    std::thread([job]() {
        job->preview = Kplugin::fetchPackage(job->source, job->entry, &job->progress);
        job->done = true;
    }).detach();
}

void PluginManagerView::pollJobs() {
    if (catalogJob && catalogJob->done) {
        catalogFrom = catalogJob->source;
        catalogError = catalogJob->error;
        catalogSkipped = catalogJob->skipped;
        if (catalogError.empty()) catalog = std::move(catalogJob->catalog);
        catalogLoaded = true;
        catalogJob.reset();
    }
    if (packageJob && packageJob->done) {
        Kplugin::PackagePreview fetched = std::move(packageJob->preview);
        const bool cancelled = packageJob->progress.cancel;
        packageJob.reset();
        if (!fetched.valid) {
            if (!cancelled) showStatus(tr("Kurulamadı: ") + fetched.error, true);
            Kplugin::PluginInstaller::discard(fetched);
        } else {
            Kplugin::PluginInstaller::discard(preview);
            preview = std::move(fetched);
            installRequested = true;   // her zamanki kurma onayı (özet "Doğrulandı" görünür)
        }
    }
}

void PluginManagerView::renderDiscover(float width, float height) {
    // Üst satır: katalog durumu + Yenile
    const float rowY = ImGui::GetCursorPosY();
    if (catalogJob) {
        ImGui::TextColored(pal().textMuted, tr("Katalog alınıyor…"));
    } else if (!catalogError.empty()) {
        ImGui::TextColored(pal().danger, "%s", tr(catalogError).c_str());
    } else if (catalogLoaded) {
        ImGui::TextColored(pal().textMuted, tr("%d eklenti  ·  %s"), static_cast<int>(catalog.entries.size()),
                           sourceLabel(catalogFrom).c_str());
        ImGui::SetItemTooltip("%s", catalogFrom.c_str());
    }
    ImGui::SameLine(0.0f, 12.0f);
    ImGui::SetCursorPosY(rowY - 3.0f);
    ImGui::BeginDisabled(catalogJob != nullptr);
    if (textButton("CatalogRefresh", Icon::Refresh, tr("Yenile"))) startCatalog();
    ImGui::EndDisabled();
    ImGui::SetItemTooltip(tr("Katalogu yeniden indirir"));
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    ImGui::BeginChild("##CatalogList", ImVec2(width, std::max(80.0f, height - (ImGui::GetCursorPosY() - rowY))),
                      ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    const std::string query = lowerAscii(search);
    int shown = 0;
    for (const Kplugin::CatalogEntry& entry : catalog.entries) {
        if (!query.empty()) {
            const std::string haystack = lowerAscii(entry.nameTr + " " + entry.nameEn + " " + entry.id + " " +
                                                    entry.publisher + " " + entry.description());
            if (haystack.find(query) == std::string::npos) continue;
        }
        renderCatalogRow(entry, ImGui::GetContentRegionAvail().x);
        ++shown;
    }
    if (shown == 0 && catalogLoaded && catalogError.empty() && !catalogJob) {
        ImGui::Dummy(ImVec2(0.0f, 12.0f));
        ImGui::TextColored(pal().textMuted, "%s", catalog.entries.empty() ? tr("Katalogda eklenti yok.") : tr("Aramayla eşleşen eklenti yok."));
    }
    if (!catalogSkipped.empty() && !catalogJob) {
        ImGui::Dummy(ImVec2(0.0f, 8.0f));
        ImGui::TextColored(pal().textFaint, tr("%d kayıt okunamadığı için gösterilmiyor."), static_cast<int>(catalogSkipped.size()));
        if (ImGui::IsItemHovered()) {
            std::string lines;
            for (const std::string& line : catalogSkipped) lines += line + "\n";
            ImGui::SetTooltip("%s", lines.c_str());
        }
    }
    ImGui::EndChild();
}

void PluginManagerView::renderCatalogRow(const Kplugin::CatalogEntry& entry, float width) {
    ImGui::PushID(entry.id.c_str());
    const ImVec2 rowMin = ImGui::GetCursorScreenPos();
    const ImVec2 rowMax(rowMin.x + width, rowMin.y + CATALOG_ROW_HEIGHT);
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(rowMin, rowMax, col(pal().surface), ROW_ROUNDING);

    // Kurulu sürüm (aynı kimlikli, kaldırılmamış ilk kayıt)
    const PluginInfo* installed = nullptr;
    for (const PluginInfo& plugin : plugins) {
        if (plugin.manifest.id == entry.id && !plugin.removed) {
            installed = &plugin;
            break;
        }
    }

    PluginInfo look;
    look.manifest.tier = entry.tier;
    const ImVec2 iconMin(rowMin.x + 12.0f, rowMin.y + 14.0f);
    PluginIcons::draw(drawList, 0, PluginIcons::fallback(look), iconMin, ImVec2(iconMin.x + ROW_ICON, iconMin.y + ROW_ICON),
                      col(pal().iconTint));

    const float textX = iconMin.x + ROW_ICON + 12.0f;
    const float textRight = rowMax.x - CATALOG_ACTION_WIDTH - 8.0f;
    ImGui::PushClipRect(ImVec2(textX, rowMin.y), ImVec2(std::max(textX, textRight), rowMax.y), true);
    SircaTheme::pushFont(FontRole::MEDIUM);
    const std::string& title = entry.displayName();
    drawList->AddText(ImVec2(textX, rowMin.y + 9.0f), col(pal().text), title.c_str());
    const float titleWidth = ImGui::CalcTextSize(title.c_str()).x;
    SircaTheme::popFont();
    SircaTheme::pushFont(FontRole::SMALL);
    drawList->AddText(ImVec2(textX + titleWidth + 8.0f, rowMin.y + 11.0f), col(pal().textMuted), entry.version.text().c_str());
    std::string meta = std::string(Kplugin::tierName(entry.tier)) + "  ·  " +
                       (entry.publisher.empty() ? tr("yayıncı belirtilmemiş") : entry.publisher) + "  ·  " +
                       (entry.license.empty() ? tr("lisans belirtilmemiş") : entry.license) + "  ·  " + sizeText(entry.size);
    drawList->AddText(ImVec2(textX, rowMin.y + 31.0f), col(pal().textMuted), meta.c_str());
    if (!entry.description().empty()) {
        drawList->AddText(ImVec2(textX, rowMin.y + 50.0f), col(pal().textFaint), entry.description().c_str());
    }
    SircaTheme::popFont();
    ImGui::PopClipRect();

    // Sağda durum ya da eylem
    const float buttonHeight = ImGui::GetFrameHeight();
    const ImVec2 actionMin(rowMax.x - CATALOG_ACTION_WIDTH, rowMin.y + (CATALOG_ROW_HEIGHT - buttonHeight) * 0.5f);
    const auto note = [&](const char* text, const ImVec4& color, const char* tooltip) {
        SircaTheme::pushFont(FontRole::SMALL);
        const ImVec2 size = ImGui::CalcTextSize(text);
        drawList->AddText(ImVec2(rowMax.x - 14.0f - size.x, rowMin.y + (CATALOG_ROW_HEIGHT - size.y) * 0.5f), col(color), text);
        SircaTheme::popFont();
        if (tooltip != nullptr && ImGui::IsMouseHoveringRect(ImVec2(rowMax.x - 14.0f - size.x, rowMin.y), rowMax)) {
            ImGui::SetTooltip("%s", tooltip);
        }
    };
    const bool compatible = entry.engineApi >= Kplugin::MIN_ENGINE_API_VERSION &&
                            entry.engineApi <= Kplugin::ENGINE_API_VERSION && entry.tier != Kplugin::Tier::NATIVE;
    const bool downloading = packageJob && packageJob->entry.id == entry.id;
    const char* action = nullptr;
    if (downloading) {
        const std::uint64_t total = packageJob->progress.total;
        const std::uint64_t received = packageJob->progress.received;
        const std::string text = total > 0 ? tr(std::string("İndiriliyor %") + std::to_string(received * 100 / total)) : tr("İndiriliyor…");
        ImGui::SetCursorScreenPos(actionMin);
        if (DialogFrame::secondaryButton(tr("İptal##CatalogCancel"), ImVec2(60.0f, buttonHeight))) packageJob->progress.cancel = true;
        note(text.c_str(), pal().accent, nullptr);
    } else if (!compatible) {
        note(tr("Uyumsuz"), pal().textFaint, entry.tier == Kplugin::Tier::NATIVE
                                             ? tr("Yerel (DLL) eklentiler bu sürümde desteklenmiyor.")
                                             : tr("Bu eklenti Sırça'nın başka bir motor API sürümü için yazılmış."));
    } else if (installed != nullptr && installed->updatePending) {
        note(tr("Yeniden başlatınca güncellenecek"), pal().accent, nullptr);
    } else if (installed != nullptr && installed->origin != Origin::USER) {
        note(installed->origin == Origin::BUILTIN ? tr("Yerleşik") : tr("Programla gelir"), pal().textMuted, nullptr);
    } else if (installed != nullptr && !(entry.version > installed->manifest.version)) {
        note(tr("Kurulu"), pal().textMuted, nullptr);
    } else {
        action = installed != nullptr ? tr("Güncelle") : tr("Kur");
    }
    if (action != nullptr) {
        const std::string label = std::string(action) + "##CatalogInstall";
        const float buttonWidth = 96.0f;
        ImGui::SetCursorScreenPos(ImVec2(rowMax.x - 14.0f - buttonWidth, actionMin.y));
        ImGui::BeginDisabled(packageJob != nullptr);
        if (DialogFrame::accentButton(label.c_str(), ImVec2(buttonWidth, buttonHeight))) startPackage(entry);
        ImGui::EndDisabled();
        if (installed != nullptr) ImGui::SetItemTooltip(tr("Kurulu: %s"), installed->manifest.version.text().c_str());
    }

    ImGui::SetCursorScreenPos(ImVec2(rowMin.x, rowMax.y + 6.0f));
    ImGui::Dummy(ImVec2(width, 0.0f));
    ImGui::PopID();
}

// ---------------------------------------------------------------- açılır pencereler
void PluginManagerView::renderPopups() {
    constexpr const char* INSTALL_ID = "##PluginInstall";
    constexpr const char* UNINSTALL_ID = "##PluginUninstall";

    if (installRequested) {
        DialogFrame::open(INSTALL_ID);
        installRequested = false;
    }
    if (DialogFrame::begin(INSTALL_ID, hostViewport, 480.0f)) {
        const Kplugin::Manifest& manifest = preview.manifest;
        DialogFrame::header(Icon::Import, preview.installed ? tr("Eklentiyi güncelle") : tr("Eklentiyi kur"),
                            tr("Paket kullanıcı eklenti klasörüne kopyalanır."));
        SircaTheme::pushFont(FontRole::TITLE);
        ImGui::TextUnformatted(manifest.displayName().c_str());
        SircaTheme::popFont();
        ImGui::TextColored(pal().textMuted, "%s  ·  %s  ·  %s", manifest.id.c_str(), manifest.version.text().c_str(),
                           manifest.publisher.empty() ? tr("yayıncı belirtilmemiş") : manifest.publisher.c_str());
        if (!manifest.description().empty()) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(manifest.description().c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::Dummy(ImVec2(0.0f, 4.0f));
        field(tr("Kademe"), Kplugin::tierName(manifest.tier));
        field(tr("Lisans"), manifest.license.empty() ? tr("Belirtilmemiş") : manifest.license);
        field(tr("Paket özeti"), preview.digestVerified ? tr("Doğrulandı") : tr("Yok"));
        if (preview.installed) {
            field(tr("Kurulu sürüm"), preview.installed->manifest.version.text());
            if (preview.installed->manifest.version > manifest.version) {
                ImGui::TextColored(pal().danger, tr("Kurulu sürümden eski bir sürüm kuruluyor."));
            }
        }
        if (!preview.warning.empty()) {
            ImGui::Dummy(ImVec2(0.0f, 4.0f));
            ImGui::PushStyleColor(ImGuiCol_Text, manifest.tier == Kplugin::Tier::KERNEL ? pal().danger : pal().textMuted);
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(preview.warning.c_str());
            ImGui::PopTextWrapPos();
            ImGui::PopStyleColor();
        }

        bool cancelled = false;
        const bool confirmed = DialogFrame::footer(preview.installed ? tr("Yeniden başlatınca yüklenir") : "",
                                                   preview.installed ? tr("Güncelle") : tr("Kur"), true, cancelled);
        if (confirmed) {
            const std::string installedId = manifest.id;
            const Kplugin::InstallResult result = Kplugin::PluginInstaller::install(preview);
            showStatus(result.message, !result.ok);
            refresh();
            if (result.ok) {
                // Yeni (ya da güncellenen) kullanıcı eklentisini seç.
                for (const PluginInfo& plugin : plugins) {
                    if (plugin.manifest.id == installedId && plugin.origin == Origin::USER) {
                        selectedId = installedId;
                        selectedFolder = utf8(plugin.folder);
                    }
                }
            }
            ImGui::CloseCurrentPopup();
        } else if (cancelled) {
            Kplugin::PluginInstaller::discard(preview);
            ImGui::CloseCurrentPopup();
        }
        DialogFrame::end();
    }

    if (uninstallRequested) {
        DialogFrame::open(UNINSTALL_ID);
        uninstallRequested = false;
    }
    if (DialogFrame::begin(UNINSTALL_ID, hostViewport, 460.0f)) {
        DialogFrame::header(Icon::Delete, tr("Eklentiyi kaldır"), tr("Klasörü Geri Dönüşüm Kutusu'na taşınır."));
        std::string name = uninstallId;
        for (const PluginInfo& plugin : plugins) {
            if (plugin.manifest.id == uninstallId && plugin.origin == Origin::USER) name = plugin.manifest.displayName();
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::Text(tr("\"%s\" kaldırılsın mı?"), name.c_str());
        ImGui::PushStyleColor(ImGuiCol_Text, pal().textMuted);
        ImGui::TextUnformatted(tr("Ayarları yeniden başlatınca kalkar. Projelerdeki ayarları silinmez: \"eklenti "
                               "bulunamadı\" olarak korunur, eklenti yeniden kurulunca çalışır."));
        ImGui::PopStyleColor();
        ImGui::PopTextWrapPos();

        bool cancelled = false;
        const bool confirmed = DialogFrame::footer("", tr("Kaldır"), true, cancelled, tr("Vazgeç"), true);
        if (confirmed) {
            const Kplugin::InstallResult result = Kplugin::PluginInstaller::uninstall(uninstallId);
            showStatus(result.message, !result.ok);
            refresh();
            ImGui::CloseCurrentPopup();
        } else if (cancelled) {
            ImGui::CloseCurrentPopup();
        }
        DialogFrame::end();
    }
}

} // namespace Kui
