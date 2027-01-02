#include "../include/PreferencesPanel.h"
#include "Platform/Locale.h"
#include "Theme/SircaWidgets.h"
#include "imgui.h"

#include "Cuda/GpuMemory.h"
#include "Dialogs/DialogFrame.h"
#include "Inference/ModelStore.h"
#include "Layers/ToolboxIconButton.h"
#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"
#include "Persistence/KvlcmSerializer.h"
#include "Plugins/PluginManagerView.h"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <cstring>
#include <cstdlib>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h> // ÖNCE windows.h GELMELİDİR!
#include <shellapi.h>
#endif

using Kcore::tr;

namespace Kivilcim {
    namespace UI {

        namespace {

            constexpr float LABEL_COLUMN = 190.0f;

            // Bölüm başlığı: Sırça imzasındaki vurgu renkli başlık.
            void sectionHeader(const char* title) {
                Kui::DialogFrame::sectionHeader(title);
            }

            // Sol sütunda ikincil renkte etiket; değer aynı satırda sağ sütundan başlar.
            void fieldLabel(const char* label) {
                ImGui::AlignTextToFramePadding();
                ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().textMuted);
                ImGui::TextUnformatted(label);
                ImGui::PopStyleColor();
                ImGui::SameLine(LABEL_COLUMN);
            }

            void infoRow(const char* label, const char* value) {
                fieldLabel(label);
                Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
                ImGui::TextUnformatted(value);
                Kui::SircaTheme::popFont();
            }

            void hintText(const char* text) {
                ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().textFaint);
                ImGui::TextWrapped("%s", text);
                ImGui::PopStyleColor();
            }

            constexpr std::size_t MEGABYTE = std::size_t{1} << 20;

            std::string memoryText(std::size_t bytes) {
                char text[32];
                const double megabytes = static_cast<double>(bytes) / MEGABYTE;
                if (megabytes < 1024.0) std::snprintf(text, sizeof(text), "%.0f MB", megabytes);
                else std::snprintf(text, sizeof(text), "%.1f GB", megabytes / 1024.0);
                return text;
            }

            // Bellek çubuğu: bizim payımız vurgu renginde, diğer programlarınki soluk; sınır ince bir çizgi.
            void memoryBar(const char* label, std::size_t ours, std::size_t others, std::size_t limit, std::size_t total,
                           const std::string& description) {
                const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
                fieldLabel(label);
                const float width = ImGui::GetContentRegionAvail().x;
                const float barHeight = 8.0f;
                const ImVec2 cursor = ImGui::GetCursorScreenPos();
                const ImVec2 start(cursor.x, cursor.y + (ImGui::GetFrameHeight() - barHeight) * 0.5f);
                ImDrawList* draw = ImGui::GetWindowDrawList();
                const auto position = [&](std::size_t bytes) {
                    return start.x + width * (total > 0 ? std::min(1.0f, static_cast<float>(static_cast<double>(bytes) / total)) : 0.0f);
                };
                const float end = start.y + barHeight, radius = barHeight * 0.5f;
                draw->AddRectFilled(start, ImVec2(start.x + width, end), Kui::SircaTheme::u32(palette.frameBg), radius);
                if (others > 0) draw->AddRectFilled(start, ImVec2(position(ours + others), end), Kui::SircaTheme::u32(palette.textFaint), radius);
                if (ours > 0) draw->AddRectFilled(start, ImVec2(std::max(position(ours), start.x + barHeight), end), Kui::SircaTheme::u32(palette.accent), radius);
                if (limit > 0 && limit < total) {
                    const float x = position(limit);
                    draw->AddLine(ImVec2(x, start.y - 4.0f), ImVec2(x, end + 4.0f), Kui::SircaTheme::u32(palette.text), 1.5f);
                }
                ImGui::Dummy(ImVec2(width, ImGui::GetFrameHeight()));
                ImGui::SetCursorPosX(LABEL_COLUMN);
                hintText(description.c_str());
            }

            // Klasör alanı: boşsa varsayılan. Değiştiyse true.
            bool folderField(const char* label, const char* id, std::string& path, const char* defaultHint, const char* pickerTitle) {
                bool changed = false;
                ImGui::PushID(id);
                char buffer[1024];
                std::snprintf(buffer, sizeof(buffer), "%s", path.c_str());
                fieldLabel(label);
                const float buttonWidth = 84.0f, defaultWidth = 100.0f, spacing = ImGui::GetStyle().ItemSpacing.x;
                ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - buttonWidth - defaultWidth - spacing * 2.0f);
                if (ImGui::InputTextWithHint("##Path", defaultHint, buffer, sizeof(buffer))) {
                    path = buffer;
                    changed = true;
                }
                ImGui::SameLine();
                if (Kui::DialogFrame::secondaryButton(tr("Seç…"), ImVec2(buttonWidth, ImGui::GetFrameHeight()))) {
                    if (const std::string picked = Kui::FileDialogs::pickFolder(path, pickerTitle); !picked.empty()) {
                        path = picked;
                        changed = true;
                    }
                }
                ImGui::SameLine();
                ImGui::BeginDisabled(path.empty());
                if (Kui::DialogFrame::secondaryButton(tr("Varsayılan"), ImVec2(defaultWidth, ImGui::GetFrameHeight()))) {
                    path.clear();
                    changed = true;
                }
                ImGui::EndDisabled();
                std::error_code error;
                if (!path.empty() && !std::filesystem::is_directory(Kui::FileDialogs::fromUtf8(path), error)) {
                    ImGui::SetCursorPosX(LABEL_COLUMN);
                    ImGui::TextColored(Kui::SircaTheme::palette().danger, tr("Klasör bulunamadı, varsayılan kullanılıyor."));
                }
                ImGui::PopID();
                return changed;
            }

        } // namespace

        PreferencesPanel::PreferencesPanel() = default;
        PreferencesPanel::~PreferencesPanel() = default;

        void PreferencesPanel::requestTab(int tab) {
            requestedTab = tab;
        }

        void PreferencesPanel::discardUnsaved(Kdata::PreferenceData& userPrefs) const {
            if (!userPrefs.isPreferencesChanged) return;
            userPrefs = savedPrefs;
            userPrefs.isPreferencesChanged = false;
        }

        void PreferencesPanel::renderModels() {
            sectionHeader(tr("Yapay zekâ modelleri"));
            hintText(tr("Programla gelmezler: ilk gerektiğinde sizin onayınızla bu bilgisayara iner ve burada çalışırlar. "
                        "Kaldırırsanız bir sonraki kullanımda yeniden indirilir."));
            ImGui::Dummy(ImVec2(0.0f, 4.0f));
            for (const Kinfer::ModelInfo* model : Kinfer::ModelStore::all()) {
                ImGui::PushID(model->file);
                fieldLabel(model == &Kinfer::ModelStore::subject() ? tr("Konu seçme, arka plan silme") : tr("Derinlik haritası"));
                const bool installed = Kinfer::ModelStore::installed(*model);
                constexpr float BUTTON_WIDTH = 100.0f;
                const float right = ImGui::GetContentRegionMax().x;
                ImGui::Text("%s  ·  %.0f MB", model->title, static_cast<double>(model->bytes) / 1e6);
                if (!installed) {
                    const char* const state = tr("İndirilmedi");
                    ImGui::SameLine(right - ImGui::CalcTextSize(state).x);
                    ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().textFaint);
                    ImGui::TextUnformatted(state);
                    ImGui::PopStyleColor();
                } else if (confirmedModel != model) {
                    ImGui::SameLine(right - BUTTON_WIDTH);
                    if (Kui::DialogFrame::secondaryButton(tr("Kaldır"), ImVec2(BUTTON_WIDTH, ImGui::GetFrameHeight()))) confirmedModel = model;
                } else {
                    ImGui::SameLine(right - BUTTON_WIDTH * 2.0f - ImGui::GetStyle().ItemSpacing.x);
                    if (Kui::DialogFrame::secondaryButton(tr("Vazgeç"), ImVec2(BUTTON_WIDTH, ImGui::GetFrameHeight()))) confirmedModel = nullptr;
                    ImGui::SameLine();
                    ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().danger);
                    if (Kui::DialogFrame::secondaryButton(tr("Evet, kaldır"), ImVec2(BUTTON_WIDTH, ImGui::GetFrameHeight()))) {
                        modelMessage.clear();
                        Kinfer::ModelStore::uninstall(*model, modelMessage);
                        confirmedModel = nullptr;
                    }
                    ImGui::PopStyleColor();
                }
                ImGui::PopID();
            }
            if (!modelMessage.empty()) ImGui::TextColored(Kui::SircaTheme::palette().danger, "%s", modelMessage.c_str());
        }

        void PreferencesPanel::render(bool& isOpen, Kdata::PreferenceData& userPrefs, ImGuiID hostViewportId) {
            if (isOpen && requestedTab >= 0) {
                activeTab = requestedTab;
                requestedTab = -1;
            }
            if (!isOpen) {
                if (wasOpen) discardUnsaved(userPrefs);   // çarktan kapatıldı
                wasOpen = false;
                return;
            }

            const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
            const ImGuiStyle& style = ImGui::GetStyle();

            // Pencere Boyutu ve Ortalama
            ImGui::SetNextWindowSize(ImVec2(820.0f, 620.0f), ImGuiCond_FirstUseEver);
            // Her açılışta açıldığı yüzeyin ortasına yerleşir. Başlangıç ekranında onun
            // içinde açılır; çalışma alanından açılınca kendi işletim sistemi penceresini
            // alır ve öne getirilir (çalışma alanının görünümüne kilitlenen pencere ikinci
            // karede odaksız ayrı bir pencereye taşınıp arkada kalıyordu).
            if (!wasOpen) {
                const ImGuiViewport* host = hostViewportId != 0 ? ImGui::FindViewportByID(hostViewportId) : nullptr;
                if (host == nullptr) host = ImGui::GetMainViewport();
                ownsViewport = host != ImGui::GetMainViewport();
                ImGui::SetNextWindowPos(host->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
                if (!ownsViewport) ImGui::SetNextWindowViewport(host->ID);
                pendingFocusFrames = 30;
                wasOpen = true;
                savedPrefs = userPrefs;
                optimizeMessage.clear();
                modelMessage.clear();
                confirmedModel = nullptr;
            }

            ImGuiWindowClass windowClass;
            if (ownsViewport) {
                windowClass.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge |
                                                       ImGuiViewportFlags_NoDecoration |
                                                       ImGuiViewportFlags_NoTaskBarIcon;
            }
            ImGui::SetNextWindowClass(&windowClass);

            // Başlık çubuğu yerine Sırça başlığı (pencere boş yerinden sürüklenir).
            const ImGuiWindowFlags windowFlags =
                ImGuiWindowFlags_NoDocking |
                ImGuiWindowFlags_NoCollapse |
                ImGuiWindowFlags_NoTitleBar |
                ImGuiWindowFlags_NoSavedSettings;

            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
            ImGui::PushStyleColor(ImGuiCol_Border, palette.panelOutline);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(22.0f, 18.0f));
            // Kendi işletim sistemi penceresinde köşeler yuvarlanmaz (köşeler siyah kalırdı).
            ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, ownsViewport ? 0.0f : 14.0f);

            ImGui::Begin("Ayarlar###KivilcimAyarlari", &isOpen, windowFlags);

            if (ImGui::IsWindowAppearing()) {
                ImGui::SetWindowFocus();
            }

            // Bulunduğu işletim sistemi penceresini öne getirir (pencere birkaç kare sonra oluşabilir).
            if (pendingFocusFrames > 0) {
                ImGuiViewport* viewport = ImGui::GetWindowViewport();
                const ImGuiPlatformIO& platformIO = ImGui::GetPlatformIO();
                if (viewport != nullptr && viewport->PlatformWindowCreated && platformIO.Platform_SetWindowFocus != nullptr) {
                    platformIO.Platform_SetWindowFocus(viewport);
                    pendingFocusFrames = 0;
                } else {
                    --pendingFocusFrames;
                }
            }

            // ==========================================
            // 1. SIRÇA ZEMİNİ VE BAŞLIK
            // ==========================================
            ImDrawList* drawList = ImGui::GetWindowDrawList();
            const ImVec2 winPos = ImGui::GetWindowPos();
            const ImVec2 winSize = ImGui::GetWindowSize();
            Kui::DialogFrame::drawBackdrop(drawList, winPos, ImVec2(winPos.x + winSize.x, winPos.y + winSize.y),
                                           ownsViewport ? 0.0f : 14.0f);

            if (Kui::DialogFrame::header(Icon::Settings, tr("Ayarlar"), tr("Uygulama, görünüm ve donanım tercihleri"),
                                         "##PreferencesClose")) {
                isOpen = false;
            }

            const char* const tabs[] = {tr("Merhaba"), tr("Genel"), tr("Performans"), tr("Konumlar"), tr("Eklentiler"), tr("Hakkında")};
            Kui::DialogFrame::segmented("##PreferencesTabs", &activeTab, tabs, 6);

            // ==========================================
            // 2. SEKMELİ YAPI
            // ==========================================
            bool isChanged = false;
            const float footerHeight = 34.0f + style.ItemSpacing.y * 3.0f + 16.0f;

            ImGui::BeginChild("PreferencesBody", ImVec2(0.0f, -footerHeight), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoBackground);

            {

                // ------------------------------------------
                // SEKME 0: MERHABA (Tanıtım & Donanım & Optimize)
                // ------------------------------------------
                if (activeTab == 0) {
                    ImGui::Dummy(ImVec2(0.0f, 10.0f));

                    Kui::SircaTheme::pushFont(Kui::FontRole::TITLE);
                    ImGui::TextUnformatted(tr("Kıvılcım Görüntü Motoruna hoş geldin"));
                    Kui::SircaTheme::popFont();
                    ImGui::Dummy(ImVec2(0.0f, 4.0f));

                    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
                    ImGui::TextWrapped(
                        tr("Bu yazılım, yüksek performanslı CUDA ve modern C++ mimarisiyle "
                        "geliştirilmiş yeni nesil bir görsel işleme ve katman yönetim motorudur. "
                        "Arka planda akıp giden likit shader, motorun grafik gücünü simgeler.")
                    );
                    ImGui::PopStyleColor();

                    ImGui::Dummy(ImVec2(0.0f, 6.0f));

                    // TIKLANABİLİR BAĞLANTI (LINK)
                    ImGui::PushStyleColor(ImGuiCol_Text, palette.accent);
                    ImGui::TextUnformatted(tr("GitHub deposunu ziyaret et  →"));
                    ImGui::PopStyleColor();
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                        const ImVec2 linkMin = ImGui::GetItemRectMin();
                        const ImVec2 linkMax = ImGui::GetItemRectMax();
                        drawList = ImGui::GetWindowDrawList();
                        drawList->AddLine(ImVec2(linkMin.x, linkMax.y), linkMax, Kui::SircaTheme::u32(palette.accent));
                        if (ImGui::IsItemClicked()) {
#ifdef _WIN32
                            ShellExecuteA(NULL, "open", "https://github.com/icanverse/CudaVisionEngine", NULL, NULL, SW_SHOWNORMAL);
#endif
                        }
                    }

                    // --- DONANIM LİSTELEME ---
                    sectionHeader(tr("Sistem donanımın"));

                    infoRow(tr("İşlemci (CPU)"), tr(userPrefs.hw_cpuModel).c_str());
                    infoRow(tr("Grafik kartı (GPU)"), tr(userPrefs.hw_gpuModel).c_str());

                    if (userPrefs.hw_cudaCores > 0) {
                        fieldLabel(tr("CUDA çekirdekleri"));
                        Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
                        ImGui::TextColored(palette.accent, tr("%d çekirdek"), userPrefs.hw_cudaCores);
                        Kui::SircaTheme::popFont();
                    }

                    fieldLabel(tr("Sistem belleği (RAM)"));
                    Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
                    ImGui::Text("%d MB", userPrefs.hw_totalRamMB);
                    Kui::SircaTheme::popFont();

                    fieldLabel(tr("Video belleği (VRAM)"));
                    Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
                    ImGui::Text("%d MB", userPrefs.hw_totalVramMB);
                    Kui::SircaTheme::popFont();

                    // --- OPTİMİZE BUTONU ---
                    ImGui::Dummy(ImVec2(0.0f, 12.0f));

                    if (ImGui::Button(tr("Sistemi optimize et"))) {
                        // Sınırlar şu anki boş belleğe göre: diğer programların kullandığı pay dışarıda kalır.
                        constexpr std::size_t STEP = 256, MINIMUM = 1024, SYSTEM_RESERVE = 4096;
                        const Kcore::GpuMemory::Usage memory = Kcore::GpuMemory::usage();
                        std::size_t available = 0;
                        const std::size_t system = Kcore::GpuMemory::systemMemory(&available) / MEGABYTE;
                        const std::size_t open = (available + memory.hostBytes) / MEGABYTE;
                        const std::size_t ram = std::min(system / 2, open > SYSTEM_RESERVE ? open - SYSTEM_RESERVE : 0);
                        const std::size_t vram = std::min(memory.deviceTotal, memory.deviceFree + memory.deviceBytes) / MEGABYTE;
                        userPrefs.ram_limit = static_cast<int>(std::max(ram / STEP * STEP, MINIMUM));
                        userPrefs.vram_limit = static_cast<int>(std::max(vram / STEP * STEP, MINIMUM));
                        if (userPrefs.hw_cudaCores > 0) {
                            userPrefs.enableHardwareAcceleration = true;
                            userPrefs.enableHardwareCuda = true;
                        }
                        userPrefs.enableSharedMemory = true;
                        optimizeMessage = tr("Boş belleğe göre ayarlandı: VRAM sınırı ") + memoryText(userPrefs.vram_limit * MEGABYTE) +
                                          tr(", ek bellek sınırı ") + memoryText(userPrefs.ram_limit * MEGABYTE) + ".";
                        isChanged = true;
                    }
                    ImGui::SetItemTooltip(tr("VRAM ve ek bellek sınırlarını şu an boş olan belleğe göre seçer."));
                    if (!optimizeMessage.empty()) hintText(optimizeMessage.c_str());

                }

                // ------------------------------------------
                // SEKME 1: GENEL VE KULLANICI AYARLARI
                // ------------------------------------------
                if (activeTab == 1) {
                    sectionHeader(tr("Kullanıcı bilgileri"));

                    char nameBuf[128];
                    strncpy(nameBuf, userPrefs.userName.c_str(), sizeof(nameBuf));
                    nameBuf[sizeof(nameBuf) - 1] = '\0';
                    fieldLabel(tr("Kullanıcı adı"));
                    ImGui::SetNextItemWidth(260.0f);
                    if (ImGui::InputText("##UserName", nameBuf, sizeof(nameBuf))) {
                        userPrefs.userName = std::string(nameBuf);
                        isChanged = true;
                    }

                    const char* langs[] = { tr("Türkçe (tr_TR)"), "English (en_US)" };
                    int currentLangIdx = (userPrefs.language == "tr_TR") ? 0 : 1;
                    fieldLabel(tr("Arayüz dili"));
                    ImGui::SetNextItemWidth(200.0f);
                    if (ImGui::Combo("##Language", &currentLangIdx, langs, IM_ARRAYSIZE(langs))) {
                        userPrefs.language = (currentLangIdx == 0) ? "tr_TR" : "en_US";
                        isChanged = true;
                    }

                    sectionHeader(tr("Görünüm"));

                    fieldLabel(tr("Tema"));
                    int themeIdx = (userPrefs.theme == Kdata::UITheme::LIGHT) ? 1 : 0;
                    if (ImGui::RadioButton(tr("Koyu"), &themeIdx, 0)) isChanged = true;
                    ImGui::SameLine(0.0f, 16.0f);
                    if (ImGui::RadioButton(tr("Açık"), &themeIdx, 1)) isChanged = true;
                    userPrefs.theme = (themeIdx == 1) ? Kdata::UITheme::LIGHT : Kdata::UITheme::DARK;

                    fieldLabel(tr("Arayüz boyutu"));
                    const char* const interfaceSizes[] = {tr("Sıkı"), tr("Orta"), tr("Büyük")};
                    if (Kui::DialogFrame::segmented("##InterfaceSize", &userPrefs.interfaceSize, interfaceSizes, 3, 260.0f)) {
                        isChanged = true;
                    }

                    sectionHeader(tr("Betik"));
                    fieldLabel(tr("Komut dili"));
                    const char* const scriptLanguages[] = {tr("Türkçe"), "English"};
                    if (Kui::DialogFrame::segmented("##ScriptLanguage", &userPrefs.scriptLanguage, scriptLanguages, 2, 220.0f)) {
                        isChanged = true;
                    }
                    hintText(tr("Betik düzenleyicinin önerileri ve ürettiği kod bu dilde olur; iki dil de her zaman çalışır."));

                    sectionHeader(tr("Motor ve otomatik kayıt"));

                    if (Kui::SircaWidgets::toggle(tr("Otomatik kayıt"), &userPrefs.enableAutoSave)) isChanged = true;

                    if (userPrefs.enableAutoSave) {
                        fieldLabel(tr("Kayıt aralığı"));
                        ImGui::SetNextItemWidth(220.0f);
                        if (Kui::SircaWidgets::sliderInt("##AutoSaveInterval", &userPrefs.autoSaveIntervalMinutes, 1, 60, tr("%d dakika"))) isChanged = true;
                    }
                    hintText(tr("Kaydedilmemiş çalışmanın ayrı bir kurtarma kopyası yazılır, projenin kaydı değişmez. "
                             "Program beklenmedik biçimde kapanırsa bir sonraki açılışta önerilir."));

                    sectionHeader(tr("Hata günlüğü"));
                    if (Kui::DialogFrame::secondaryButton(tr("Günlük klasörünü aç"), ImVec2(180.0f, 32.0f))) {
                        Kui::FileDialogs::revealInExplorer(Kui::AppPaths::utf8(Kui::AppPaths::logDirectory()));
                    }
                    hintText(tr("Sorun bildirirken en yeni günlük dosyasını ekleyin. Günlükler yalnızca bu bilgisayarda durur; "
                             "açtığınız dosyaların adlarını içerir."));

                }

                // ------------------------------------------
                // SEKME 2: DONANIM VE PERFORMANS
                // ------------------------------------------
                if (activeTab == 2) {
                    sectionHeader(tr("Donanım hızlandırması"));

                    if (Kui::SircaWidgets::toggle(tr("Donanım hızlandırması kullan"), &userPrefs.enableHardwareAcceleration)) isChanged = true;
                    ImGui::SetItemTooltip(tr("Ekran kartı (GPU) üzerinden işlem yapılmasını sağlar."));

                    if (userPrefs.enableHardwareAcceleration) {
                        ImGui::Indent(24.0f);
                        if (Kui::SircaWidgets::toggle(tr("NVIDIA CUDA motoru"), &userPrefs.enableHardwareCuda)) isChanged = true;
                        ImGui::SameLine(0.0f, 12.0f);
                        ImGui::AlignTextToFramePadding();
                        hintText(tr("Kapatma henüz mevcut değil, motor hep CUDA ile çalışır."));
                        if (Kui::SircaWidgets::toggle(tr("OpenCL motoru"), &userPrefs.enableHardwareOpenCL)) isChanged = true;
                        ImGui::SameLine(0.0f, 12.0f);
                        ImGui::AlignTextToFramePadding();
                        hintText(tr("Henüz mevcut değil."));
                        ImGui::Unindent(24.0f);
                    } else {
                        userPrefs.enableHardwareCPU = true;
                        ImGui::Indent(24.0f);
                        hintText(tr("CPU modu henüz mevcut değil, motor CUDA ile çalışmayı sürdürür."));
                        ImGui::Unindent(24.0f);
                    }

                    sectionHeader(tr("Bellek"));

                    const Kcore::GpuMemory::Usage memory = Kcore::GpuMemory::usage();
                    const std::size_t inUse = memory.deviceTotal - std::min(memory.deviceTotal, memory.deviceFree);
                    const std::size_t others = inUse > memory.deviceBytes ? inUse - memory.deviceBytes : 0;
                    const std::size_t systemTotal = Kcore::GpuMemory::systemMemory();
                    memoryBar("VRAM", memory.deviceBytes, others, memory.deviceLimit, memory.deviceTotal,
                              tr("Sırça ") + memoryText(memory.deviceBytes) + tr("  ·  diğer ") + memoryText(others) + tr("  ·  toplam ") +
                                  memoryText(memory.deviceTotal));
                    memoryBar(tr("Ek bellek (RAM)"), memory.hostBytes, 0, memory.hostLimit, systemTotal,
                              userPrefs.enableSharedMemory ? tr("Sırça ") + memoryText(memory.hostBytes) + tr("  ·  sınır ") + memoryText(memory.hostLimit) +
                                                                 tr("  ·  sistemde ") + memoryText(systemTotal)
                                                           : std::string(tr("Kapalı")));

                    ImGui::Dummy(ImVec2(0.0f, 4.0f));
                    const int maxVram = std::max(1024, memory.deviceTotal > 0 ? static_cast<int>(memory.deviceTotal / MEGABYTE) : userPrefs.hw_totalVramMB);
                    const int maxRam = std::max(2048, static_cast<int>(systemTotal / MEGABYTE) * 3 / 4);
                    fieldLabel(tr("VRAM sınırı"));
                    ImGui::SetNextItemWidth(320.0f);
                    if (Kui::SircaWidgets::sliderInt("##VramLimit", &userPrefs.vram_limit, 512, maxVram, "%d MB")) isChanged = true;

                    if (Kui::SircaWidgets::toggle(tr("Ek bellek kullan"), &userPrefs.enableSharedMemory)) isChanged = true;
                    if (userPrefs.enableSharedMemory) {
                        fieldLabel(tr("Ek bellek sınırı"));
                        ImGui::SetNextItemWidth(320.0f);
                        if (Kui::SircaWidgets::sliderInt("##RamLimit", &userPrefs.ram_limit, 1024, maxRam, "%d MB")) isChanged = true;
                    }
                    hintText(userPrefs.enableSharedMemory
                                 ? tr("VRAM azalınca geri alma adımları ve gizli katmanlar sistem RAM'ine iner, gerekince geri döner. "
                                   "VRAM tamamen dolarsa işlemler RAM'den sürer: yavaşlar ama durmaz.")
                                 : tr("Kapalıyken VRAM azalınca en eski geri alma adımları silinir."));

                }

                // ------------------------------------------
                // SEKME 3: DOSYA YOLLARI VE YÖNETİM
                // ------------------------------------------
                if (activeTab == 3) {
                    sectionHeader(tr("Önbellek ve çıktı"));

                    if (folderField(tr("Önbellek klasörü"), "CachePath", userPrefs.cache_path, tr("Kullanıcı klasörü"), tr("Önbellek klasörünü seçin"))) isChanged = true;
                    hintText(tr("Kütüphanedeki küçük resimler burada saklanır; silinirse yeniden üretilir."));
                    if (folderField(tr("Dışa aktarma klasörü"), "ExportPath", userPrefs.default_export_path, tr("Resimler"), tr("Varsayılan dışa aktarma klasörünü seçin"))) isChanged = true;
                    hintText(tr("Dışa aktar penceresi bu klasörle açılır."));

                    ImGui::Dummy(ImVec2(0.0f, 6.0f));
                    hintText(tr("Kütüphane ve tercih dosyaları kullanıcı klasöründe tutulur:"));
                    const std::string dataDirectory = Kui::FileDialogs::locationOnDisk(Kui::AppPaths::utf8(Kui::AppPaths::dataDirectory()));
                    hintText(dataDirectory.c_str());

                    renderModels();

                }

                // ------------------------------------------
                // SEKME 4: EKLENTİLER (karşılama ekranındakiyle aynı görünüm)
                // ------------------------------------------
                if (activeTab == PLUGINS_TAB) {
                    ImGui::Dummy(ImVec2(0.0f, 6.0f));
                    Kui::PluginManagerView& plugins = Kui::PluginManagerView::instance();
                    plugins.renderActions();
                    ImGui::Dummy(ImVec2(0.0f, 6.0f));
                    plugins.render(ImGui::GetContentRegionAvail().x > 700.0f);
                }

                // ------------------------------------------
                // SEKME 5: HAKKINDA (sürüm, lisanslar)
                // ------------------------------------------
                if (activeTab == ABOUT_TAB) about.render(userPrefs);

            }

            ImGui::EndChild();

            if (isChanged) {
                userPrefs.isPreferencesChanged = true;
            }

            // ==========================================
            // 3. ALT ÇUBUK: İPTAL / KAYDET
            // ==========================================
            bool cancelled = false;
            const bool saved = Kui::DialogFrame::footer(userPrefs.isPreferencesChanged ? tr("Kaydedilmemiş değişiklikler var") : "",
                                                        tr("Kaydet"), true, cancelled, tr("İptal"));
            if (saved) {
                std::vector<Kdata::PreferenceData> prefsToSave = { userPrefs };
                Kivilcim::KvlcmSerializer::savePreferences(".kvlcm-user-pref", Kui::AppPaths::preferencesFile(), prefsToSave);
                userPrefs.isPreferencesChanged = false;
                isOpen = false;
            } else if (cancelled) {
                isOpen = false;
            }
            // Ayarlar değiştikçe uygulanır; kaydetmeden kapatınca açılıştaki hâle döner.
            if (!isOpen) {
                if (!saved) discardUnsaved(userPrefs);
                wasOpen = false;
            }

            ImGui::End();
            ImGui::PopStyleVar(3);
            ImGui::PopStyleColor(2);
        }

    }
}
