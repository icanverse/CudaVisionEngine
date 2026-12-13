#include "../include/PreferencesPanel.h"
#include "imgui.h"

#include "../../kivilcim-graphics/include/Shaders/LiquidShader.cuh"
#include "Layers/ToolboxIconButton.h"
#include "Persistence/AppPaths.h"
#include "Persistence/KvlcmSerializer.h"
#include "Theme/SircaTheme.h"

#include <cfloat>
#include <cstring>
#include <cstdlib>
#include <string>

#ifdef _WIN32
#include <windows.h> // ÖNCE windows.h GELMELİDİR!
#include <shellapi.h>
#endif

namespace Kivilcim {
    namespace UI {

        namespace {

            constexpr float LABEL_COLUMN = 190.0f;

            // Bölüm başlığı: vurgu renginde, altında ince çizgi.
            void sectionHeader(const char* title) {
                ImGui::Dummy(ImVec2(0.0f, 6.0f));
                Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
                ImGui::PushStyleColor(ImGuiCol_Text, Kui::SircaTheme::palette().accent);
                ImGui::TextUnformatted(title);
                ImGui::PopStyleColor();
                Kui::SircaTheme::popFont();
                ImGui::Separator();
                ImGui::Dummy(ImVec2(0.0f, 4.0f));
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

        } // namespace

        PreferencesPanel::PreferencesPanel() {
            // Shader dokusu pencere ilk açıldığında oluşturulur.
            bgShaderTexture = nullptr;
            flowTime = 0.0f;
        }

        PreferencesPanel::~PreferencesPanel() {
            if (bgShaderTexture) {
                delete bgShaderTexture;
                bgShaderTexture = nullptr;
            }
        }

        void PreferencesPanel::render(bool& isOpen, Kdata::PreferenceData& userPrefs, ImGuiID hostViewportId) {
            if (!isOpen) {
                wasOpen = false;
                return;
            }

            if (bgShaderTexture == nullptr) {
                bgShaderTexture = new CudaDynamicTexture(512, 288);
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
            }

            ImGuiWindowClass windowClass;
            if (ownsViewport) {
                windowClass.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge |
                                                       ImGuiViewportFlags_NoDecoration |
                                                       ImGuiViewportFlags_NoTaskBarIcon;
            }
            ImGui::SetNextWindowClass(&windowClass);

            const ImGuiWindowFlags windowFlags =
                ImGuiWindowFlags_NoDocking |
                ImGuiWindowFlags_NoCollapse |
                ImGuiWindowFlags_NoSavedSettings;

            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
            ImGui::PushStyleColor(ImGuiCol_Border, palette.panelOutline);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(22.0f, 14.0f));
            // Kendi işletim sistemi penceresinde köşeler yuvarlanmaz (köşeler siyah kalırdı).
            ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding,
                                ownsViewport ? 0.0f : ImGui::GetStyle().WindowRounding);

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
            // 1. CANLI LİKİT SHADER ARKA PLAN ÇİZİMİ
            // ==========================================
            ImDrawList* drawList = ImGui::GetWindowDrawList();

            flowTime += ImGui::GetIO().DeltaTime * 1.8f;

            cudaSurfaceObject_t surface = bgShaderTexture->map();

            Kivilcim::Shaders::launchLiquidFlowShader(
                surface,
                bgShaderTexture->getWidth(),
                bgShaderTexture->getHeight(),
                flowTime,
                1.75f,
                2.2f,
                make_float3(0.85f, 0.45f, 0.0f)
            );

            bgShaderTexture->unmap();

            const ImVec2 winPos = ImGui::GetWindowPos();
            const ImVec2 winSize = ImGui::GetWindowSize();
            const ImVec2 winMax(winPos.x + winSize.x, winPos.y + winSize.y);

            drawList->AddImageRounded(
                (ImTextureID)(intptr_t)bgShaderTexture->getTextureID(),
                winPos, winMax,
                ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f),
                IM_COL32_WHITE, style.WindowRounding
            );

            // Metnin okunması için temaya göre örtü: shader hissedilir ama kontrastı yutmaz.
            const ImVec4 scrim = Kui::SircaTheme::withAlpha(palette.shaderScrim,
                                                            Kui::SircaTheme::mode() == Kdata::UITheme::LIGHT ? 0.90f : 0.86f);
            drawList->AddRectFilled(winPos, winMax, Kui::SircaTheme::u32(scrim), style.WindowRounding);

            // ==========================================
            // 2. SEKMELİ YAPI
            // ==========================================
            bool isChanged = false;
            const float footerHeight = ImGui::GetFrameHeight() + style.ItemSpacing.y * 2.0f + 14.0f;

            ImGui::BeginChild("PreferencesBody", ImVec2(0.0f, -footerHeight), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoBackground);

            Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
            const bool tabBarOpen = ImGui::BeginTabBar("PreferencesTabs");
            Kui::SircaTheme::popFont();

            if (tabBarOpen) {

                // ------------------------------------------
                // SEKME 0: MERHABA (Hakkında & Donanım & Optimize)
                // ------------------------------------------
                if (ImGui::BeginTabItem(" Merhaba ")) {
                    ImGui::Dummy(ImVec2(0.0f, 10.0f));

                    Kui::SircaTheme::pushFont(Kui::FontRole::TITLE);
                    ImGui::TextUnformatted("Kıvılcım Görüntü Motoruna hoş geldin");
                    Kui::SircaTheme::popFont();
                    ImGui::Dummy(ImVec2(0.0f, 4.0f));

                    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
                    ImGui::TextWrapped(
                        "Bu yazılım, yüksek performanslı CUDA ve modern C++ mimarisiyle "
                        "geliştirilmiş yeni nesil bir görsel işleme ve katman yönetim motorudur. "
                        "Arka planda akıp giden likit shader, motorun grafik gücünü simgeler."
                    );
                    ImGui::PopStyleColor();

                    ImGui::Dummy(ImVec2(0.0f, 6.0f));

                    // TIKLANABİLİR BAĞLANTI (LINK)
                    ImGui::PushStyleColor(ImGuiCol_Text, palette.accent);
                    ImGui::TextUnformatted("GitHub deposunu ziyaret et  →");
                    ImGui::PopStyleColor();
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                        const ImVec2 linkMin = ImGui::GetItemRectMin();
                        const ImVec2 linkMax = ImGui::GetItemRectMax();
                        drawList = ImGui::GetWindowDrawList();
                        drawList->AddLine(ImVec2(linkMin.x, linkMax.y), linkMax, Kui::SircaTheme::u32(palette.accent));
                        if (ImGui::IsItemClicked()) {
#ifdef _WIN32
                            ShellExecuteA(NULL, "open", "https://github.com", NULL, NULL, SW_SHOWNORMAL);
#endif
                        }
                    }

                    // --- DONANIM LİSTELEME ---
                    sectionHeader("Sistem donanımın");

                    infoRow("İşlemci (CPU)", userPrefs.hw_cpuModel.c_str());
                    infoRow("Grafik kartı (GPU)", userPrefs.hw_gpuModel.c_str());

                    if (userPrefs.hw_cudaCores > 0) {
                        fieldLabel("CUDA çekirdekleri");
                        Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
                        ImGui::TextColored(palette.accent, "%d çekirdek", userPrefs.hw_cudaCores);
                        Kui::SircaTheme::popFont();
                    }

                    fieldLabel("Sistem belleği (RAM)");
                    Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
                    ImGui::Text("%d MB", userPrefs.hw_totalRamMB);
                    Kui::SircaTheme::popFont();

                    fieldLabel("Video belleği (VRAM)");
                    Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
                    ImGui::Text("%d MB", userPrefs.hw_totalVramMB);
                    Kui::SircaTheme::popFont();

                    // --- OPTİMİZE BUTONU ---
                    ImGui::Dummy(ImVec2(0.0f, 12.0f));

                    if (ImGui::Button("Sistemi optimize et")) {
                        // RAM Limitini sistemin yarısına çek
                        userPrefs.ram_limit = (userPrefs.hw_totalRamMB > 0) ? (userPrefs.hw_totalRamMB / 2) : 8192;

                        // VRAM Limitini sahip olunan tüm ayrılmış belleğe eşitle
                        userPrefs.vram_limit = (userPrefs.hw_totalVramMB > 0) ? userPrefs.hw_totalVramMB : 4096;

                        // CUDA varsa motorları aktifleştir
                        if (userPrefs.hw_cudaCores > 0) {
                            userPrefs.enableHardwareAcceleration = true;
                            userPrefs.enableHardwareCuda = true;
                        }

                        userPrefs.enableSharedMemory = true;
                        isChanged = true;
                    }
                    ImGui::SetItemTooltip("Donanımını analiz ederek bellek ve ivmelendirme ayarlarını en yüksek performansa ayarlar.");

                    ImGui::EndTabItem();
                }

                // ------------------------------------------
                // SEKME 1: GENEL VE KULLANICI AYARLARI
                // ------------------------------------------
                if (ImGui::BeginTabItem(" Genel ")) {
                    sectionHeader("Kullanıcı bilgileri");

                    char nameBuf[128];
                    strncpy(nameBuf, userPrefs.userName.c_str(), sizeof(nameBuf));
                    nameBuf[sizeof(nameBuf) - 1] = '\0';
                    fieldLabel("Kullanıcı adı");
                    ImGui::SetNextItemWidth(260.0f);
                    if (ImGui::InputText("##UserName", nameBuf, sizeof(nameBuf))) {
                        userPrefs.userName = std::string(nameBuf);
                        isChanged = true;
                    }

                    const char* langs[] = { "Türkçe (tr_TR)", "English (en_US)" };
                    int currentLangIdx = (userPrefs.language == "tr_TR") ? 0 : 1;
                    fieldLabel("Arayüz dili");
                    ImGui::SetNextItemWidth(200.0f);
                    if (ImGui::Combo("##Language", &currentLangIdx, langs, IM_ARRAYSIZE(langs))) {
                        userPrefs.language = (currentLangIdx == 0) ? "tr_TR" : "en_US";
                        isChanged = true;
                    }

                    sectionHeader("Görünüm");

                    fieldLabel("Tema");
                    int themeIdx = (userPrefs.theme == Kdata::UITheme::LIGHT) ? 1 : 0;
                    if (ImGui::RadioButton("Koyu", &themeIdx, 0)) isChanged = true;
                    ImGui::SameLine(0.0f, 16.0f);
                    if (ImGui::RadioButton("Açık", &themeIdx, 1)) isChanged = true;
                    userPrefs.theme = (themeIdx == 1) ? Kdata::UITheme::LIGHT : Kdata::UITheme::DARK;

                    sectionHeader("Motor ve otomatik kayıt");

                    if (ImGui::Checkbox("Otomatik kayıt", &userPrefs.enableAutoSave)) isChanged = true;

                    if (userPrefs.enableAutoSave) {
                        fieldLabel("Kayıt aralığı");
                        ImGui::SetNextItemWidth(220.0f);
                        if (ImGui::SliderInt("##AutoSaveInterval", &userPrefs.autoSaveIntervalMinutes, 1, 60, "%d dakika")) isChanged = true;
                    }

                    ImGui::EndTabItem();
                }

                // ------------------------------------------
                // SEKME 2: DONANIM VE PERFORMANS
                // ------------------------------------------
                if (ImGui::BeginTabItem(" Performans ")) {
                    sectionHeader("Donanım hızlandırması");

                    if (ImGui::Checkbox("Donanım hızlandırması kullan", &userPrefs.enableHardwareAcceleration)) isChanged = true;
                    ImGui::SetItemTooltip("Ekran kartı (GPU) üzerinden işlem yapılmasını sağlar.");

                    if (userPrefs.enableHardwareAcceleration) {
                        ImGui::Indent(24.0f);
                        if (ImGui::Checkbox("NVIDIA CUDA motoru", &userPrefs.enableHardwareCuda)) isChanged = true;
                        if (ImGui::Checkbox("OpenCL motoru", &userPrefs.enableHardwareOpenCL)) isChanged = true;
                        ImGui::Unindent(24.0f);
                    } else {
                        userPrefs.enableHardwareCPU = true;
                        ImGui::Indent(24.0f);
                        hintText("Yalnızca CPU modu aktif (yavaş işlem).");
                        ImGui::Unindent(24.0f);
                    }

                    sectionHeader("Bellek yönetimi ve sınırlar");

                    if (ImGui::Checkbox("Paylaşımlı bellek (shared memory) kullan", &userPrefs.enableSharedMemory)) isChanged = true;

                    ImGui::Dummy(ImVec2(0.0f, 4.0f));
                    fieldLabel("Sistem RAM sınırı");
                    ImGui::SetNextItemWidth(320.0f);
                    if (ImGui::SliderInt("##RamLimit", &userPrefs.ram_limit, 1024, 65536, "%d MB")) isChanged = true;

                    fieldLabel("VRAM sınırı");
                    ImGui::SetNextItemWidth(320.0f);
                    if (ImGui::SliderInt("##VramLimit", &userPrefs.vram_limit, 512, 32768, "%d MB")) isChanged = true;

                    ImGui::EndTabItem();
                }

                // ------------------------------------------
                // SEKME 3: DOSYA YOLLARI VE YÖNETİM
                // ------------------------------------------
                if (ImGui::BeginTabItem(" Konumlar ")) {
                    sectionHeader("Önbellek ve çıktı");

                    char cacheBuf[512];
                    strncpy(cacheBuf, userPrefs.cache_path.c_str(), sizeof(cacheBuf));
                    cacheBuf[sizeof(cacheBuf) - 1] = '\0';
                    fieldLabel("Önbellek klasörü");
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    if (ImGui::InputText("##CachePath", cacheBuf, sizeof(cacheBuf))) {
                        userPrefs.cache_path = std::string(cacheBuf);
                        isChanged = true;
                    }

                    char exportBuf[512];
                    strncpy(exportBuf, userPrefs.default_export_path.c_str(), sizeof(exportBuf));
                    exportBuf[sizeof(exportBuf) - 1] = '\0';
                    fieldLabel("Varsayılan dışa aktarma");
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    if (ImGui::InputText("##ExportPath", exportBuf, sizeof(exportBuf))) {
                        userPrefs.default_export_path = std::string(exportBuf);
                        isChanged = true;
                    }

                    ImGui::Dummy(ImVec2(0.0f, 6.0f));
                    hintText("Kütüphane ve tercih dosyaları kullanıcı klasöründe tutulur:");
                    const std::string dataDirectory = Kui::AppPaths::dataDirectory().string();
                    hintText(dataDirectory.c_str());

                    ImGui::EndTabItem();
                }

                ImGui::EndTabBar();
            }

            ImGui::EndChild();

            if (isChanged) {
                userPrefs.isPreferencesChanged = true;
            }

            // ==========================================
            // 3. KAYDET VE KAPAT BUTONLARI
            // ==========================================
            ImGui::Separator();
            ImGui::Dummy(ImVec2(0.0f, 4.0f));

            const float buttonWidth = 104.0f;
            ImGui::SetCursorPosX(ImGui::GetContentRegionMax().x - buttonWidth * 2.0f - style.ItemSpacing.x);

            if (ImGui::Button("İptal", ImVec2(buttonWidth, 0.0f))) {
                isOpen = false;
            }

            ImGui::SameLine();

            ImGui::PushStyleColor(ImGuiCol_Button, palette.accent);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.accentHover);
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, palette.accentActive);
            ImGui::PushStyleColor(ImGuiCol_Text, palette.onAccent);
            ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
            Kui::SircaTheme::pushFont(Kui::FontRole::MEDIUM);
            if (ImGui::Button("Kaydet", ImVec2(buttonWidth, 0.0f))) {
                std::vector<Kdata::PreferenceData> prefsToSave = { userPrefs };
                Kivilcim::KvlcmSerializer::savePreferences(".kvlcm-user-pref", Kui::AppPaths::preferencesFile(), prefsToSave);

                userPrefs.isPreferencesChanged = false;
                isOpen = false;
            }
            Kui::SircaTheme::popFont();
            ImGui::PopStyleColor(5);

            ImGui::End();
            ImGui::PopStyleVar(3);
            ImGui::PopStyleColor(2);
        }

    }
}
