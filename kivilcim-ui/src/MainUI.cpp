#include "MainUI.h"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "TextureUtility/TextureUtility.h"
#include <iostream>

#include "AssetsManager/IconManager.h"
#include "Cuda/HardwareDetector.h"
#include "Persistence/AppPaths.h"
#include "Theme/SircaTheme.h"
#include "Persistence/KvlcmSerializer.h"
#include "TextureUtility/CudaDynamicTexture.cuh"

MainUI::MainUI(GLFWwindow* window) : windowHandle(window), logoTextureId(0), logFont(nullptr) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();

    ImGuiIO& io = ImGui::GetIO(); (void)io;

    // Fontlar ve stil SircaTheme'de toplanir (Inter 18pt Regular / Medium / SemiBold).
    Kui::SircaTheme::loadFonts();
    logFont = Kui::SircaTheme::font(Kui::FontRole::SMALL);

    ImGui_ImplGlfw_InitForOpenGL(windowHandle, true);
    ImGui_ImplOpenGL3_Init("#version 130");

    IconManager::initialize();

    logoTextureId = TextureUtility::loadTextureFromFile("lib-assets/logo.png");

    // ==========================================
    // AKILLI DONANIM TESPİTİ VE AYAR YÜKLEME
    // ==========================================
    const std::string prefPath = Kui::AppPaths::preferencesFile();
    Kui::AppPaths::migrateLegacyFile(Kui::AppPaths::legacyDesktopFile("user_prefs.kvlcm-user-pref"), prefPath);

    // Önce diskten ayarları okumayı deniyoruz[cite: 17]
    if (!Kivilcim::KvlcmSerializer::loadPreferences(prefPath, userPrefs)) {
        std::cout << "[Sirca UI] Ayar dosyasi bulunamadi. Ilk calistirma icin donanim taraniyor...\n";

        // Donanımı sadece bu ilk açılışta tarıyoruz[cite: 17]
        Kcore::HardwareInfoData hwInfo = Kcore::HardwareDetector::inspectSystem(windowHandle);

        // Sisteme özel optimum ayarları (RAM/VRAM limitlerini) belirliyoruz[cite: 17]
        userPrefs.ram_limit = static_cast<int>(hwInfo.totalSysRAM / 2); // Sistemin yarısı[cite: 17]

        if (hwInfo.dedicatedVRAM > 0) {
            userPrefs.vram_limit = static_cast<int>(hwInfo.dedicatedVRAM);
        } else {
            userPrefs.vram_limit = 4096; // Güvenli varsayılan[cite: 17]
        }

        userPrefs.enableHardwareAcceleration = hwInfo.cudaAvailable;
        userPrefs.enableHardwareCuda = hwInfo.cudaAvailable;

        // ==========================================
        // DONANIM BİLGİLERİNİ ÖNBELLEĞE YAZ
        // ==========================================
        userPrefs.hw_cpuModel = hwInfo.cpuModel;
        userPrefs.hw_gpuModel = hwInfo.gpuModel;
        userPrefs.hw_totalRamMB = static_cast<int>(hwInfo.totalSysRAM);
        userPrefs.hw_totalVramMB = static_cast<int>(hwInfo.dedicatedVRAM);

        // Eğer CUDA varsa ilk cihazın çekirdek sayısını alalım
        if (hwInfo.cudaAvailable && !hwInfo.cudaDevices.empty()) {
            userPrefs.hw_cudaCores = hwInfo.cudaDevices[0].totalCudaCores;
        } else {
            userPrefs.hw_cudaCores = 0;
        }

        userPrefs.isPreferencesChanged = true;

        // Tarama bittikten sonra bu ideal ayarları diske kaydediyoruz ki bir daha tarama yapmasın[cite: 17]
        std::vector<Kdata::PreferenceData> prefsToSave = { userPrefs };
        Kivilcim::KvlcmSerializer::savePreferences(".kvlcm-user-pref", prefPath, prefsToSave);

        std::cout << "[Sirca UI] Donanim tespit edildi ve optimum ayarlar kaydedildi.\n";
    } else {
        std::cout << "[Sirca UI] Ayarlar diskten basariyla yuklendi.\n";
    }

    // Kayitli tema tercihi baslangic ekranina uygulanir.
    Kui::SircaTheme::apply(userPrefs.theme, Kui::ThemeSurface::WELCOME);

    // ==========================================
    // SİNYAL KÖPRÜLERİ (CALLBACKS)
    // ==========================================

    // Yeni proje: kutuphaneye eklenir ve ayrica cift tiklamaya gerek kalmadan hemen acilir.
    rightPanel.setOnProjectCreatedCallback([this](const Kdata::ProjectData& newProjectData) {
        const int projectId = leftPanel.addProjectToStack(newProjectData);
        leftPanel.saveWorkspace();
        openProject(projectId);
    });

    // Kart, "Ac" butonu veya Enter ile acma istegi
    leftPanel.setOnProjectOpenRequestedCallback([this](int projectId) {
        openProject(projectId);
    });

    // "Görsel aç": form doldurmadan gorselden proje
    leftPanel.setOnQuickOpenRequestedCallback([this]() {
        rightPanel.openImageDialogAndCreate();
    });

    // ÇALIŞMA ALANINDAN "ANA EKRANA DÖN" SİNYALİ
    workspaceUI.setOnCloseCallback([this]() {
        closeWorkspace();
    });

    rightPanel.setDefaultSaveDirectory(Kui::AppPaths::defaultProjectsDirectory());

    Kui::AppPaths::migrateLegacyFile(
        Kui::AppPaths::legacyDesktopFile("sirca_workspace.kvlcm-project-library"),
        Kui::AppPaths::libraryFile()
    );
    leftPanel.loadWorkspace();

    // Ekrana birakilan dosyalar (ImGui GLFW backend'i drop callback'i kullanmaz)
    glfwSetDropCallback(windowHandle, &MainUI::onFilesDropped);
}

MainUI::~MainUI() {
    leftPanel.saveWorkspace();
    closeWorkspace();

    if (logoTextureId != 0) {
        glDeleteTextures(1, &logoTextureId);
    }

    IconManager::shutdown();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

// =====================================================================
// PROJE ACMA / KAPATMA
// =====================================================================

void MainUI::openProject(int projectId) {
    Kdata::ProjectData* project = leftPanel.getProjectByID(projectId);
    if (project == nullptr || project->isTrashed) {
        return;
    }

    leftPanel.markProjectOpened(projectId);

    depthLayerEditor.close();
    layerStack.release();
    adjustmentPipeline.release();

    appState.resetState();
    appState.tools.adjustmentCtx = Kdata::AdjustmentContext{};   // ayarlar henuz projeye kaydedilmiyor
    appState.project = *project;

    // Kutuphanedeki texture 256x144'luk thumbnail'dir. Calisma alaninda gorselin
    // en fazla 2048 px'lik proxy'si gosterilir; tam cozunurluk ekrana yuklenmez.
    if (!appState.project.imagePath.empty()) {
        std::cout << "[Sirca UI] Proxy yukleniyor : " << appState.project.imagePath << "\n";

        if (!adjustmentPipeline.loadSource(appState.project.imagePath)) {
            std::cout << "[Sirca UI - HATA] Proxy yuklenemedi, thumbnail gosteriliyor.\n";
        }
    } else {
        // Gorselsiz proje: secilen arka plan rengiyle duz tuval
        adjustmentPipeline.loadSolidColor(appState.project.projectWidth, appState.project.projectHeight,
                                          appState.project.bgColor);
    }

    if (adjustmentPipeline.isReady()) {
        layerStack.initialize(appState.layers, adjustmentPipeline.getProxyWidth(),
                              adjustmentPipeline.getProxyHeight(), appState.project.textureID);
        adjustmentPipeline.render(appState.tools.adjustmentCtx, appState.layers, layerStack);
        appState.project.proxyID = adjustmentPipeline.getTextureId();
    }

    // Motoru "Çalışma (Editör)" moduna geçir!
    currentMode = AppMode::WORKSPACE;
}

void MainUI::savePreferences() {
    std::vector<Kdata::PreferenceData> prefsToSave = { userPrefs };
    Kivilcim::KvlcmSerializer::savePreferences(".kvlcm-user-pref", Kui::AppPaths::preferencesFile(), prefsToSave);
}

void MainUI::toggleTheme() {
    userPrefs.theme = (userPrefs.theme == Kdata::UITheme::LIGHT) ? Kdata::UITheme::DARK : Kdata::UITheme::LIGHT;
    savePreferences();
}

void MainUI::closeWorkspace() {
    depthLayerEditor.close();
    layerStack.release();
    adjustmentPipeline.release();

    appState.project.proxyID = 0;
    appState.project.textureID = 0;
    appState.resetState(); // Ana ekrana dönerken güvenli sıfırlama
    currentMode = AppMode::START_SCREEN;
}

// =====================================================================
// SURUKLE-BIRAK VE KISAYOLLAR
// =====================================================================

MainUI::PendingDrop MainUI::pendingDrop;
bool MainUI::hasPendingDrop = false;

void MainUI::onFilesDropped(GLFWwindow* window, int count, const char** paths) {
    pendingDrop.paths.assign(paths, paths + count);

    double cursorX = 0.0;
    double cursorY = 0.0;
    int windowX = 0;
    int windowY = 0;
    glfwGetCursorPos(window, &cursorX, &cursorY);
    glfwGetWindowPos(window, &windowX, &windowY);

    pendingDrop.localX = static_cast<float>(cursorX);
    pendingDrop.localY = static_cast<float>(cursorY);
    pendingDrop.screenX = static_cast<float>(windowX + cursorX);
    pendingDrop.screenY = static_cast<float>(windowY + cursorY);
    hasPendingDrop = true;
}

void MainUI::processStartScreenInput() {
    ImGuiIO& io = ImGui::GetIO();

    if (hasPendingDrop) {
        // Viewport'lar acikken ImGui koordinatlari isletim sistemi ekran koordinatidir.
        const bool screenSpace = (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0;
        rightPanel.handleDroppedFiles(
            pendingDrop.paths,
            screenSpace ? pendingDrop.screenX : pendingDrop.localX,
            screenSpace ? pendingDrop.screenY : pendingDrop.localY
        );
        hasPendingDrop = false;
        pendingDrop.paths.clear();
    }

    if (io.WantTextInput || appState.showPreferences ||
        ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
        return;
    }

    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_O)) {
        rightPanel.openImageDialogAndCreate();
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_N)) {
        rightPanel.focusNameField();
    } else if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)) {
        leftPanel.openMostRecent();
    }
}

// =====================================================================
// KARE DONGUSU
// =====================================================================

void MainUI::newFrame() {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void MainUI::renderPanels() {
    ImGuiIO& io = ImGui::GetIO();

    // Iki yuzey de kullanicinin sectigi temayi izler; calisma alani daha siki olculer kullanir.
    if (currentMode == AppMode::WORKSPACE) {
        Kui::SircaTheme::apply(userPrefs.theme, Kui::ThemeSurface::WORKSPACE);
    } else {
        Kui::SircaTheme::apply(userPrefs.theme, Kui::ThemeSurface::WELCOME);
    }

    if (currentMode == AppMode::START_SCREEN) {
        processStartScreenInput();
    } else if (hasPendingDrop) {
        // Calisma alaninda surukle-birak henuz desteklenmiyor.
        hasPendingDrop = false;
        pendingDrop.paths.clear();
    }

    backgroundPanel.render(io.DisplaySize.x, io.DisplaySize.y);
    bool themeToggleRequested = false;
    topPanel.render(windowHandle, io.DisplaySize.x, logoTextureId, appState.showPreferences, themeToggleRequested);
    if (themeToggleRequested) {
        toggleTheme();
    }
    leftPanel.render(io.DisplaySize.x, io.DisplaySize.y);

    rightPanel.setUntitledName(leftPanel.getNextUntitledName());
    rightPanel.render(io.DisplaySize.x, io.DisplaySize.y);

    // EĞER ÇALIŞMA ALANINDAYSAK, ONU DA ÇİZ
    if (currentMode == AppMode::WORKSPACE) {
        // Menu ve panelden gelen katman islemleri, ardindan ayar + birlestirme
        // (hicbir sey degismediyse render bir sey yapmaz).
        layerStack.handleAction(appState, adjustmentPipeline);
        adjustmentPipeline.render(appState.tools.adjustmentCtx, appState.layers, layerStack);

        // YENİ MİMARİ: Workspace artık tamamen aptal. Sadece state pointer'ını alıp ekrana basacak.
        workspaceUI.render(&appState, io.DisplaySize.x, io.DisplaySize.y);

        depthLayerEditor.render(appState, adjustmentPipeline, layerStack);

        if (appState.themeToggleRequested) {
            appState.themeToggleRequested = false;
            toggleTheme();
        }
    }

    preferencesPanel.render(appState.showPreferences, userPrefs);
}

void MainUI::renderDrawData() {
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}
