#include "MainUI.h"
#include "Platform/AppLog.h"
#include "Platform/FatalDialog.h"
#include "Platform/Locale.h"

#include "Presentation/PresentationFeature.h"
#include "Audio/AudioPlayer.h"
#include "Platform/Resources.h"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "TextureUtility/TextureUtility.h"
#include <algorithm>
#include <cmath>
#include <iostream>

#include "AssetsManager/IconManager.h"
#include "Cuda/GpuMemory.h"
#include "Cuda/HardwareDetector.h"
#include "Persistence/AppPaths.h"
#include "Theme/SircaTheme.h"
#include "Persistence/ProjectStore.h"
#include "Persistence/ThumbnailCache.h"
#include "Tools/CanvasKeys.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerMemory.h"
#include "Io/MaterialFile.h"
#include <fstream>
#include <sstream>
#include "Persistence/KvlcmSerializer.h"
#include "Persistence/FileDialogs.h"
#include "Export/ImageExporter.h"
#include "Plugins/PluginIcons.h"
#include "Render/AdjustmentRegistry.h"
#include "Render/ColorProfile.h"
#include "Render/TransitionRegistry.h"
#include "Platform/DisplayProfile.h"
#include "Platform/UiScale.h"
#include "Dialogs/DialogFrame.h"
#include "Plugin/ScriptHost.h"
#include "Plugins/PluginUi.h"
#include <ctime>
#include "TextureUtility/CudaDynamicTexture.cuh"

using Kcore::tr;

MainUI::MainUI(GLFWwindow* window) : windowHandle(window), logoTextureId(0), logFont(nullptr) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();

    ImGuiIO& io = ImGui::GetIO(); (void)io;

    // Fontlar ve stil SircaTheme'de toplanir (Inter 18pt Regular / Medium / SemiBold).
    Kui::SircaTheme::loadFonts();
    logFont = Kui::SircaTheme::font(Kui::FontRole::SMALL);

    ImGui_ImplGlfw_InitForOpenGL(windowHandle, true);
    ImGui_ImplOpenGL3_Init("#version 130");
    Kui::UiScale::install(windowHandle);   // arayüz ekran ölçeğiyle büyür

    // Calisma alani penceresi ilk gosterilirken gorunmez acilsin (sonra belirir).
    ImGuiPlatformIO& platformIO = ImGui::GetPlatformIO();
    if (platformIO.Platform_ShowWindow != nullptr) {
        backendShowWindow = platformIO.Platform_ShowWindow;
        platformIO.Platform_ShowWindow = &MainUI::showPlatformWindow;
    }

    IconManager::initialize();

    logoTextureId = TextureUtility::loadTextureFromFile(Kcore::Resources::pathUtf8("logo.png").c_str());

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

        userPrefs.language = Kcore::Locale::systemLanguage();
        userPrefs.scriptLanguage = userPrefs.language == "tr_TR" ? 0 : 1;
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

        // Tarama bittikten sonra bu ideal ayarları diske kaydediyoruz ki bir daha tarama yapmasın[cite: 17]
        std::vector<Kdata::PreferenceData> prefsToSave = { userPrefs };
        Kivilcim::KvlcmSerializer::savePreferences(".kvlcm-user-pref", prefPath, prefsToSave);

        std::cout << "[Sirca UI] Donanim tespit edildi ve optimum ayarlar kaydedildi.\n";
    } else {
        std::cout << "[Sirca UI] Ayarlar diskten basariyla yuklendi.\n";
    }

    applySettings();   // kütüphane küçük resimleri okunmadan önce
    Kcore::GpuMemory::setReclaimer([this](std::size_t bytes) {
        return Kui::LayerMemory::reclaim(bytes, appState.layers, layerStack, workspaceHistory);
    });

    // Kayitli tema tercihi baslangic ekranina uygulanir.
    Kui::SircaTheme::apply(userPrefs.theme, Kui::ThemeSurface::WELCOME);

    // ==========================================
    // SİNYAL KÖPRÜLERİ (CALLBACKS)
    // ==========================================

    // Yeni proje: kutuphaneye eklenir ve ayrica cift tiklamaya gerek kalmadan hemen acilir.
    rightPanel.setOnProjectCreatedCallback([this](const Kdata::ProjectData& newProjectData) {
        const int projectId = leftPanel.addProjectToStack(newProjectData);
        leftPanel.saveWorkspace();
        // Birlikte açılan diğer görseller: sunumda sayfa olur, değilse her biri ayrı belge (sekme).
        std::vector<std::string> extras = rightPanel.takeExtraImages();
        if (rightPanel.presentationRequested()) {
            pendingPageImages = std::move(extras);
            pendingPresentation = true;
        } else {
            pendingProjectImages.insert(pendingProjectImages.end(), extras.begin(), extras.end());
        }
        pendingLayers = rightPanel.takeLayeredDocument();
        openProject(projectId);
        pendingLayers.reset();
    });

    // Kart, "Ac" butonu veya Enter ile acma istegi
    leftPanel.setOnProjectOpenRequestedCallback([this](int projectId) {
        // Çift tıklamanın ikinci tıklaması yok sayılır: ilki listeyi yeniden sıralar, altına başka kart gelebilir.
        const auto now = std::chrono::steady_clock::now();
        if (now - lastLibraryOpen < std::chrono::milliseconds(500)) return;
        openProject(projectId);
        lastLibraryOpen = std::chrono::steady_clock::now();
    });

    // Kütüphane › Sunumlar › Hazır şablonlar: şablondan yeni sunum açılır.
    leftPanel.setOnTemplateChosenCallback([this](const std::string& templateId) {
        const int projectId = createFromTemplate(templateId);
        if (projectId >= 0) openProject(projectId);
    });

    // "Görsel aç": form doldurmadan gorselden proje
    leftPanel.setOnQuickOpenRequestedCallback([this]() {
        rightPanel.openImageDialogAndCreate();
    });

    // ÇALIŞMA ALANINDAN "ANA EKRANA DÖN" SİNYALİ
    workspaceUI.setOnCloseCallback([this]() {
        beginWorkspaceClose();
    });

    rightPanel.setDefaultSaveDirectory(Kui::AppPaths::defaultProjectsDirectory());

    // Eklentiler: yerleşik ayarlar (gömülü manifest) ile programla gelen ve kullanıcının kurduğu
    // eklentiler. Ayar kayıt defterini kullanan her şeyden önce.
    Krender::loadPlugins();

    // Işık katmanlarının aydınlatması birleştirmede okunur.
    adjustmentPipeline.setLightingSource(&lightingPipeline);
    adjustmentPipeline.setMaterialSource(&materialPipeline);

    // Renk yönetimi: monitör profili sRGB değilse önizleme o profile çevrilir (updateDisplayProfile).
    updateDisplayProfile();

    Kui::AppPaths::migrateLegacyFile(
        Kui::AppPaths::legacyDesktopFile("sirca_workspace.kvlcm-project-library"),
        Kui::AppPaths::libraryFile()
    );
    leftPanel.loadWorkspace();
    leftPanel.setOnFindProjectsCallback([this]() { findUnlistedProjects(); });
    recoveries = Kui::RecoveryStore::scan();   // beklenmedik kapanistan kalan calisma

    // Ekrana birakilan dosyalar (ImGui GLFW backend'i drop callback'i kullanmaz)
    glfwSetDropCallback(windowHandle, &MainUI::onFilesDropped);

    // Alt+F4 calisma alani acikken uygulamayi dogrudan kapatmaz.
    glfwSetWindowCloseCallback(windowHandle, &MainUI::onWindowCloseRequested);
}

MainUI::~MainUI() {
    Kplugin::ScriptHost::stop();   // betik iş parçacıkları arayüz kapanmadan durur
    leftPanel.saveWorkspace();
    closeWorkspace();
    recoveryDialog.release();
    foundProjectsDialog.release();
    Kcore::GpuMemory::setReclaimer({});

    if (logoTextureId != 0) {
        glDeleteTextures(1, &logoTextureId);
    }

    nodeGraphEditor.release();
    materialGallery.release();
    lutGallery.release();
    Kui::DialogFrame::releaseBackdrop();
    Kui::PluginIcons::shutdown();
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

    // Kapanis animasyonu surerken proje secildi: calisma alani kapanmaz.
    if (workspaceClosing) {
        workspaceClosing = false;
        if (GLFWwindow* workspace = workspaceWindow()) glfwSetWindowOpacity(workspace, 1.0f);
    }

    if (currentMode == AppMode::WORKSPACE) {
        // Zaten acik olan proje: yalnizca calisma alanina geri donulur.
        if (appState.project.id == projectId) {
            hideStartScreen();
            return;
        }
    }

    // Daha yeni bir Sırça'nın belgesi açılmaz: tanınmayan içerik düşer, ilk kayıtta da kaybolurdu.
    const Kui::DocumentState projectState = Kui::ProjectStore::inspect(*project);
    const Kui::DocumentState recoveredState =
        openingRecovery != nullptr ? Kui::ProjectStore::inspect(openingRecovery->stored) : Kui::DocumentState::OK;
    if (projectState == Kui::DocumentState::NEWER || recoveredState == Kui::DocumentState::NEWER) {
        const std::string text = "“" + project->name +
            tr("” daha yeni bir Sırça sürümüyle kaydedilmiş. Belge açılmadı ve değiştirilmedi; açmak için programı güncelleyin.");
        leftPanel.showNotice(text);
        showDocumentMessage(text, true);
        return;
    }

    // Beklenmedik kapanistan kalan kopyasi varsa once hangisinin acilacagi sorulur.
    if (openingRecovery == nullptr && offerRecovery(projectId)) return;

    // Baska projeye geciliyor: acik olanin degisiklikleri kaybolmasin.
    if (currentMode == AppMode::WORKSPACE && workspaceDirty()) {
        saveWorkspaceProject();
        if (workspaceDirty()) writeRecoveryCopy();   // kaydedilemedi: hic olmazsa kurtarma kopyasi kalsin
    }

    leftPanel.markProjectOpened(projectId);

    // Calisma alani penceresi yeni acilacaksa belirerek gelir.
    if (currentMode != AppMode::WORKSPACE) {
        workspaceFade = 0.0f;
    }

    releasePageContent();
    releasePageThumbnails();
    pageMemory.clear();

    appState.resetState();
    appState.tools.adjustmentCtx = Kdata::AdjustmentContext{};   // eski genel ayar alani; ayarlar artik katmanlarda
    documentProject = *project;
    documentDamaged = false;
    appState.project = *project;

    // Sayfalar: kayıtlı liste, yoksa projenin kendisi tek sayfa. Yalnızca etkin sayfa GPU'ya yüklenir.
    Kui::ProjectStore::loadPages(openingRecovery != nullptr ? openingRecovery->stored : documentProject, appState.pages);
    if (appState.pages.presentation && !Kui::PresentationFeature::available() && Kui::PresentationFeature::hasData(appState.pages)) {
        showDocumentMessage(tr("Bu sunumun müzik, ses ve geçişleri Sunum eklentisi olmadan görünmez; belgede korunur."), false);
    }
    if (pendingPresentation) {
        appState.pages.presentation = true;
        appState.pages.structureModified = true;
        pendingPresentation = false;
    }
    // Başka belgelerden bağlantılı aktarılan içerik: kaynak o zamandan beri kaydedildiyse yenilenir.
    // Hasarlı belgeye açılışta yazılmaz.
    if (openingRecovery == nullptr && projectState == Kui::DocumentState::OK) {
        for (Kdata::PageData& page : appState.pages.pages) refreshPageLinks(page);
    }
    loadPageThumbnails();
    const Kui::PageSnapshot* recovered = nullptr;
    if (openingRecovery != nullptr) {
        applyRecovery(*openingRecovery);
        const Kdata::PagesData& pages = appState.pages;
        const auto found = pages.valid(pages.activeIndex) ? pageMemory.find(pages.pages[pages.activeIndex].id) : pageMemory.end();
        if (found != pageMemory.end()) recovered = found->second.get();
    }
    if (pendingLayers && pendingLayers->page) {
        recovered = pendingLayers->page.get();
        appState.pages.structureModified = true;    // henüz diske yazılmadı
    }
    loadActivePage(recovered);
    if (pendingLayers && !pendingLayers->notes.empty()) {
        showDocumentMessage(pendingLayers->notes, false);
        appState.documents.messageUntil = ImGui::GetTime() + 20.0;
    }
    if (projectState == Kui::DocumentState::DAMAGED || recoveredState == Kui::DocumentState::DAMAGED) reportDamagedDocument();

    // Birlikte açılan / bırakılan diğer görseller sayfa olarak eklenir.
    if (!pendingPageImages.empty()) {
        const std::vector<std::string> images = std::move(pendingPageImages);
        pendingPageImages.clear();
        addPagesFromImages(images, appState.pages.count());
    }

    // Motoru "Çalışma (Editör)" moduna geçir!
    currentMode = AppMode::WORKSPACE;
    rememberOpenDocument();
    resetRecoveryClock();
    hideStartScreen();
}

// =====================================================================
// BASLANGIC PENCERESI / CENTIK
// =====================================================================

namespace {

float easeInOutCubic(float t) {
    return t < 0.5f ? 4.0f * t * t * t : 1.0f - std::pow(-2.0f * t + 2.0f, 3.0f) * 0.5f;
}

float smoothStep(float edge0, float edge1, float x) {
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

constexpr float START_SCREEN_MORPH_SECONDS = 0.42f;
constexpr float WORKSPACE_FADE_SECONDS = 0.35f;
constexpr float WORKSPACE_CLOSE_SECONDS = 0.26f;
constexpr float NOTCH_APPEAR_AT = 0.55f;    // kuculme bu noktayi gecince centik belirmeye baslar

} // namespace

void MainUI::showStartScreen() {
    startScreenHadFocus = false;

    if (startScreenPhase == StartScreenPhase::VISIBLE || startScreenPhase == StartScreenPhase::EXPANDING) {
        return;
    }

    notchPanel.beginExit();

    if (startScreenPhase == StartScreenPhase::HIDDEN) {
        // Gizli pencere centigin yerinde, gorunmez halde acilir; oradan buyur.
        const ImVec4 notch = NotchPanel::restingRect(workspaceUI.getViewportId());
        glfwSetWindowOpacity(windowHandle, 0.0f);
        glfwSetWindowPos(windowHandle, Kui::UiScale::toPixels(notch.x), Kui::UiScale::toPixels(notch.y));
        glfwSetWindowSize(windowHandle, Kui::UiScale::toPixels(notch.z), Kui::UiScale::toPixels(notch.w));
        glfwShowWindow(windowHandle);
        startScreenMorph = 1.0f;
    }

    glfwFocusWindow(windowHandle);
    startScreenPhase = StartScreenPhase::EXPANDING;
}

void MainUI::hideStartScreen() {
    startScreenHadFocus = false;

    if (startScreenPhase == StartScreenPhase::HIDDEN || startScreenPhase == StartScreenPhase::COLLAPSING) {
        return;
    }

    if (startScreenPhase == StartScreenPhase::VISIBLE) {
        // Animasyon icin pencere normal boyuta alinir; buyutulmusse ekrani kaplayan
        // dikdortgenden baslar ve donuste yeniden buyutulur.
        startScreenWasMaximized = glfwGetWindowAttrib(windowHandle, GLFW_MAXIMIZED) != 0;

        ScreenRect current;
        glfwGetWindowPos(windowHandle, &current.x, &current.y);
        glfwGetWindowSize(windowHandle, &current.width, &current.height);

        if (startScreenWasMaximized) {
            glfwRestoreWindow(windowHandle);
            glfwGetWindowPos(windowHandle, &startScreenRestoreRect.x, &startScreenRestoreRect.y);
            glfwGetWindowSize(windowHandle, &startScreenRestoreRect.width, &startScreenRestoreRect.height);
            glfwSetWindowPos(windowHandle, current.x, current.y);
            glfwSetWindowSize(windowHandle, current.width, current.height);
        } else {
            startScreenRestoreRect = current;
        }

        startScreenRect = current;
        startScreenMorph = 0.0f;
        notchPanel.resetAnimation();
    } else {
        // Buyurken geri donuldu: centik yeniden belirir.
        notchPanel.cancelExit();
    }

    appState.showPreferences = false;   // kuculen pencerenin icinde acik kalmasin
    startScreenPhase = StartScreenPhase::COLLAPSING;
}

// Baslangic penceresi tam dikdortgen ile centik arasinda akar; solarak kuculur,
// buyurken belirir. Animasyon bitince pencere gizlenir ve normal boyutuna donar.
void MainUI::updateStartScreenTransition(float deltaTime) {
    if (startScreenPhase != StartScreenPhase::COLLAPSING && startScreenPhase != StartScreenPhase::EXPANDING) {
        return;
    }

    const float step = deltaTime / START_SCREEN_MORPH_SECONDS;
    startScreenMorph = std::clamp(
        startScreenMorph + (startScreenPhase == StartScreenPhase::COLLAPSING ? step : -step), 0.0f, 1.0f
    );

    const ImVec4 logicalNotch = NotchPanel::restingRect(workspaceUI.getViewportId());
    const float scale = Kui::UiScale::value();
    const ImVec4 notch(logicalNotch.x * scale, logicalNotch.y * scale, logicalNotch.z * scale, logicalNotch.w * scale);
    const float eased = easeInOutCubic(startScreenMorph);
    const auto mix = [eased](float from, float to) {
        return static_cast<int>(std::lround(from + (to - from) * eased));
    };

    glfwSetWindowPos(windowHandle, mix(static_cast<float>(startScreenRect.x), notch.x),
                     mix(static_cast<float>(startScreenRect.y), notch.y));
    glfwSetWindowSize(windowHandle, std::max(1, mix(static_cast<float>(startScreenRect.width), notch.z)),
                      std::max(1, mix(static_cast<float>(startScreenRect.height), notch.w)));
    glfwSetWindowOpacity(windowHandle, 1.0f - smoothStep(0.2f, 0.85f, startScreenMorph));

    if (startScreenPhase == StartScreenPhase::COLLAPSING && startScreenMorph >= 1.0f) {
        glfwHideWindow(windowHandle);
        glfwSetWindowPos(windowHandle, startScreenRestoreRect.x, startScreenRestoreRect.y);
        glfwSetWindowSize(windowHandle, startScreenRestoreRect.width, startScreenRestoreRect.height);
        glfwSetWindowOpacity(windowHandle, 1.0f);
        startScreenPhase = StartScreenPhase::HIDDEN;
    } else if (startScreenPhase == StartScreenPhase::EXPANDING && startScreenMorph <= 0.0f) {
        glfwSetWindowOpacity(windowHandle, 1.0f);
        if (startScreenWasMaximized) {
            // Once normal konumuna doner ki "eski boyut" dogru calissin, sonra buyur.
            glfwSetWindowPos(windowHandle, startScreenRestoreRect.x, startScreenRestoreRect.y);
            glfwSetWindowSize(windowHandle, startScreenRestoreRect.width, startScreenRestoreRect.height);
            glfwMaximizeWindow(windowHandle);
            startScreenWasMaximized = false;
        }
        startScreenPhase = StartScreenPhase::VISIBLE;
    }
}

// =====================================================================
// CALISMA ALANI PENCERESININ BELIRMESI / SOLMASI
// =====================================================================

void (*MainUI::backendShowWindow)(ImGuiViewport*) = nullptr;
ImGuiID MainUI::fadeInViewportId = 0;

void MainUI::showPlatformWindow(ImGuiViewport* viewport) {
    if (viewport->ID != 0 && viewport->ID == fadeInViewportId && viewport->PlatformHandle != nullptr) {
        glfwSetWindowOpacity(static_cast<GLFWwindow*>(viewport->PlatformHandle), 0.0f);
    }
    if (backendShowWindow != nullptr) backendShowWindow(viewport);
}

void MainUI::updateWorkspaceFade(float deltaTime) {
    GLFWwindow* workspace = workspaceWindow();

    if (workspaceClosing) {
        workspaceCloseProgress = std::min(1.0f, workspaceCloseProgress + deltaTime / WORKSPACE_CLOSE_SECONDS);
        if (workspace != nullptr) {
            glfwSetWindowOpacity(workspace, 1.0f - smoothStep(0.0f, 1.0f, workspaceCloseProgress));
        }
        return;
    }

    if (workspaceFade >= 1.0f) {
        fadeInViewportId = 0;
        return;
    }

    // Pencere olusana kadar (ilk kare) gosterilirken gorunmez kalmasi icin isaretlenir.
    fadeInViewportId = workspaceUI.getViewportId();
    if (workspace == nullptr) return;

    workspaceFade = std::min(1.0f, workspaceFade + deltaTime / WORKSPACE_FADE_SECONDS);
    glfwSetWindowOpacity(workspace, smoothStep(0.0f, 1.0f, workspaceFade));
}

void MainUI::beginWorkspaceClose() {
    if (workspaceClosing) return;
    workspaceClosing = true;
    workspaceCloseProgress = 0.0f;
    showStartScreen();
}

// Çalışma alanı penceresinin (yoksa ana pencerenin) ortasındaki monitörün profili. Pencere başka
// monitöre geçince yeniden okunur; monitör kimliği her karede ucuzca sorulur.
void MainUI::applyDisplayProfile(const Krender::ColorProfile* profile) {
    adjustmentPipeline.setDisplayProfile(profile);
    detailPreview.setDisplayProfile(profile);
}

// Baskı önizlemesi: profil seçimi (pencere) ve değişen tablonun hatlara verilmesi.
void MainUI::updatePrintProof() {
    Kdata::PrintProofState& proof = appState.editors.printProof;
    if (proof.chooseProfile) {
        proof.chooseProfile = false;
        const std::string current = userPrefs.printProfilePath.empty() ? Kui::PrintProofing::systemProfile() : userPrefs.printProfilePath;
        const std::string folder = current.empty() ? std::string() : Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(current).parent_path());
        const std::string path = Kui::FileDialogs::openFile(folder, tr("CMYK profili seç"), tr("Renk profilleri"), std::vector<std::string>{".icc", ".icm"});
        if (!path.empty()) {
            std::string problem;
            const bool chosen = printProofing.choose(path, proof, problem);
            if (chosen) {
                userPrefs.printProfilePath = path;
                savePreferences();
                proof.enabled = true;
            }
            appState.documents.message = chosen ? tr("Baskı profili: ") + proof.profileName : tr("Profil kullanılamadı: ") + std::string(tr(problem.c_str()));
            appState.documents.messageError = !chosen;
            appState.documents.messageUntil = ImGui::GetTime() + 6.0;
        }
    }
    if (!printProofing.update(userPrefs.printProfilePath, proof)) return;
    adjustmentPipeline.setPrintProof(printProofing.getTable(), printProofing.getWarnAbove());
    detailPreview.setPrintProof(printProofing.getTable(), printProofing.getWarnAbove());
}

void MainUI::updateDisplayProfile() {
    GLFWwindow* window = currentMode == AppMode::WORKSPACE ? workspaceWindow() : nullptr;
    if (window == nullptr) window = windowHandle;
    int x = 0, y = 0, width = 0, height = 0;
    glfwGetWindowPos(window, &x, &y);
    glfwGetWindowSize(window, &width, &height);
    const int centerX = x + width / 2;
    const int centerY = y + height / 2;

    const std::uintptr_t monitor = Kcore::DisplayProfile::monitorAt(centerX, centerY);
    if (monitor == displayMonitor && displayMonitor != 0) return;
    displayMonitor = monitor;

    std::string profilePath;
    const std::vector<unsigned char> displayIcc = Kcore::DisplayProfile::iccAt(centerX, centerY, &profilePath);
    Krender::ColorProfile displayProfile;
    std::string profileError;
    if (displayIcc.empty()) {
        applyDisplayProfile(nullptr);
        std::cout << "[Renk] Ekran profili yok, sRGB kabul edildi\n";
    } else if (!Krender::ColorProfile::parse(displayIcc, displayProfile, profileError)) {
        applyDisplayProfile(nullptr);
        std::cout << "[Renk] Ekran profili kullanılamadı (" << profileError << "): " << profilePath << "\n";
    } else if (displayProfile.isSrgbEquivalent()) {
        applyDisplayProfile(nullptr);
        std::cout << "[Renk] Ekran profili sRGB: " << profilePath << "\n";
    } else {
        applyDisplayProfile(&displayProfile);
        std::cout << "[Renk] Önizleme ekran profiline çevriliyor: " << displayProfile.name << " (" << profilePath << ")\n";
    }
}

bool MainUI::needsFullRate() const {
    return presentationShow.active() || (startScreenVisible() && !startScreenSettled()) || workspaceClosing ||
           workspaceFade < 1.0f || !Kplugin::ScriptHost::idle();
}

GLFWwindow* MainUI::workspaceWindow() const {
    const ImGuiViewport* viewport = ImGui::FindViewportByID(workspaceUI.getViewportId());
    return viewport != nullptr ? static_cast<GLFWwindow*>(viewport->PlatformHandle) : nullptr;
}

// Baslangic ekrani calisma alani acikken gosterildiyse, odak calisma alanina
// gecince tekrar centige kuculur. Yalnizca odak gecisinde tetiklenir; ekran
// yeni acildiginda odak henuz gelmediyse hemen kapanmaz.
void MainUI::syncStartScreenWithFocus() {
    const bool mainFocused = glfwGetWindowAttrib(windowHandle, GLFW_FOCUSED) != 0;

    if (currentMode == AppMode::WORKSPACE && startScreenSettled() && startScreenHadFocus && !mainFocused &&
        !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
        GLFWwindow* workspace = workspaceWindow();
        if (workspace != nullptr && glfwGetWindowAttrib(workspace, GLFW_FOCUSED) != 0) {
            hideStartScreen();
        }
    }
    startScreenHadFocus = startScreenSettled() && mainFocused;
}

// =====================================================================
// UYGULAMAYI KAPATMA
// =====================================================================

bool MainUI::pendingCloseRequest = false;

void MainUI::onWindowCloseRequested(GLFWwindow* window) {
    glfwSetWindowShouldClose(window, GLFW_FALSE);
    pendingCloseRequest = true;
}

void MainUI::requestApplicationClose() {
    if (currentMode != AppMode::WORKSPACE) {
        glfwSetWindowShouldClose(windowHandle, GLFW_TRUE);
        return;
    }
    // Calisma alani acik: onay baslangic ekraninda sorulur.
    showStartScreen();
    exitConfirmRequested = true;
}

void MainUI::renderExitConfirm() {
    const char* const POPUP_ID = tr("Uygulamayı kapat###KivilcimExitConfirm");
    if (exitConfirmRequested) {
        ImGui::OpenPopup(POPUP_ID);
        exitConfirmRequested = false;
    }

    const Kui::ThemePalette& palette = Kui::SircaTheme::palette();
    const ImGuiViewport* mainViewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowViewport(mainViewport->ID);
    ImGui::SetNextWindowPos(mainViewport->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(440.0f, 0.0f));

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 12.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(24.0f, 20.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 8.0f);
    ImGui::PushStyleColor(ImGuiCol_PopupBg, palette.popupBg);
    ImGui::PushStyleColor(ImGuiCol_Border, palette.borderStrong);
    ImGui::PushStyleColor(ImGuiCol_ModalWindowDimBg, ImVec4(0.0f, 0.0f, 0.0f, 0.35f));

    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                   ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings;

    if (ImGui::BeginPopupModal(POPUP_ID, nullptr, flags)) {
        Kui::SircaTheme::pushFont(Kui::FontRole::TITLE);
        ImGui::TextUnformatted(tr("Çalışma alanı açık"));
        Kui::SircaTheme::popFont();

        ImGui::Dummy(ImVec2(0.0f, 4.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::Text(tr("\"%s\" projesi çalışma alanında açık. Uygulama kapatılırsa kaydedilmemiş "
                    "değişiklikler otomatik olarak kaydedilir."), appState.project.name.c_str());
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
        ImGui::Dummy(ImVec2(0.0f, 10.0f));

        const ImVec2 buttonSize(140.0f, 34.0f);
        const float spacing = ImGui::GetStyle().ItemSpacing.x;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - buttonSize.x * 2.0f - spacing);

        if (ImGui::Button(tr("Vazgeç"), buttonSize) || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button, palette.accent);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.accentHover);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, palette.accentActive);
        ImGui::PushStyleColor(ImGuiCol_Text, palette.onAccent);
        if (ImGui::Button(tr("Kaydet ve kapat"), buttonSize)) {
            ImGui::CloseCurrentPopup();
            closeWorkspace();   // kaydedilmemis degisiklik varsa kaydeder
            glfwSetWindowShouldClose(windowHandle, GLFW_TRUE);
        }
        ImGui::PopStyleColor(4);
        ImGui::EndPopup();
    }

    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(4);
}

void MainUI::savePreferences() {
    std::vector<Kdata::PreferenceData> prefsToSave = { userPrefs };
    Kivilcim::KvlcmSerializer::savePreferences(".kvlcm-user-pref", Kui::AppPaths::preferencesFile(), prefsToSave);
}

void MainUI::toggleTheme() {
    userPrefs.theme = (userPrefs.theme == Kdata::UITheme::LIGHT) ? Kdata::UITheme::DARK : Kdata::UITheme::LIGHT;
    savePreferences();
}

void MainUI::saveWorkspaceProject() {
    if (currentMode != AppMode::WORKSPACE || !adjustmentPipeline.isReady()) return;
    std::string backupName;
    if (documentDamaged && Kui::ProjectStore::exists(documentProject)) {
        const std::filesystem::path backup = Kui::ProjectStore::backup(documentProject);
        if (backup.empty()) {
            showDocumentMessage(tr("Kaydedilmedi: hasarlı belgenin yedeği alınamadı. Diskte yer açın ya da Farklı kaydet'i kullanın."), true);
            return;
        }
        backupName = Kui::FileDialogs::toUtf8(backup.filename());
    }
    documentDamaged = false;
    if (!backupName.empty()) showDocumentMessage(tr("Belgenin hasarlı hâli yedeklendi: ") + backupName, false);
    if (savePages(documentProject, false)) {
        workspaceHistory.markSaved();
        recoveryStore.discard(documentProject.id);   // kayit kurtarma kopyasindan yeni
        resetRecoveryClock();
        Kplugin::ScriptHost::documentSaved();
    } else {
        showDocumentMessage(tr("Proje kaydedilemedi. Diskte yer ve klasöre yazma izni olduğundan emin olun."), true);
    }
}

// Kopya yeni kimlikle seçilen klasöre kaydedilir; başarılıysa kütüphaneye eklenir.
// "Kopyayla devam et" açıksa çalışma alanı kopyaya geçer, değilse özgün proje açık kalır.
void MainUI::saveProjectAs() {
    if (currentMode != AppMode::WORKSPACE || !adjustmentPipeline.isReady()) return;
    const Kdata::SaveAsContext& context = appState.editors.saveAsCtx;

    std::error_code error;
    const std::filesystem::path folder = Kui::FileDialogs::fromUtf8(context.folder);
    std::filesystem::create_directories(folder, error);
    if (!std::filesystem::is_directory(folder, error)) {
        saveAsDialog.reportFailure(tr("Klasör oluşturulamadı veya erişilemiyor."));
        return;
    }

    Kdata::ProjectData copy = documentProject;
    copy.id = leftPanel.reserveProjectId(Kui::FileDialogs::toUtf8(folder));
    copy.name = context.name;
    copy.kvlcmDir = Kui::FileDialogs::toUtf8(folder);
    copy.isFavorite = false;
    copy.isTrashed = false;
    copy.trashedAt = 0;
    copy.createdAt = static_cast<long long>(std::time(nullptr));
    copy.lastOpenedAt = copy.createdAt;

    // Bütün sayfalar kopyaya yazılır; kopyayla devam edilmezse özgün projenin değişiklik işaretleri korunur.
    const Kdata::PagesData pagesBefore = appState.pages;
    const auto memoryBefore = pageMemory;
    const std::set<int> previewsBefore = previewsToWrite;
    if (!savePages(copy, true)) {
        saveAsDialog.reportFailure(tr("Proje kaydedilemedi. Klasöre yazma izniniz olduğundan emin olun."));
        return;
    }

    leftPanel.addProjectToStack(copy);
    leftPanel.saveWorkspace();

    if (context.continueWithCopy) {
        workspaceHistory.markSaved();
        recoveryStore.discard(documentProject.id);   // degisiklikler artik kopyada
        resetRecoveryClock();
        leftPanel.markProjectOpened(copy.id);
        // Sekme kopyaya geçer (aynı yerde, yeni adla).
        for (Kdata::DocumentTab& tab : appState.documents.tabs) {
            if (tab.projectId == documentProject.id) tab = Kdata::DocumentTab{copy.id, copy.name};
        }
        documentProject = copy;
        documentDamaged = false;   // özgün belgeye artık yazılmaz
        appState.project.id = copy.id;
        appState.project.name = copy.name;
        appState.project.kvlcmDir = copy.kvlcmDir;
        appState.project.createdAt = copy.createdAt;
        appState.project.lastOpenedAt = copy.lastOpenedAt;
        appState.project.isFavorite = false;
    } else {
        for (int i = 0; i < appState.pages.count() && i < pagesBefore.count(); ++i) {
            appState.pages.pages[i].modified = pagesBefore.pages[i].modified;
        }
        appState.pages.structureModified = pagesBefore.structureModified;
        pageMemory = memoryBefore;
        previewsToWrite = previewsBefore;
    }
    saveAsDialog.close(appState);
}

void MainUI::exportImage() {
    if (currentMode != AppMode::WORKSPACE || !adjustmentPipeline.isReady()) return;
    // Eklenti biçimi: dosyayı eklentinin betiği yazar; yalnızca bu hedefe yazma izni verilir.
    if (const Kplugin::UiItem* plugin = Kui::PluginUi::find(appState.editors.exportCtx.pluginFormat)) {
        std::error_code error;
        std::filesystem::create_directories(Kui::FileDialogs::fromUtf8(appState.editors.exportCtx.folder), error);
        const std::string path = Kui::ExportDialog::outputPath(appState);
        const bool queued = Kui::PluginUi::call(*plugin, plugin->procedure, {Kscript::ScriptArgument::ofText(path)}, {path});
        const std::string name = Kui::PluginUi::pluginName(*plugin);
        exportDialog.reportResult(queued, queued ? name + tr(" eklentisine gönderildi: ") + path : name + tr(" eklentisi çalışmıyor."));
        return;
    }
    std::string message;
    const bool success = writeExport(message);
    exportDialog.reportResult(success, message);
}

bool MainUI::writeExport(std::string& message) {
    if (currentMode != AppMode::WORKSPACE || !adjustmentPipeline.isReady()) {
        message = tr("Belge hazır değil.");
        return false;
    }
    dropUnwrittenText();
    const Kdata::ExportContext& context = appState.editors.exportCtx;
    const Kdata::PagesData& pages = appState.pages;
    const bool allPages = Kui::ExportDialog::exportsAllPages(appState);
    const bool document = Kio::ImageExporter::isDocumentFormat(context.format);

    std::error_code error;
    std::filesystem::create_directories(Kui::FileDialogs::fromUtf8(context.folder), error);

    // Renk: çalışma uzayından (sRGB) çıktı profiline çevrilir, profil dosyaya gömülür. ICC taşımayan
    // biçimler sRGB yazılır.
    const bool cmyk = context.format == Kio::ExportFormat::TIFF && context.outputProfile == Kdata::ExportContext::CMYK;
    const Krender::PrintProfile* printProfile = cmyk ? printProofing.load(userPrefs.printProfilePath, appState.editors.printProof) : nullptr;
    if (cmyk && printProfile == nullptr) {
        message = tr("CMYK için baskı profili gerekli: Görünüm › Baskı önizlemesi › CMYK profili seç.");
        return false;
    }
    Kio::ImageExporter::InkConverter toInk;
    if (cmyk) toInk = [transform = Krender::InkTransform(*printProfile)](const float* rgb, float* ink, std::size_t count) { transform.apply(rgb, ink, count); };
    const auto outputProfile = Kio::ImageExporter::supportsIcc(context.format) && context.outputProfile != Kdata::ExportContext::CMYK
        ? static_cast<Krender::ColorManagement::OutputProfile>(std::clamp(context.outputProfile, 0, 2))
        : Krender::ColorManagement::OutputProfile::SRGB;
    const Krender::ColorProfile outputColor = Krender::ColorManagement::output(outputProfile);
    const std::vector<unsigned char>& outputIcc = cmyk ? printProfile->iccBytes() : outputColor.iccBytes();

    // Etkin sayfanın çıktı boyutu; diğer sayfalar aynı ölçekle kendi boyutlarından.
    int activeWidth = 0, activeHeight = 0;
    Kui::ExportDialog::outputSize(appState, activeWidth, activeHeight);
    const float activeBase = std::max(1.0f, appState.project.projectWidth * appState.crop.width());
    const float scale = context.customSize ? activeWidth / activeBase : context.scale;

    std::vector<int> order;
    if (allPages) for (int i = 0; i < pages.count(); ++i) order.push_back(i);
    else order.push_back(pages.activeIndex);

    Kio::DocumentWriter writer(context.format, context.quality, context.keepTransparency,
                               std::max(1, appState.project.resolution));
    if (allPages && context.format == Kio::ExportFormat::PPTX && pages.presentation) {
        // Sunum ayarları: müzik, sayfa sesleri ve geçişleri, otomatik ilerleme, döngü, slayt boyutu.
        const Kdata::PresentationSettings& settings = pages.settings;
        Kio::PresentationOptions options;
        const auto clip = [](const std::string& path, float volume) {
            Kio::PresentationOptions::Clip result;
            if (path.empty()) return result;
            result.pathUtf8 = path;
            result.volume = volume;
            result.seconds = Kui::AudioPlayer::durationSeconds(path);
            return result;
        };
        // Sunum araçları (eklenti) yoksa ekranda görünmeyen müzik, ses ve geçişler dosyaya da yazılmaz.
        if (Kui::PresentationFeature::available()) {
            options.music = clip(settings.musicPath, settings.musicVolume);
            options.musicLoop = settings.musicLoop;
            for (const int index : order) options.pageAudio.push_back(clip(pages.pages[index].audioPath, pages.pages[index].audioVolume));
            for (const int index : order) {
                // PowerPoint karşılığı olmayan geçiş Solma yazılır; eklentisi eksik olan (gösterimdeki gibi) atlanır.
                const Kdata::PageTransition& transition = pages.pages[index].transition;
                Kio::PresentationOptions::Transition slide;
                if (const Krender::TransitionDefinition* definition = Krender::TransitionRegistry::find(transition.id)) {
                    slide.kind = definition->powerPoint.empty() ? "fade" : definition->powerPoint;
                    slide.seconds = transition.duration;
                    slide.direction = transition.direction;
                }
                options.pageTransitions.push_back(slide);
            }
            options.autoAdvance = settings.autoAdvance;
            options.advanceAfterAudio = settings.advanceAfterAudio;
            options.loopShow = settings.loopShow;
        }
        options.slideWidth = settings.slideWidth;
        options.slideHeight = settings.slideHeight;
        writer.setPresentation(options);
    }
    bool previewOnly = false;
    int written = 0;
    for (std::size_t n = 0; n < order.size(); ++n) {
        const int index = order[n];
        std::vector<float> composite;
        int compositeWidth = 0, compositeHeight = 0;
        Kdata::CropData crop;
        bool fullResolution = false;
        if (!renderPageComposite(index, composite, compositeWidth, compositeHeight, crop, fullResolution)) {
            message = allPages ? tr("Sayfa ") + std::to_string(index + 1) + tr(" üretilemedi.") : tr("Görüntü hazır değil, birazdan tekrar deneyin.");
            return false;
        }
        previewOnly = previewOnly || !fullResolution;
        Krender::ColorManagement::toOutput(composite.data(), static_cast<std::size_t>(compositeWidth) * compositeHeight, 4,
                                           outputProfile);

        int width = activeWidth, height = activeHeight;
        if (pages.valid(index) && index != pages.activeIndex) {
            const Kdata::PageData& page = pages.pages[index];
            const int pageWidth = page.width > 0 ? page.width : documentProject.projectWidth;
            const int pageHeight = page.height > 0 ? page.height : documentProject.projectHeight;
            width = std::clamp(static_cast<int>(std::lround(pageWidth * crop.width() * scale)), 1, 30000);
            height = std::clamp(static_cast<int>(std::lround(pageHeight * crop.height() * scale)), 1, 30000);
        }
        const Kio::ImageExporter::CropRect rect{crop.left, crop.top, crop.right, crop.bottom};

        if (allPages && document) {
            const Kio::ImageExporter::Page page{&composite, compositeWidth, compositeHeight, rect, width, height};
            if (!writer.addPage(page, message)) {
                return false;
            }
            continue;
        }
        const std::string path = Kui::ExportDialog::outputPath(appState, allPages ? static_cast<int>(n) + 1 : 0);
        if (!Kio::ImageExporter::exportImage(composite, compositeWidth, compositeHeight, rect, context.format, width, height,
                                             context.quality, context.keepTransparency,
                                             std::max(1, appState.project.resolution), path, message, context.bitDepth,
                                             outputIcc, context.lossless, toInk)) {
            return false;
        }
        ++written;
    }

    const std::string path = Kui::ExportDialog::outputPath(appState, allPages && !document ? 1 : 0);
    if (allPages && document) {
        if (!writer.finish(path, message)) {
            return false;
        }
        written = static_cast<int>(order.size());
    }
    if (allPages && !document) {
        message = std::to_string(written) + tr(" dosya kaydedildi: ") + Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(path).filename()) + "…";
    } else {
        message = tr("Kaydedildi: ") + Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(path).filename());
        if (allPages) message += " (" + std::to_string(written) + tr(" sayfa)");
    }
    if (previewOnly) message += tr(" (önizleme çözünürlüğünde)");
    return true;
}

// Sayfanın tam çözünürlüklü birleştirmesi (float RGBA, satır 0 alt kenar). Etkin sayfa çalışma hattının
// katmanlarıyla üretilir; diğer sayfalar RAM'deki ya da diskteki kaydından, ekran dışında geçici bir katman
// yığınıyla (etkin sayfaya ve geri alma geçmişine dokunulmaz). Tam boyut kurulamazsa (ör. VRAM yetmezse)
// etkin sayfa ekrandaki proxy birleşimiyle döner.
bool MainUI::renderPageComposite(int index, std::vector<float>& composite, int& width, int& height, Kdata::CropData& crop,
                                 bool& fullResolution) {
    fullResolution = false;
    const Kdata::PagesData& pages = appState.pages;
    if (!pages.valid(index) || index == pages.activeIndex) {
        crop = appState.crop;
        {
            Kui::AdjustmentPipeline full(true);
            full.setLightingSource(&lightingPipeline);
            full.setMaterialSource(&materialPipeline);
            const bool loaded = !appState.project.imagePath.empty()
                ? full.loadSource(appState.project.imagePath, Kui::AdjustmentPipeline::FULL_RESOLUTION)
                : full.loadSolidColor(appState.project.projectWidth, appState.project.projectHeight, appState.project.bgColor,
                                      Kui::AdjustmentPipeline::FULL_RESOLUTION);
            if (loaded) {
                full.render(appState.layers, layerStack);
                if (full.readComposite(composite)) {
                    width = full.getProxyWidth();
                    height = full.getProxyHeight();
                    fullResolution = true;
                    return true;
                }
            }
        }
        std::cerr << "[Sirca UI] Tam cozunurlukte uretilemedi, proxy ile disa aktariliyor.\n";
        if (!adjustmentPipeline.readComposite(composite)) return false;
        width = adjustmentPipeline.getProxyWidth();
        height = adjustmentPipeline.getProxyHeight();
        return true;
    }

    const Kdata::PageData& page = pages.pages[index];
    const auto memory = pageMemory.find(page.id);
    fullResolution = renderStoredPage(documentProject, page, memory != pageMemory.end() ? memory->second.get() : nullptr,
                                      composite, width, height, crop);
    if (!fullResolution) std::cerr << "[Sayfalar] Disa aktarma icin sayfa uretilemedi: " << page.name << "\n";
    return fullResolution;
}

void MainUI::closeWorkspace() {
    presentationShow.stop(appState);
    // Kaydedilmemis degisiklik varsa calisma alani kapanirken otomatik kaydedilir.
    if (currentMode == AppMode::WORKSPACE && workspaceDirty()) {
        saveWorkspaceProject();
        if (workspaceDirty()) writeRecoveryCopy();   // kaydedilemedi: bir sonraki acilista onerilir
    }
    workspaceHistory.clear();
    releasePageContent();
    releasePageThumbnails();
    pageMemory.clear();
    appState.pages = Kdata::PagesData{};
    appState.documents = Kdata::DocumentTabsData{};
    dropWindow = nullptr;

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
    pendingDrop.window = window;

    hasPendingDrop = true;
}

void MainUI::createMaterialLayer() {
    Kdata::NodeGraphContext& request = appState.editors.nodeGraphCtx;
    if (!request.createLayerRequested) return;
    request.createLayerRequested = false;
    request.createdLayerId = -1;
    request.createLayerError.clear();
    if (request.createLayerGraph.empty() && !request.createLayerPath.empty()) {
        // Menüden: dosyadan okunur.
        std::ifstream file(Kui::FileDialogs::fromUtf8(request.createLayerPath), std::ios::binary);
        std::ostringstream text;
        text << file.rdbuf();
        request.createLayerGraph = text.str();
    }
    Knode::NodeGraph graph;
    std::vector<std::string> errors;
    if (request.createLayerGraph.empty() || !Knode::MaterialFile::read(request.createLayerGraph, graph, errors)) {
        request.createLayerError = tr("Materyal uygulanamadı: ") + (errors.empty() ? std::string(tr("dosya okunamadı")) : errors.front());
        std::cerr << "[Materyal] " << request.createLayerError << "\n";
        request.createLayerGraph.clear();
        request.createLayerPath.clear();
        request.createLayerName.clear();
        return;
    }
    if (request.createLayerName.empty()) request.createLayerName = graph.name;

    Kdata::MaterialLayerSettings settings;
    settings.graphText = request.createLayerGraph;
    settings.filePath = request.createLayerPath;
    if (appState.selection.hasSelection()) {
        settings.maskShapes = appState.selection.shapes;
        settings.maskFeather = appState.tools.selectionCtx.feather;
    }
    // Fiziksel katman varsa desen derinliğe sarılır (ilk fiziksel katman).
    for (const Kdata::Layer& layer : appState.layers.layers) {
        if (layer.type == Kdata::LayerType::DEPTH) {
            settings.projection = Kdata::MaterialProjection::DEPTH;
            settings.depthLayerId = layer.id;
            break;
        }
    }
    request.createdLayerId = layerStack.addMaterialLayer(appState.layers, settings, request.createLayerName);
    if (request.createdLayerId < 0) {
        request.createLayerError = tr("Materyal katmanı eklenemedi.");
    } else {
        Kui::LayerAdjustments::selectLayer(appState, appState.layers.activeLayerIndex);
    }
    request.createLayerGraph.clear();
    request.createLayerPath.clear();
    request.createLayerName.clear();
}

void MainUI::processWorkspaceInput() {
    ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput || appState.showPreferences ||
        appState.editors.activeEditor == Kdata::ExclusiveEditor::ISO_DEPTH ||
        appState.editors.activeEditor == Kdata::ExclusiveEditor::LIGHTING ||
        appState.editors.activeEditor == Kdata::ExclusiveEditor::NODE_GRAPH ||
        appState.editors.activeEditor == Kdata::ExclusiveEditor::MATERIAL_GALLERY ||
        appState.editors.activeEditor == Kdata::ExclusiveEditor::SAVE_AS_DIALOG ||
        appState.editors.activeEditor == Kdata::ExclusiveEditor::IMPORT_DIALOG ||
        appState.editors.activeEditor == Kdata::ExclusiveEditor::MERGE ||
        appState.editors.activeEditor == Kdata::ExclusiveEditor::PRINT ||
        appState.editors.activeEditor == Kdata::ExclusiveEditor::SUBJECT ||
        appState.editors.activeEditor == Kdata::ExclusiveEditor::EXPORT_SETTINGS) {
        return;   // editorun / pencerenin kendi kisayollari var
    }

    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_S)) {
        appState.editors.activeEditor = Kdata::ExclusiveEditor::SAVE_AS_DIALOG;
        return;
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_E)) {
        appState.editors.activeEditor = Kdata::ExclusiveEditor::EXPORT_SETTINGS;
        return;
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_K)) {
        appState.editors.commandSearchRequested = true;
        return;
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_P)) {
        dropUnwrittenText();
        appState.editors.activeEditor = Kdata::ExclusiveEditor::PRINT;
        return;
    }

    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z) && !appState.shapeEdit.draft.empty()) {
        appState.shapeEdit.draft.pop_back();   // çizilmekte olan yolun son noktası
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z)) {
        appState.tools.lastFiredAction = Kdata::InstantAction::UNDO;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y) ||
               ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z)) {
        appState.tools.lastFiredAction = Kdata::InstantAction::REDO;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S)) {
        appState.saveRequested = true;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_T)) {
        // Dönüştürme değerleri Özellikler'de görünsün: ayar seçimi bırakılır.
        Kui::LayerAdjustments::deselect(appState);
        appState.tools.activeCanvasTool = Kdata::CanvasTool::TRANSFORM;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_A)) {
        appState.selection.shapes.assign(1, Kutil::makeFullShape());
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_I)) {
        appState.editors.lightEffects.request = Kdata::LightEffectRequest::INVERT_SELECTION;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_D)) {
        appState.selection.clear();
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_C)) {
        appState.tools.lastFiredAction = Kdata::InstantAction::COPY;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_X)) {
        appState.tools.lastFiredAction = Kdata::InstantAction::CUT;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_V)) {
        appState.tools.lastFiredAction = Kdata::InstantAction::PASTE;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_J)) {
        appState.tools.lastFiredAction = Kdata::InstantAction::CUT_TO_LAYER;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_J)) {
        appState.tools.lastFiredAction = Kdata::InstantAction::COPY_TO_LAYER;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_G)) {
        appState.tools.lastFiredAction = Kdata::InstantAction::LAYER_UNGROUP;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Alt | ImGuiKey_G)) {
        if (appState.layers.hasActiveLayer()) {
            Kdata::Layer& layer = appState.layers.layers[appState.layers.activeLayerIndex];
            if (!layer.isBackground) layer.isClipped = !layer.isClipped;
        }
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_G)) {
        appState.tools.lastFiredAction = Kdata::InstantAction::LAYER_GROUP;
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Shift | ImGuiKey_Delete) && appState.selection.hasSelection()) {
        appState.tools.lastFiredAction = Kdata::InstantAction::CONTENT_FILL;
    } else if (!ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId) && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        if (ImGui::IsKeyPressed(ImGuiKey_Delete, false)) Kui::CanvasKeys::pressDelete(appState);
        else if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) Kui::CanvasKeys::pressEscape(appState);
    }
}

void MainUI::processStartScreenInput() {
    ImGuiIO& io = ImGui::GetIO();

    if (hasPendingDrop) {
        // Pencerenin her yeri kabul eder; yalnızca açık bir soru / ayar penceresi varken bırakılan yok sayılır.
        if (!appState.showPreferences && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
            rightPanel.handleDroppedFiles(pendingDrop.paths);
        }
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
    } else {
        leftPanel.handleKeyboard();   // oklar, Enter, F2, Delete
    }
}

// =====================================================================
// KARE DONGUSU
// =====================================================================

// Ayarlar pencerede değiştikçe uygulanır (çalışırken geçerli; yeniden başlatma gerekmez).
void MainUI::applySettings() {
    constexpr std::size_t MEGABYTE = std::size_t{1} << 20;
    Kcore::GpuMemory::Limits limits;
    limits.extraMemory = userPrefs.enableSharedMemory;
    // Kartın tamamı seçiliyse sınır yoktur.
    limits.deviceBytes = userPrefs.hw_totalVramMB > 0 && userPrefs.vram_limit >= userPrefs.hw_totalVramMB
                             ? 0 : static_cast<std::size_t>(std::max(userPrefs.vram_limit, 512)) * MEGABYTE;
    limits.hostBytes = static_cast<std::size_t>(std::max(userPrefs.ram_limit, 1)) * MEGABYTE;
    Kcore::GpuMemory::setLimits(limits);

    if (appliedLanguage != userPrefs.language) {
        appliedLanguage = userPrefs.language;
        Kcore::Locale::setLanguage(userPrefs.language);
        const bool english = Kcore::Locale::english();
        Kcore::AppLog::installCrashHandler(Kcore::FatalDialog::runtimeTitle(english), Kcore::FatalDialog::crashMessage(english));
    }
    if (appliedCachePath != userPrefs.cache_path) {
        appliedCachePath = userPrefs.cache_path;
        Kui::ThumbnailCache::setRoot(userPrefs.cache_path);
    }
    if (appliedExportPath != userPrefs.default_export_path) {
        appliedExportPath = userPrefs.default_export_path;
        Kui::ExportDialog::setDefaultFolder(userPrefs.default_export_path);
        appState.editors.exportCtx.folder.clear();   // açık belgede de yeni klasörle başlasın
    }
}

void MainUI::newFrame() {
    applySettings();
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    GLFWwindow* workspace = startScreenVisible() ? nullptr : workspaceWindow();
    Kui::UiScale::setSize(userPrefs.interfaceSize);
    Kui::UiScale::beginFrame(workspace != nullptr ? workspace : windowHandle);
    ImGui::NewFrame();
}

void MainUI::renderPanels() {
    ImGuiIO& io = ImGui::GetIO();

    // Betik eklentileri: bekleyen belge değişiklikleri kare başında uygulanır, olaylar dağıtılır.
    updateScripts();

    // Iki yuzey de kullanicinin sectigi temayi izler; calisma alani daha siki olculer kullanir.
    if (currentMode == AppMode::WORKSPACE) {
        Kui::SircaTheme::apply(userPrefs.theme, Kui::ThemeSurface::WORKSPACE);
    } else {
        Kui::SircaTheme::apply(userPrefs.theme, Kui::ThemeSurface::WELCOME);
    }

    if (pendingCloseRequest) {
        pendingCloseRequest = false;
        requestApplicationClose();
    }

    updateStartScreenTransition(io.DeltaTime);

    // Gecis animasyonu surerken baslangic ekrani girdi almaz.
    const bool startScreenFocused = glfwGetWindowAttrib(windowHandle, GLFW_FOCUSED) != 0;
    if (startScreenSettled() && (currentMode == AppMode::START_SCREEN || startScreenFocused)) {
        processStartScreenInput();
    } else if (hasPendingDrop && currentMode == AppMode::WORKSPACE && pendingDrop.window != windowHandle) {
        // Çalışma alanına bırakılan görseller: sunumda etkin sayfanın arkasına sayfa, değilse ayrı belge.
        if (appState.pages.presentation) {
            const int first = addPagesFromImages(pendingDrop.paths, appState.pages.activeIndex + 1);
            if (first >= 0) switchPage(first);
        } else {
            for (const std::string& path : pendingDrop.paths) {
                if (Kui::FileDialogs::isSupportedImage(path)) pendingProjectImages.push_back(path);
            }
        }
        hasPendingDrop = false;
        pendingDrop.paths.clear();
    } else if (hasPendingDrop) {
        hasPendingDrop = false;
        pendingDrop.paths.clear();
    }

    leftPanel.update();   // arka planda okunan kart resimleri (çentik listesi de kullanır)
    windowResizer.update(windowHandle, startScreenSettled());

    // Baslangic penceresi gizliyken (centik modunda) paneller cizilmez; kuculurken
    // pencere cok daraldiginda yalnizca arka plan sahnesi kalir.
    constexpr float MIN_PANEL_WIDTH = 480.0f;
    constexpr float MIN_PANEL_HEIGHT = 240.0f;
    if (startScreenVisible() && io.DisplaySize.x >= MIN_PANEL_WIDTH && io.DisplaySize.y >= MIN_PANEL_HEIGHT) {
        backgroundPanel.render(io.DisplaySize.x, io.DisplaySize.y);
        bool themeToggleRequested = false;
        bool closeRequested = false;
        topPanel.render(windowHandle, io.DisplaySize.x, logoTextureId, appState.showPreferences,
                        themeToggleRequested, closeRequested);
        if (themeToggleRequested) {
            toggleTheme();
        }
        if (closeRequested) {
            requestApplicationClose();
        }
        leftPanel.render(io.DisplaySize.x, io.DisplaySize.y);

        rightPanel.setUntitledName(leftPanel.getNextUntitledName());
        rightPanel.render(io.DisplaySize.x, io.DisplaySize.y);

        renderRecoveryDialog();
        renderFoundProjects();
        renderExitConfirm();
    } else {
        rightPanel.update();   // başlangıç ekranı gizliyken de görselden proje oluşturma tamamlanır
    }
    // Ayrı belge olarak açılacak görseller: biri bitince sıradaki.
    if (!pendingProjectImages.empty() && !rightPanel.isBusy()) {
        const std::string next = pendingProjectImages.front();
        pendingProjectImages.erase(pendingProjectImages.begin());
        rightPanel.createFromImage(next);
    }

    // EĞER ÇALIŞMA ALANINDAYSAK, ONU DA ÇİZ
    if (currentMode == AppMode::WORKSPACE) {
        // Kütüphane kartı: açık belgenin sunum / sayfa bilgisi (Sunuma çevir, sayfa ekle / sil).
        leftPanel.setPageSummary(documentProject.id, appState.pages.presentation, appState.pages.count());
        // Kisayollar, geri al / yinele, katman islemleri, ardindan ayar + birlestirme
        // (hicbir sey degismediyse render bir sey yapmaz).
        // Çalışma alanı penceresi de dosya bırakmayı kabul eder.
        if (GLFWwindow* workspace = workspaceWindow(); workspace != nullptr && workspace != dropWindow) {
            glfwSetDropCallback(workspace, &MainUI::onFilesDropped);
            dropWindow = workspace;
        }
        // Sayfa şeridinin önceki karedeki isteği (sayfa değişimi karenin başında).
        handlePageRequest();
        handleDocumentRequest();
        // Gösterim: kısayollar, sayfa geçişi, sesler. Gösterimdeyken düzenleme kısayolları kapalı.
        presentationShow.update(appState, workspaceWindow());
        if (!presentationShow.active()) {
            processWorkspaceInput();
        } else if (appState.textEdit.layerId >= 0) {
            dropUnwrittenText();
            appState.textEdit = Kdata::TextEditData{};
        }
        Kui::LayerMemory::update(appState.layers, layerStack, workspaceHistory);
        workspaceHistory.handleAction(appState, layerStack);
        if (const std::string problem = smartObjects.handleAction(appState, layerStack); !problem.empty()) showDocumentMessage(problem, true);
        layerStack.handleAction(appState, adjustmentPipeline);
        clipboardPipeline.handleAction(appState, layerStack, adjustmentPipeline, selectionPipeline);
        if (appState.saveRequested) {
            appState.saveRequested = false;
            saveWorkspaceProject();
        }
        // Metin ve şekil katmanlarının piksel hali (yalnızca içerik değişince yeniden üretilir).
        textPipeline.update(appState, layerStack, appState.project.projectWidth);
        shapePipeline.update(appState, layerStack, appState.project.projectWidth);
        smartObjects.update(appState, layerStack);
        lightingPipeline.update(appState, layerStack);
        createMaterialLayer();
        materialPipeline.update(appState, layerStack);
        if (appState.tools.activeCanvasTool == Kdata::CanvasTool::TRANSFORM || appState.transformEdit.rasterizeRequested) {
            transformPipeline.update(appState, layerStack);
        }
        updateDisplayProfile();
        updatePrintProof();
        // Özellikler açıkken histogram ve düzenlenen ayarın girişi hazırlanır.
        const bool inspectorVisible = appState.editors.toolbars.properties && !appState.editors.script.open && !presentationShow.active();
        const bool watching = inspectorVisible && Kui::LayerAdjustments::findActive(appState.layers) != nullptr;
        adjustmentPipeline.watchAdjustment(watching ? appState.layers.activeAdjustmentId : -1);
        const bool rendered = adjustmentPipeline.render(appState.layers, layerStack);
        // Yakınlaşınca, kullanıcı durunca daha yüksek çözünürlüklü görünüm (yazarken önizleme yeter).
        const bool busy = ImGui::IsAnyMouseDown() || presentationShow.active() ||
                          appState.textEdit.historyHoldFrame + 1 >= ImGui::GetFrameCount();
        appState.viewport.detailTexture = detailPreview.update(appState, adjustmentPipeline, layerStack, &lightingPipeline, &materialPipeline,
                                                               rendered, busy, appState.viewport.screenScale, ImGui::GetTime());
        appState.colorTools.composite = inspectorVisible ? adjustmentPipeline.compositeHistogram() : nullptr;
        appState.colorTools.input = adjustmentPipeline.getAdjustmentInput();
        if (appState.assistant.measureRequested) {
            appState.assistant.measureRequested = false;
            appState.assistant.analysis = adjustmentPipeline.analyzeActiveLayer(
                appState.layers, layerStack, appState.selection.shapes);
            appState.assistant.measured = true;
        }
        presentationShow.renderMotion(appState, adjustmentPipeline, layerStack);
        presentationShow.renderTransition(appState);
        {
            // Seçili materyal katmanının derleme durumu (Özellikler paneli)
            const Kdata::LayerData& layers = appState.layers;
            const bool material = layers.activeLayerIndex >= 0 && layers.activeLayerIndex < static_cast<int>(layers.layers.size()) &&
                                  layers.layers[layers.activeLayerIndex].type == Kdata::LayerType::MATERIAL;
            appState.editors.nodeGraphCtx.activeLayerStatus =
                material ? materialPipeline.status(layers.layers[layers.activeLayerIndex].id) : std::string();
        }
        selectionPipeline.update(appState, io.DeltaTime);
        lightEffects.update(appState, layerStack, adjustmentPipeline, selectionPipeline);

        // YENİ MİMARİ: Workspace artık tamamen aptal. Sadece state pointer'ını alıp ekrana basacak.
        appState.editors.script.language = userPrefs.scriptLanguage;   // betik dili Ayarlar'dan
        layerThumbnails.update(appState.layers, layerStack, ImGui::GetTime());
        workspaceUI.render(&appState, io.DisplaySize.x, io.DisplaySize.y);
        updateWorkspaceFade(io.DeltaTime);

        // Tuvalin bu karedeki fırça / silgi noktaları piksel katmanına işlenir.
        retouchPipeline.update(appState, layerStack, adjustmentPipeline, selectionPipeline);
        paintPipeline.update(appState, layerStack, selectionPipeline, appState.project.projectWidth);
        clipboardPipeline.updateMove(appState, layerStack, adjustmentPipeline, selectionPipeline);
        magneticPipeline.update(appState, adjustmentPipeline);
        colorSelectPipeline.update(appState, layerStack, adjustmentPipeline);
        Kui::ColorPicker::update(appState, adjustmentPipeline);

        depthLayerEditor.render(appState, adjustmentPipeline, layerStack, workspaceUI.getViewportId());
        lightingEditor.render(appState, layerStack, workspaceUI.getViewportId());
        nodeGraphEditor.render(appState, adjustmentPipeline, workspaceUI.getViewportId());
        materialGallery.render(appState, adjustmentPipeline, layerStack, workspaceUI.getViewportId());
        lutGallery.render(appState, workspaceUI.getViewportId());

        // Dosya pencereleri (çalışma alanı penceresinin ortasında)
        if (saveAsDialog.render(appState, workspaceUI.getViewportId(), adjustmentPipeline.getTextureId())) {
            saveProjectAs();
        }
        if (importDialog.render(appState, workspaceUI.getViewportId())) {
            importImages();
        }
        printDialog.render(appState, workspaceUI.getViewportId(), [this](int index, std::vector<float>& rgba, int& width, int& height, Kdata::CropData& crop) {
            bool fullResolution = false;
            return renderPageComposite(index, rgba, width, height, crop, fullResolution);
        });
        subjectDialog.render(appState, layerStack, adjustmentPipeline, workspaceUI.getViewportId());
        if (const std::string merged = mergeDialog.render(appState, workspaceUI.getViewportId()); !merged.empty()) {
            pendingProjectImages.push_back(merged);     // sonuç yeni belge olarak açılır
        }
        if (exportDialog.render(appState, workspaceUI.getViewportId(), adjustmentPipeline.getTextureId(),
                                adjustmentPipeline.getProxyWidth(), adjustmentPipeline.getProxyHeight())) {
            exportImage();
        }
        presentationSettingsDialog.render(appState, workspaceUI.getViewportId());

        // Kare sonunda: durum degistiyse ve hicbir oge etkin degilse yeni geri alma adimi.
        // Fiziksel Katman editoru acikken askiya alinir (kendi gecmisi var).
        // Editörler açıkken geçmiş askıdadır; kapanınca tüm oturum tek adım olur.
        workspaceHistory.setSuspended(appState.editors.activeEditor == Kdata::ExclusiveEditor::ISO_DEPTH ||
                                      appState.editors.activeEditor == Kdata::ExclusiveEditor::LIGHTING ||
                                      appState.editors.activeEditor == Kdata::ExclusiveEditor::NODE_GRAPH ||
                                      appState.editors.activeEditor == Kdata::ExclusiveEditor::MATERIAL_GALLERY ||
                                      appState.colorTools.galleryOpen || Kui::LightEffects::holdsHistory(appState));
        // Art arda yazılan harfler tek geri alma adımıdır (metin aracı bekletir).
        workspaceHistory.captureIfChanged(appState, layerStack, ImGui::IsAnyItemActive() ||
                                          appState.textEdit.historyHoldFrame == ImGui::GetFrameCount() ||
                                          appState.shapeEdit.historyHoldFrame == ImGui::GetFrameCount());

        updateRecovery();

        if (appState.themeToggleRequested) {
            appState.themeToggleRequested = false;
            toggleTheme();
        }

        // Baslangic penceresinin yerini alan centik: pencere kuculup yaklasinca belirir,
        // pencere buyurken geri cekilir.
        const bool notchVisible =
            startScreenPhase == StartScreenPhase::HIDDEN ||
            (startScreenPhase == StartScreenPhase::COLLAPSING && startScreenMorph >= NOTCH_APPEAR_AT) ||
            (startScreenPhase == StartScreenPhase::EXPANDING && !notchPanel.hasExited());
        if (notchVisible && !workspaceClosing && !presentationShow.active()) {
            const NotchPanel::Result notch = notchPanel.render(
                workspaceUI.getViewportId(), logoTextureId, appState.project, leftPanel.getProjectStack()
            );
            if (notch.homeRequested) {
                showStartScreen();
            } else if (notch.openProjectId >= 0) {
                notchOpenRequest = notch.openProjectId;
            }
        }
    }

    // Tercihler, acildigi yuzeyin icinde acilir; calisma alaninin arkasina dusmez.
    const bool startScreenLeaving =
        startScreenPhase == StartScreenPhase::HIDDEN || startScreenPhase == StartScreenPhase::COLLAPSING;
    const ImGuiID preferencesHost =
        (currentMode == AppMode::WORKSPACE && startScreenLeaving) ? workspaceUI.getViewportId() : 0;
    preferencesPanel.render(appState.showPreferences, userPrefs, preferencesHost);

    syncStartScreenWithFocus();

    // Calisma alani solup bitti: simdi gercekten kapanir.
    if (workspaceClosing && workspaceCloseProgress >= 1.0f) {
        workspaceClosing = false;
        closeWorkspace();
    }

    // Centikten secilen proje kare sonunda acilir (bu karenin cizimi bitti).
    if (notchOpenRequest >= 0) {
        const int projectId = notchOpenRequest;
        notchOpenRequest = -1;
        openProject(projectId);
    }
}

void MainUI::renderDrawData() {
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}
