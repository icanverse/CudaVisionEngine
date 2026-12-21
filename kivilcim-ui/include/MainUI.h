#pragma once
#include <GLFW/glfw3.h>

#include <cstdint>
#include <string>
#include <vector>

#include "imgui.h"
#include "w_RightPanel.h"
#include "w_TopPanel.h"
#include "w_BackgroundPanel.h"
#include "w_LeftPanel.h"
#include "w_NotchPanel.h"
#include "Workspace.h"
#include "PreferencesPanel.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerStack.h"
#include "Processing/SelectionPipeline.h"
#include "Processing/PaintPipeline.h"
#include "Processing/TextPipeline.h"
#include "Processing/ClipboardPipeline.h"
#include "Processing/MagneticLassoPipeline.h"
#include "Processing/LightingPipeline.h"
#include "Processing/MaterialPipeline.h"
#include "Tools/LightingEditor.h"
#include "Tools/NodeGraphEditor.h"
#include "Dialogs/SaveAsDialog.h"
#include "Dialogs/ExportDialog.h"
#include "Processing/WorkspaceHistory.h"
#include "Tools/DepthLayerEditor.h"
#include "Shaders/LiquidShader.cuh"

// YENİ: Motorun ve arayüzün tek gerçek veri kaynağı
#include "Data/WorkspaceStateData.h"

enum class AppMode {
    START_SCREEN,
    WORKSPACE
};

class MainUI {
private:
    TopPanel topPanel;
    LeftPanel leftPanel;
    RightPanel rightPanel;
    BackgroundPanel backgroundPanel;

    AppMode currentMode = AppMode::START_SCREEN;
    Workspace workspaceUI;

    // Çalışma alanı açıkken başlangıç penceresi gizlenir ve yerini çentik alır.
    // Geçiş animasyonludur: pencere solarak çentiğin yerine küçülür, dönüşte
    // çentikten büyüyerek açılır.
    enum class StartScreenPhase { VISIBLE, COLLAPSING, HIDDEN, EXPANDING };
    struct ScreenRect {
        int x = 0;
        int y = 0;
        int width = 0;
        int height = 0;
    };

    NotchPanel notchPanel;
    StartScreenPhase startScreenPhase = StartScreenPhase::VISIBLE;
    float startScreenMorph = 0.0f;      // 0 = tam pencere, 1 = çentik
    ScreenRect startScreenRect;         // animasyonun başladığı tam pencere dikdörtgeni
    ScreenRect startScreenRestoreRect;  // gizliyken pencerenin bekleyeceği normal boyut
    bool startScreenWasMaximized = false;
    bool startScreenHadFocus = false;   // odak çalışma alanına geçince çentiğe küçülmek için

    // Çalışma alanı penceresi açılırken belirir, kapanırken solar.
    float workspaceFade = 1.0f;         // 0 → 1
    bool workspaceClosing = false;
    float workspaceCloseProgress = 0.0f;
    int notchOpenRequest = -1;          // çentikten seçilen proje (kare sonunda açılır)
    bool exitConfirmRequested = false;  // çalışma alanı açıkken kapatma onayı

    Kdata::WorkspaceStateData appState;

    Kdata::PreferenceData userPrefs;
    Kivilcim::UI::PreferencesPanel preferencesPanel;

    GLFWwindow* windowHandle;
    unsigned int logoTextureId;
    ImFont* logFont;

    // Calisma alanindaki gorselin proxy'si ve tahribatsiz ayar hatti.
    // Proje acilinca yuklenir, calisma alani kapaninca serbest birakilir.
    Kui::AdjustmentPipeline adjustmentPipeline;
    // Önizlemenin çevrildiği ekran profili: çalışma alanı penceresinin bulunduğu monitörünki.
    std::uintptr_t displayMonitor = 0;
    void updateDisplayProfile();

    // Katmanların GPU içeriği ve yapısal işlemleri; Fiziksel Katman editörü.
    Kui::LayerStack layerStack;
    Kui::SelectionPipeline selectionPipeline;
    Kui::PaintPipeline paintPipeline;
    Kui::TextPipeline textPipeline;
    Kui::ClipboardPipeline clipboardPipeline;
    Kui::MagneticLassoPipeline magneticPipeline;
    Kui::LightingPipeline lightingPipeline;
    Kui::MaterialPipeline materialPipeline;
    Kui::LightingEditor lightingEditor;
    Kui::NodeGraphEditor nodeGraphEditor;
    Kui::SaveAsDialog saveAsDialog;
    Kui::ExportDialog exportDialog;
    Kui::DepthLayerEditor depthLayerEditor;
    Kui::WorkspaceHistory workspaceHistory;

    // --- Surukle-birak (GLFW drop callback) ---
    struct PendingDrop {
        std::vector<std::string> paths;
        float screenX = 0.0f;   // isletim sistemi ekran koordinati
        float screenY = 0.0f;
        float localX = 0.0f;    // pencere ici koordinat
        float localY = 0.0f;
    };
    static PendingDrop pendingDrop;
    static bool hasPendingDrop;
    static void onFilesDropped(GLFWwindow* window, int count, const char** paths);

    // Alt+F4 / işletim sistemi kapatma isteği doğrudan kapatmaz, MainUI karar verir.
    static bool pendingCloseRequest;
    static void onWindowCloseRequested(GLFWwindow* window);

    // Yeni çalışma alanı penceresi görünmez (opaklık 0) açılır, sonra belirir.
    static void (*backendShowWindow)(ImGuiViewport* viewport);
    static ImGuiID fadeInViewportId;
    static void showPlatformWindow(ImGuiViewport* viewport);

    void openProject(int projectId);
    void toggleTheme();
    void savePreferences();
    void closeWorkspace();
    void saveWorkspaceProject();
    void saveProjectAs();       // Farklı kaydet penceresi onaylanınca
    void exportImage();         // Dışa aktar penceresi onaylanınca
    void processWorkspaceInput();
    // Materyal grafiğinden / menüden gelen "materyal katmanı oluştur" isteği (seçim maske olur).
    void createMaterialLayer();
    void processStartScreenInput();
    void showStartScreen();
    void hideStartScreen();
    void requestApplicationClose();
    void renderExitConfirm();
    void syncStartScreenWithFocus();
    void updateStartScreenTransition(float deltaTime);
    void updateWorkspaceFade(float deltaTime);
    void beginWorkspaceClose();
    bool startScreenVisible() const { return startScreenPhase != StartScreenPhase::HIDDEN; }
    bool startScreenSettled() const { return startScreenPhase == StartScreenPhase::VISIBLE; }
    GLFWwindow* workspaceWindow() const;

public:
    MainUI(GLFWwindow* window);
    ~MainUI();

    void newFrame();
    void renderPanels();
    void renderDrawData();

    // Başlangıç penceresi gizliyken arka plan sahnesi çizilmez.
    bool isStartScreenVisible() const { return startScreenVisible(); }
};
