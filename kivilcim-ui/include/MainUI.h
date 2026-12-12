#pragma once
#include <GLFW/glfw3.h>

#include <string>
#include <vector>

#include "imgui.h"
#include "w_RightPanel.h"
#include "w_TopPanel.h"
#include "w_BackgroundPanel.h"
#include "w_LeftPanel.h"
#include "Workspace.h"
#include "PreferencesPanel.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerStack.h"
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

    Kdata::WorkspaceStateData appState;

    Kdata::PreferenceData userPrefs;
    Kivilcim::UI::PreferencesPanel preferencesPanel;

    GLFWwindow* windowHandle;
    unsigned int logoTextureId;
    ImFont* logFont;

    // Calisma alanindaki gorselin proxy'si ve tahribatsiz ayar hatti.
    // Proje acilinca yuklenir, calisma alani kapaninca serbest birakilir.
    Kui::AdjustmentPipeline adjustmentPipeline;

    // Katmanların GPU içeriği ve yapısal işlemleri; Fiziksel Katman editörü.
    Kui::LayerStack layerStack;
    Kui::DepthLayerEditor depthLayerEditor;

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

    void openProject(int projectId);
    void toggleTheme();
    void savePreferences();
    void closeWorkspace();
    void processStartScreenInput();

public:
    MainUI(GLFWwindow* window);
    ~MainUI();

    void newFrame();
    void renderPanels();
    void renderDrawData();
};
