#pragma once
#include <GLFW/glfw3.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "Platform/WindowResizer.h"
#include "imgui.h"
#include "w_RightPanel.h"
#include "w_TopPanel.h"
#include "w_BackgroundPanel.h"
#include "w_LeftPanel.h"
#include "w_NotchPanel.h"
#include "Workspace.h"
#include "PreferencesPanel.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/DetailPreview.h"
#include "Processing/PrintProofing.h"
#include "Processing/LayerStack.h"
#include "Processing/LayerThumbnails.h"
#include "Processing/LightEffects.h"
#include "Processing/SelectionPipeline.h"
#include "Processing/PaintPipeline.h"
#include "Processing/TextPipeline.h"
#include "Processing/ShapePipeline.h"
#include "Processing/SmartObjects.h"
#include "Processing/TransformPipeline.h"
#include "Processing/ClipboardPipeline.h"
#include "Processing/ColorPicker.h"
#include "Processing/ColorSelectPipeline.h"
#include "Processing/MagneticLassoPipeline.h"
#include "Processing/RetouchPipeline.h"
#include "Processing/LightingPipeline.h"
#include "Processing/MaterialPipeline.h"
#include "Tools/LightingEditor.h"
#include "Tools/LutGallery.h"
#include "Tools/MaterialGallery.h"
#include "Tools/NodeGraphEditor.h"
#include "Dialogs/SaveAsDialog.h"
#include "Dialogs/ExportDialog.h"
#include "Dialogs/MergeDialog.h"
#include "Dialogs/SubjectDialog.h"
#include "Dialogs/PrintDialog.h"
#include "Dialogs/ImportDialog.h"
#include "Dialogs/RecoveryDialog.h"
#include "Dialogs/FoundProjectsDialog.h"
#include "Persistence/RecoveryStore.h"
#include "Presentation/PresentationSettingsDialog.h"
#include "Presentation/PresentationShow.h"
#include "Processing/WorkspaceHistory.h"
#include "Tools/DepthLayerEditor.h"
#include "Shaders/LiquidShader.cuh"

namespace Kui { struct PageSnapshot; }
namespace Kplugin { struct DocumentSnapshot; struct DocumentChange; struct ChangeResult; }

// YENİ: Motorun ve arayüzün tek gerçek veri kaynağı
#include "Data/WorkspaceStateData.h"

enum class AppMode {
    START_SCREEN,
    WORKSPACE
};

class MainUI {
private:
    Kui::WindowResizer windowResizer;   // çerçevesiz başlangıç penceresinin kenarları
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

    // --- Sayfalar (MainUIPages.cpp) ---
    // appState.project etkin sayfayı gösterir (görsel, boyut, renk); kütüphanedeki proje burada durur.
    Kdata::ProjectData documentProject{0, ""};
    // Açık belgenin kaydı kısmen okunamadı: üzerine ilk yazmadan önce klasörü yedeklenir (saveWorkspaceProject).
    bool documentDamaged = false;
    // Etkin olmayan, kaydedilmemiş değişikliği olan sayfaların RAM kopyası (sayfa kimliği).
    std::unordered_map<int, std::shared_ptr<Kui::PageSnapshot>> pageMemory;
    // Açılacak yeni belgenin PSD'den gelen katmanları (openProject alır).
    std::shared_ptr<Kui::PsdImport::Result> pendingLayers;
    // Sayfa küçük resimlerinin CPU kopyası (satır 0 alt kenar) ve diske yazılmamış olanlar.
    struct ThumbnailPixels {
        std::vector<unsigned char> rgba;
        int width = 0;
        int height = 0;
    };
    std::unordered_map<int, ThumbnailPixels> thumbnailPixels;
    std::set<int> previewsToWrite;
    // Proje açılınca sayfa olarak eklenecek görseller (birden çok görsel birlikte açıldı / bırakıldı).
    std::vector<std::string> pendingPageImages;
    std::vector<std::string> pendingProjectImages;   // sırayla ayrı belge olarak açılacak görseller
    bool pendingPresentation = false;                // açılan yeni proje sunum olarak başlar
    GLFWwindow* dropWindow = nullptr;   // sürükle-bırak bağlanmış çalışma alanı penceresi

    [[nodiscard]] Kdata::ProjectData pageProject(const Kdata::PageData& page) const;
    void applyPageToProject();
    void releasePageContent();
    void loadActivePage(const Kui::PageSnapshot* snapshot);
    void leaveActivePage();
    void dropUnwrittenText();    // düzenlenen metin boşsa ya da hâlâ örnekse katmanı kaldırır
    void switchPage(int index);
    void handlePageRequest();
    void handleDocumentRequest();   // üst bardaki belge sekmeleri ve aktarma
    // Başka bir belgenin (ya da bu belgenin diskteki) sayfasını ekran dışında tam çözünürlükte üretir.
    bool renderStoredPage(const Kdata::ProjectData& document, const Kdata::PageData& page, const Kui::PageSnapshot* snapshot,
                          std::vector<float>& composite, int& width, int& height, Kdata::CropData& crop);
    // Kayıttaki bir sayfanın kırpılmış çizimi (RGBA8, satır 0 alt kenar).
    bool renderSourcePage(int projectId, int pageId, std::vector<unsigned char>& rgba, int& width, int& height);
    bool transferPage(const Kdata::TransferRequest& request, std::string& message);
    void refreshPageLinks(Kdata::PageData& page);   // bağlantılı içerik: kaynak yeniyse yenilenir
    // Sunum şablonundan yeni proje (kütüphanede "Hazır şablonlar"); başarılıysa proje kimliği, değilse -1.
    int createFromTemplate(const std::string& templateId);
    void showDocumentMessage(const std::string& text, bool error);
    void reportDamagedDocument();   // documentDamaged'ı işaretler ve kullanıcıya söyler
    void rememberOpenDocument();
    void loadPageThumbnails();
    void releasePageThumbnails();
    void setPageThumbnail(Kdata::PageData& page, ThumbnailPixels pixels);
    void captureActiveThumbnail();
    int addPagesFromImages(const std::vector<std::string>& paths, int insertAt);
    // Görselleri etkin sayfaya katman olarak ekler (sığmıyorsa küçültülür, ortalanır); eklenen katman sayısı.
    int addLayersFromImages(const std::vector<std::string>& paths);
    void importImages();        // İçe aktar penceresi onaylanınca
    void addBlankPage(int insertAt, bool activate = true);
    void duplicatePage(int index);
    void removePage(int index);
    void movePage(int from, int to);
    [[nodiscard]] bool workspaceDirty() const;
    bool savePages(const Kdata::ProjectData& target, bool everything);
    [[nodiscard]] std::string uniquePageName(const std::string& base) const;

    Kdata::PreferenceData userPrefs;
    std::string appliedCachePath;
    std::string appliedExportPath;
    void applySettings();
    Kivilcim::UI::PreferencesPanel preferencesPanel;

    GLFWwindow* windowHandle;
    unsigned int logoTextureId;
    ImFont* logFont;

    // Calisma alanindaki gorselin proxy'si ve tahribatsiz ayar hatti.
    // Proje acilinca yuklenir, calisma alani kapaninca serbest birakilir.
    Kui::AdjustmentPipeline adjustmentPipeline;
    Kui::DetailPreview detailPreview;              // yakınlaşınca keskin görünüm
    // Önizlemenin çevrildiği ekran profili: çalışma alanı penceresinin bulunduğu monitörünki.
    std::uintptr_t displayMonitor = 0;
    void updateDisplayProfile();
    void applyDisplayProfile(const Krender::ColorProfile* profile);
    void updatePrintProof();
    Kui::PrintProofing printProofing;

    // Katmanların GPU içeriği ve yapısal işlemleri; Fiziksel Katman editörü.
    Kui::LayerStack layerStack;
    Kui::LightEffects lightEffects;
    Kui::LayerThumbnails layerThumbnails;   // Katmanlar panelindeki küçük resimler
    Kui::SelectionPipeline selectionPipeline;
    Kui::PaintPipeline paintPipeline;
    Kui::TransformPipeline transformPipeline;
    Kui::TextPipeline textPipeline;
    Kui::ShapePipeline shapePipeline;
    Kui::SmartObjects smartObjects;
    Kui::ClipboardPipeline clipboardPipeline;
    Kui::MagneticLassoPipeline magneticPipeline;
    Kui::ColorSelectPipeline colorSelectPipeline;   // sihirli değnek ve renk aralığı
    Kui::RetouchPipeline retouchPipeline;           // klonlama, iyileştirme, içerikle doldurma
    Kui::LightingPipeline lightingPipeline;
    Kui::MaterialPipeline materialPipeline;
    Kui::LightingEditor lightingEditor;
    Kui::NodeGraphEditor nodeGraphEditor;
    Kui::MaterialGallery materialGallery;
    Kui::LutGallery lutGallery;
    Kui::SaveAsDialog saveAsDialog;
    Kui::ExportDialog exportDialog;
    Kui::ImportDialog importDialog;
    Kui::MergeDialog mergeDialog;
    Kui::SubjectDialog subjectDialog;
    Kui::PrintDialog printDialog;
    Kui::PresentationSettingsDialog presentationSettingsDialog;
    Kui::PresentationShow presentationShow;   // tam ekran gösterim ve sunum sesleri
    Kui::DepthLayerEditor depthLayerEditor;
    Kui::WorkspaceHistory workspaceHistory;

    // --- Surukle-birak (GLFW drop callback) ---
    struct PendingDrop {
        std::vector<std::string> paths;
        GLFWwindow* window = nullptr;   // bırakıldığı pencere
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

    // --- Otomatik kayıt ve çökme kurtarma (MainUIRecovery.cpp) ---
    Kui::RecoveryStore recoveryStore;
    Kui::RecoveryDialog recoveryDialog;
    std::vector<Kui::RecoveryStore::Entry> recoveries;  // karar bekleyen kopyalar (açılışta bulunur)
    bool recoveryPostponed = false;                     // "Daha sonra": yalnızca o proje açılırken yeniden sorulur
    const Kui::RecoveryStore::Entry* openingRecovery = nullptr;   // openProject bu kopyadan açar
    double recoveryClock = 0.0;                         // son kopya, kayıt ya da açılış anı (ImGui zamanı)
    std::uint64_t recoveryRevision = 0;                 // son kopyadaki geçmiş sürümü
    bool recoveryActivity = false;                      // son kopyadan beri kullanıcı bir şey yaptı mı
    // Diskte duran ama listede olmayan projeler (program yeniden kurulduysa liste boştur).
    Kui::FoundProjectsDialog foundProjectsDialog;
    bool projectSearchPending = true;   // açılışta bir kez
    void renderFoundProjects();
    void findUnlistedProjects();        // düğmeyle: daha önce eklenmeyenler de gösterilir

    void updateRecovery();              // çalışma alanı karesinin sonunda: zamanı gelince kopya
    void writeRecoveryCopy();
    void resetRecoveryClock();
    void renderRecoveryDialog();
    bool offerRecovery(int projectId);  // projenin bekleyen kopyası varsa sorar (true: açılış bekler)
    void openRecovered(const Kui::RecoveryStore::Entry& entry);
    void applyRecovery(const Kui::RecoveryStore::Entry& entry);   // openProject içinden: sayfalar kopyadan

    void openProject(int projectId);
    std::chrono::steady_clock::time_point lastLibraryOpen{};   // kütüphaneden son açılış (çift tıklama süzgeci)
    void toggleTheme();
    void savePreferences();
    std::string appliedLanguage;   // applySettings'in son uyguladığı arayüz dili
    void closeWorkspace();
    void saveWorkspaceProject();
    void saveProjectAs();       // Farklı kaydet penceresi onaylanınca
    void exportImage();         // Dışa aktar penceresi onaylanınca
    bool writeExport(std::string& message);   // exportCtx'e göre yazar (Dışa aktar penceresi ve eklenti betikleri)

    // --- Betik eklentileri (MainUIScripts.cpp) ---
    [[nodiscard]] Kplugin::DocumentSnapshot scriptSnapshot() const;
    Kplugin::ChangeResult applyScriptChange(const Kplugin::DocumentChange& change);
    void updateScripts();       // her kare: betik sunucusu, iletiler
    bool renderPageComposite(int index, std::vector<float>& composite, int& width, int& height, Kdata::CropData& crop,
                             bool& fullResolution);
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

    void setDefaultCursor(GLFWcursor* cursor) { windowResizer.setDefaultCursor(cursor); }

    // Başlangıç penceresi gizliyken arka plan sahnesi çizilmez.
    bool isStartScreenVisible() const { return startScreenVisible(); }
    // Gösterim, pencere geçişi ya da eklenti betiği sürerken kare hızı düşürülmez.
    bool needsFullRate() const;
};
