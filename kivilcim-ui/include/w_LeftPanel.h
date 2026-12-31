#pragma once
#include <vector>
#include <string>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <imgui.h>

#include "Data/ProjectData.h"
#include "Persistence/LibraryLoader.h"
#include "Persistence/ProjectFinder.h"

// Baslangic ekraninin sol tarafi: "kaldigin yerden devam et" karti,
// proje kutuphanesi (arama, siralama, favoriler), cop kutusu ve eklentiler.
class LeftPanel {
public:
    enum class SortMode {
        LAST_OPENED = 0,
        CREATED,
        NAME
    };

    void render(float displayWidth, float displayHeight);

    // Her kare: arka planda okunan küçük resimleri kartlara işler.
    void update();

    // Kütüphane kısayolları: oklar kart seçer, Enter açar, F2 adlandırır, Delete çöpe taşır.
    void handleKeyboard();

    // Projeyi kutuphanenin basina ekler ve atanan kimligi dondurur.
    int addProjectToStack(Kdata::ProjectData newProject);
    void loadWorkspace();
    void saveWorkspace();
    // Kütüphanenin üstünde, "Tamam" denene kadar duran uyarı.
    void showNotice(std::string text) { libraryNotice = std::move(text); }

    const std::vector<Kdata::ProjectData>& getProjectStack() const { return projectStack; }

    // İstenen ID'ye sahip projenin referansını döndüren yardımcı (kartı henüz okunmadıysa o anda okur)
    Kdata::ProjectData* getProjectByID(int id) {
        for (auto& p : projectStack) {
            if (p.id == id) {
                finishLoading(p);
                return &p;
            }
        }
        return nullptr;
    }

    // Projenin son acilma zamanini simdi olarak isaretler ve kutuphaneyi kaydeder.
    void markProjectOpened(int projectId);
    // Yeni proje için kimlik ayırır (Farklı kaydet: kayıt başarılı olunca addProjectToStack). Kayıt klasörü numaradan geldiği için (kivilcim_N) diskte klasörü bulunan numaralar atlanır:
    // liste silinmiş olsa bile (yeniden kurulum) yeni proje eskisinin üstüne yazmaz.
    int reserveProjectId(const std::string& projectsFolder);

    // Diskte bulunan projeleri listeye ekler; numarası listede başka projedeyse klasör boş bir numaraya taşınır.
    // Eklenemeyenlerin sayısını döndürür.
    int adoptProjects(const std::vector<Kui::FoundProject>& found);
    // "Listede olmayanları bul" düğmesi.
    void setOnFindProjectsCallback(std::function<void()> callback) { onFindProjects = std::move(callback); }

    // Bir sonraki adsiz proje icin onerilen ad ("İsimsiz proje 7").
    std::string getNextUntitledName() const;

    // En son calisilan projeyi acma istegi gonderir. Proje yoksa false.
    bool openMostRecent();

    // Kart tiklandiginda veya "Ac" butonuna basildiginda tetiklenir.
    void setOnProjectOpenRequestedCallback(std::function<void(int)> callback) {
        onProjectOpenRequested = callback;
    }

    // "Görsel aç" butonu: form doldurmadan gorselden proje baslatma istegi.
    void setOnQuickOpenRequestedCallback(std::function<void()> callback) {
        onQuickOpenRequested = callback;
    }

    // "Hazır şablonlar" kartına tıklandı (şablon kimliği).
    void setOnTemplateChosenCallback(std::function<void(const std::string&)> callback) {
        onTemplateChosen = std::move(callback);
    }

    // Açık belgenin sunum / sayfa bilgisi değişti (kart rozeti ve süzgeç).
    void setPageSummary(int projectId, bool presentation, int pageCount);

private:
    std::vector<Kdata::ProjectData> projectStack;
    int projectCounter = 1;

    Kui::LibraryLoader loader;
    std::unordered_set<int> pendingCards;   // küçük resmi ve sayfa özeti henüz okunmayan projeler
    void finishLoading(Kdata::ProjectData& project);
    void applyCard(Kdata::ProjectData& project, const Kui::LibraryLoader::Result& result);

    // Proje listesi sağlam okunamadıysa: ilk kayıttan önce özgün dosyanın kopyası ayrılır.
    bool preserveLibraryFile = false;
    std::string libraryNotice;      // kullanıcıya gösterilen uyarı ("Tamam" ile kapanır)

    std::function<void(int)> onProjectOpenRequested;
    std::function<void()> onQuickOpenRequested;
    std::function<void()> onFindProjects;
    std::function<void(const std::string&)> onTemplateChosen;

    // Kütüphane süzgeci: tüm çalışmalar, yalnızca görseller, yalnızca sunumlar.
    enum class LibraryFilter { ALL = 0, IMAGES, PRESENTATIONS };
    LibraryFilter libraryFilter = LibraryFilter::ALL;
    bool templatesOpen = true;

    // --- Kutuphane gorunum durumu ---
    char searchBuffer[128] = {};
    SortMode sortMode = SortMode::LAST_OPENED;
    bool showFavoritesOnly = false;
    std::unordered_map<int, float> tileHover;   // proje id → hover animasyonu (0-1)
    bool showTrash = false;

    // --- Klavye seçimi ---
    int selectedId = -1;
    bool scrollToSelected = false;
    int contextMenuId = -1;              // bu karede sağ tık menüsü açılacak kart
    std::vector<int> gridOrder;          // ızgaradaki proje kimlikleri, ekrandaki sırayla
    int gridColumns = 1;
    bool showPlugins = false;   // "Eklentiler" sekmesi (kütüphane yerine eklenti yönetimi)

    // --- Acilir pencere istekleri ---
    bool renameRequested = false;
    int renameTargetId = -1;
    char renameBuffer[128] = {};

    bool deleteRequested = false;
    int deleteTargetId = -1;   // -1: cop kutusunun tamamini bosalt

    const Kdata::ProjectData* findMostRecent() const;
    std::vector<int> visibleProjectIndices() const;
    int trashCount() const;

    void requestOpen(int projectId);
    void renderHero();
    void renderToolbar();
    void renderLibraryNotice();
    bool renderSectionTabs();   // "Kütüphane | Eklentiler"; sekme değişirse true
    void renderGrid();
    void renderFindButton();
    void renderFilter(float rowCenter);
    void renderTemplates();   // "Hazır şablonlar" alt başlığı ve kartları
    void renderTile(Kdata::ProjectData& project, float tileWidth, float tileHeight);
    void renderTileMenu(Kdata::ProjectData& project);
    void beginRename(const Kdata::ProjectData& project);
    void askDelete(int projectId);
    void removeSelected();
    void renderPopups();

    void toggleFavorite(int projectId);
    void moveToTrash(int projectId);
    void restoreFromTrash(int projectId);
    void deletePermanently(int projectId);
    void emptyTrash();
    void showInExplorer(const Kdata::ProjectData& project) const;
};
