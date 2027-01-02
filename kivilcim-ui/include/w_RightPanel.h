#pragma once

#include "Data/ProjectData.h"
#include "Persistence/PsdImport.h"
#include <string>
#include <functional>
#include <memory>
#include <utility>
#include <atomic>
#include <thread>
#include <vector>

class CudaDynamicTexture;

// Baslangic ekraninin sag tarafi: "Yeni proje" paneli.
// Gorsel birakilinca / secilince proje aninda olusur ve acilir; bos tuval
// icin hazir boyutlar, arka plan secimi ve "Olustur ve ac" butonu sunar.
class RightPanel {
public:
    RightPanel();
    ~RightPanel();

    void render(float displayWidth, float displayHeight);

    static float getPanelWidth();

    // MainUI'den gelen callback'i kaydeder. Yeni proje olusturuldugunda tetiklenir.
    void setOnProjectCreatedCallback(std::function<void(const Kdata::ProjectData&)> callback) {
        onProjectCreated = callback;
    }

    // Ad alani bos birakilirsa kullanilacak ad (ornegin "İsimsiz proje 7").
    void setUntitledName(const std::string& name) { untitledName = name; }
    void setDefaultSaveDirectory(const std::string& directory) { projectSavePath = directory; }

    // Gorselden projeyi olusturur; gorsel arka planda okunur, hazir olunca callback tetiklenir.
    void createFromImage(const std::string& path);
    void openImageDialogAndCreate();

    // Pencerenin herhangi bir yerine birakilan dosyalar.
    void handleDroppedFiles(const std::vector<std::string>& paths);
    // Birlikte seçilen / bırakılan görsellerden ilki dışındakiler (proje açılınca sayfa olurlar).
    std::vector<std::string> takeExtraImages();
    // Yeni proje bir PSD'den geldiyse katmanları ve iletisi (yoksa nullptr); MainUI belgeyi açarken alır.
    std::shared_ptr<Kui::PsdImport::Result> takeLayeredDocument() { return std::exchange(layeredDocument, nullptr); }
    // "Sunum olarak aç" anahtarı: açıkken birlikte açılan görseller sayfa olur, kapalıyken ayrı belgeler.
    bool presentationRequested() const { return presentationMode; }
    // Görsel okuması (iş parçacığı) bitti mi; başlangıç ekranı gizliyken de her kare çağrılır.
    void update() { finishPendingImage(); }
    bool isBusy() const { return isProcessingImage.load(); }

    // Ctrl+N: bir sonraki karede ad alanina odaklanir.
    void focusNameField() { focusNameRequested = true; }

private:
    std::vector<std::string> extraImages;
    bool presentationMode = false;
    std::function<void(const Kdata::ProjectData&)> onProjectCreated;

    // --- Bos tuval formu ---
    char projectNameBuf[128];
    int docWidth, docHeight;
    int dimMetric, orientation, resolution, resMetric;
    int bgContentMode;
    float bgColor[3];
    int selectedPreset;
    // Tuvalin basılı boyutu (inç). docWidth/docHeight her zaman pikseldir; birim yalnızca alanların gösterimidir.
    double physicalWidth = 0.0;
    double physicalHeight = 0.0;

    std::string untitledName;
    std::string projectSavePath;
    std::string lastImageFolder;      // görsel seçicinin son açıldığı klasör (UTF-8)
    bool focusNameRequested = false;


    // Kisa sureli bilgi mesaji (desteklenmeyen dosya vb.)
    std::string statusMessage;
    double statusUntil = 0.0;

    // --- THREAD GÜVENLİĞİ ---
    std::atomic<bool> isProcessingImage{false};
    std::atomic<bool> isImageReadyForGPU{false};
    std::atomic<bool> imageLoadFailed{false};
    std::thread workerThread;
    std::string pendingImagePath;

    // Thread tarafından yazılıp ana döngü tarafından okunacak ham veriler
    unsigned char* rawResizedData = nullptr;
    std::shared_ptr<Kui::PsdImport::Result> layeredDocument;
    int loadedOrigW = 0;
    int loadedOrigH = 0;

    void startImageProcessing(const std::string& path);
    void finishPendingImage();
    void createBlankProject();
    Kdata::ProjectData buildProjectData(const std::string& name, const std::string& imagePath) const;
    std::string resolveName(const std::string& fallback) const;
    void showStatus(const std::string& message);

    void renderDropZone();
    void renderPresets();
    void renderSizeFields();
    void renderBackground();
    void renderAdvanced();
    void applyPreset(int presetIndex);
    void updatePresetFromSize();
    double dotsPerInch() const;
    void updatePhysicalFromPixels();
    void updatePixelsFromPhysical();
};
