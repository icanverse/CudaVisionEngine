#include "w_RightPanel.h"
#include "Platform/Locale.h"
#include "Codec/RawDecoder.h"
#include "Import/ImageReader.h"
#include "Persistence/FileDialogs.h"
#include "w_TopPanel.h"
#include "imgui.h"

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <iterator>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#include <shlobj.h>
#endif

#include "Layers/ToolboxIconButton.h"
#include "Persistence/ThumbnailCache.h"
#include "Theme/SircaWidgets.h"
#include "Dialogs/DialogFrame.h"
#include "TextureUtility/CudaDynamicTexture.cuh"
#include "TextureUtility/TextureUtility.h"
#include "Theme/SircaTheme.h"

using Kcore::tr;

// İsimsiz namespace: Sadece bu dosyaya özel yardımcılar
namespace {

constexpr float PANEL_WIDTH = 420.0f;
constexpr float PANEL_MARGIN = 15.0f;
constexpr float FOOTER_SPACE = 22.0f;
constexpr float DROP_ZONE_HEIGHT = 132.0f;
constexpr int MAX_CANVAS_SIZE = 16384;
constexpr double CM_PER_INCH = 2.54;
constexpr float CREATE_BUTTON_HEIGHT = 46.0f;
constexpr float CREATE_BUTTON_GAP = 12.0f;
constexpr float FORM_SCROLL_MARGIN = 8.0f;      // kaydırma çubuğu panelin kenar boşluğunda durur

using Kui::FontRole;
using Kui::SircaTheme;

const Kui::ThemePalette& pal() {
    return SircaTheme::palette();
}

ImU32 col(const ImVec4& color) {
    return SircaTheme::u32(color);
}

struct CanvasPreset {
    const char* name;
    const char* detail;
    int width;
    int height;
    int dpi;
};

const CanvasPreset PRESETS[] = {
    { "1080p",  "1920×1080", 1920, 1080, 72 },
    { "4K",     "3840×2160", 3840, 2160, 72 },
    { "Kare",   "2048×2048", 2048, 2048, 72 },
    { "Hikaye", "1080×1920", 1080, 1920, 72 },
    { "A4",     "300 dpi",   2480, 3508, 300 },
    { "Özel",   "Elle gir",  0,    0,    0 },
};
constexpr int PRESET_COUNT = static_cast<int>(sizeof(PRESETS) / sizeof(PRESETS[0]));
constexpr int CUSTOM_PRESET = PRESET_COUNT - 1;

const char* IMAGE_EXTENSIONS[] = { ".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif", ".avif", ".bmp", ".tga", ".tif", ".tiff", ".psd", ".psb" };

std::string lowerExtension(const std::string& path) {
    const std::string extension8 = Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(path).extension());
    std::string extension = extension8;
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return extension;
}

bool isSupportedImage(const std::string& path) {
    const std::string extension = lowerExtension(path);
    return std::any_of(std::begin(IMAGE_EXTENSIONS), std::end(IMAGE_EXTENSIONS),
                       [&extension](const char* candidate) { return extension == candidate; }) ||
           Kio::RawDecoder::isRawExtension(extension);
}

std::string fileStem(const std::string& path) {
    return Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(path).stem());
}

void sectionLabel(const char* text) {
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    SircaTheme::pushFont(FontRole::SMALL);
    ImGui::TextColored(pal().textMuted, "%s", text);
    SircaTheme::popFont();
}

// İşletim sistemi pencereleri (Kui::FileDialogs: Unicode, yol UTF-8 döner).
std::string openFolderDialog(const std::string& initialUtf8) {
    return Kui::FileDialogs::pickFolder(initialUtf8, tr("Proje kayıt klasörünü seç"));
}

} // namespace

RightPanel::RightPanel() {
    memset(projectNameBuf, 0, sizeof(projectNameBuf));
    docWidth = 1920;
    docHeight = 1080;
    dimMetric = 0;
    orientation = 1;
    resolution = 72;
    resMetric = 0;
    bgContentMode = 0;
    bgColor[0] = 1.0f; bgColor[1] = 1.0f; bgColor[2] = 1.0f;
    selectedPreset = 0;

    untitledName = tr("İsimsiz proje");
    updatePhysicalFromPixels();
}

RightPanel::~RightPanel() {
    // THREAD GÜVENLİĞİ: Arka planda okuma yaparken pencere kapanırsa bekle!
    if (workerThread.joinable()) {
        workerThread.join();
    }

    if (rawResizedData) {
        std::free(rawResizedData);
        rawResizedData = nullptr;
    }
}

float RightPanel::getPanelWidth() {
    return PANEL_WIDTH;
}

// =====================================================================
// GORSELDEN PROJE
// =====================================================================

void RightPanel::createFromImage(const std::string& path) {
    if (isProcessingImage.load() || path.empty()) {
        return;
    }

    if (!isSupportedImage(path)) {
        showStatus(tr("Desteklenmeyen dosya türü: ") + lowerExtension(path));
        return;
    }

    pendingImagePath = path;
    startImageProcessing(path);
}

void RightPanel::openImageDialogAndCreate() {
    if (isProcessingImage.load()) {
        return;
    }

    // Birden çok görsel seçilirse ilki projeyi kurar, diğerleri projenin sayfaları olur.
    const std::vector<std::string> paths = Kui::FileDialogs::openFiles(
        lastImageFolder, tr("Görselden proje oluştur"), tr("Görseller"), Kui::FileDialogs::imageExtensions());
    if (!paths.empty()) {
        lastImageFolder = Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(paths.front()).parent_path());
        extraImages.assign(paths.begin() + 1, paths.end());
        createFromImage(paths.front());
    }
}

std::vector<std::string> RightPanel::takeExtraImages() {
    std::vector<std::string> result = std::move(extraImages);
    extraImages.clear();
    return result;
}

void RightPanel::handleDroppedFiles(const std::vector<std::string>& paths) {
    if (paths.empty()) {
        return;
    }
    if (isProcessingImage.load()) {
        showStatus(tr("Önceki görsel hazırlanıyor, bitince yeniden bırak"));
        return;
    }

    std::vector<std::string> images;
    for (const auto& path : paths) {
        if (isSupportedImage(path)) images.push_back(path);
    }
    if (!images.empty()) {
        // İlk görsel projeyi kurar, diğerleri projenin sayfaları olur.
        extraImages.assign(images.begin() + 1, images.end());
        createFromImage(images.front());
        return;
    }

    showStatus(tr("Desteklenmeyen dosya türü: ") + lowerExtension(paths.front()));
}

void RightPanel::startImageProcessing(const std::string& path) {
    if (workerThread.joinable()) {
        workerThread.join(); // Varsa önceki thread'i temizle
    }

    isProcessingImage = true;
    imageLoadFailed = false;
    std::string pathCopy = path;

    // Bağımsız ve güvenli iş parçacığı (Thread) oluşturuluyor
    workerThread = std::thread([this, pathCopy]() {
        int originalWidth = 0;
        int originalHeight = 0;

        unsigned char* resizedPixels = TextureUtility::loadResizedPixels(
            pathCopy, 256, 144, originalWidth, originalHeight
        );

        if (!resizedPixels) {
            this->imageLoadFailed = true;
            return;
        }

        if (Kui::PsdImport::isPsd(pathCopy)) {
            auto document = std::make_shared<Kui::PsdImport::Result>();
            Kui::PsdImport::read(pathCopy, *document);
            this->layeredDocument = std::move(document);
        }

        // Kütüphane bir sonraki açılışta görseli yeniden çözmesin.
        Kui::ThumbnailCache::store(pathCopy, 256, 144, resizedPixels, originalWidth, originalHeight);

        this->loadedOrigW = originalWidth;
        this->loadedOrigH = originalHeight;
        this->rawResizedData = resizedPixels;

        // Atomik bayrak: Ana thread (ImGui) artık dokuyu GPU'ya atabilir
        this->isImageReadyForGPU = true;
    });
}

// Thread sonucunu ana dongude (OpenGL context'i olan thread'de) isler.
void RightPanel::finishPendingImage() {
    if (imageLoadFailed.load()) {
        imageLoadFailed = false;
        isProcessingImage = false;
        const std::string help = Kio::ImageReader::helpFor(pendingImagePath);
        const std::string failedName = fileStem(pendingImagePath) + (help.empty() ? "" : ". " + help);
        pendingImagePath.clear();
        // Birlikte seçilen görsellerin ilki okunamadıysa projeyi sıradaki kurar; liste sonraki projeye taşınmaz.
        if (!extraImages.empty()) {
            const std::string next = extraImages.front();
            extraImages.erase(extraImages.begin());
            showStatus(tr("Görsel okunamadı: ") + failedName + tr(" (sıradakiyle devam ediliyor)"));
            createFromImage(next);
        } else {
            showStatus(tr("Görsel okunamadı: ") + failedName);
        }
        return;
    }

    if (!isImageReadyForGPU.load()) {
        return;
    }

    unsigned int textureID = 0;
    if (rawResizedData) {
        textureID = TextureUtility::createTextureFromPixels(rawResizedData, 256, 144);
        std::free(rawResizedData);
        rawResizedData = nullptr;
    }

    // Ad girilmediyse gorselin dosya adi kullanilir.
    Kdata::ProjectData newData = buildProjectData(resolveName(fileStem(pendingImagePath)), pendingImagePath);
    newData.textureID = textureID;
    newData.size = {loadedOrigW, loadedOrigH};
    newData.keepOriginalSize = true;
    newData.projectWidth = loadedOrigW;
    newData.projectHeight = loadedOrigH;
    newData.orientation = loadedOrigW >= loadedOrigH ? 1 : 0;
    if (layeredDocument && layeredDocument->page) {
        newData.imagePath.clear();      // içerik katmanlardadır; özgün dosyaya bağlı kalınmaz
        newData.resolution = layeredDocument->resolution;
        newData.bgColor[0] = newData.bgColor[1] = newData.bgColor[2] = 1.0f;
    }

    isImageReadyForGPU = false;
    isProcessingImage = false;
    pendingImagePath.clear();
    memset(projectNameBuf, 0, sizeof(projectNameBuf));

    // Callback tetikleniyor: MainUI projeyi kutuphaneye ekleyip hemen acar.
    if (onProjectCreated) onProjectCreated(newData);
}

// =====================================================================
// BOS TUVAL
// =====================================================================

void RightPanel::createBlankProject() {
    extraImages.clear();
    Kdata::ProjectData newData = buildProjectData(resolveName(untitledName), "");
    newData.size = {docWidth, docHeight};
    newData.keepOriginalSize = false;

    memset(projectNameBuf, 0, sizeof(projectNameBuf));
    if (onProjectCreated) onProjectCreated(newData);
}

Kdata::ProjectData RightPanel::buildProjectData(const std::string& name, const std::string& imagePath) const {
    Kdata::ProjectData data(0, name, imagePath);
    data.projectWidth = docWidth;
    data.projectHeight = docHeight;
    data.dimMetric = dimMetric;
    data.orientation = orientation;
    // Dışa aktarma çözünürlüğü nokta/inç bekler; piksel/cm seçimi burada çevrilir.
    data.resolution = std::max(1, static_cast<int>(std::lround(dotsPerInch())));
    data.resMetric = 0;
    data.bgContentMode = bgContentMode;
    data.bgColor[0] = bgColor[0];
    data.bgColor[1] = bgColor[1];
    data.bgColor[2] = bgColor[2];
    data.kvlcmDir = projectSavePath;
    data.createdAt = static_cast<long long>(std::time(nullptr));
    return data;
}

std::string RightPanel::resolveName(const std::string& fallback) const {
    std::string name = projectNameBuf;
    name.erase(0, name.find_first_not_of(" \t"));
    name.erase(name.find_last_not_of(" \t") + 1);
    return name.empty() ? fallback : name;
}

void RightPanel::showStatus(const std::string& message) {
    statusMessage = message;
    statusUntil = ImGui::GetTime() + 4.0;
}

void RightPanel::applyPreset(int presetIndex) {
    selectedPreset = presetIndex;
    if (presetIndex == CUSTOM_PRESET) {
        return;
    }

    const CanvasPreset& preset = PRESETS[presetIndex];
    docWidth = preset.width;
    docHeight = preset.height;
    resolution = preset.dpi;
    resMetric = 0;
    orientation = docWidth >= docHeight ? 1 : 0;
    updatePhysicalFromPixels();
}

double RightPanel::dotsPerInch() const {
    return resMetric == 1 ? resolution * CM_PER_INCH : static_cast<double>(resolution);
}

void RightPanel::updatePhysicalFromPixels() {
    physicalWidth = docWidth / dotsPerInch();
    physicalHeight = docHeight / dotsPerInch();
}

void RightPanel::updatePixelsFromPhysical() {
    const auto pixels = [this](double inches) {
        return static_cast<int>(std::lround(std::clamp(inches * dotsPerInch(), 1.0, static_cast<double>(MAX_CANVAS_SIZE))));
    };
    docWidth = pixels(physicalWidth);
    docHeight = pixels(physicalHeight);
}

void RightPanel::updatePresetFromSize() {
    selectedPreset = CUSTOM_PRESET;
    for (int i = 0; i < CUSTOM_PRESET; ++i) {
        if (PRESETS[i].width == docWidth && PRESETS[i].height == docHeight) {
            selectedPreset = i;
            return;
        }
    }
}

// =====================================================================
// CIZIM
// =====================================================================

void RightPanel::render(float displayWidth, float displayHeight) {
    (void)displayWidth;
    (void)displayHeight;

    ImGuiViewport* viewport = ImGui::GetMainViewport();
    const float top = TopPanel::getPanelHeight() + 12.0f;
    const float xPos = viewport->Pos.x + viewport->Size.x - PANEL_WIDTH - PANEL_MARGIN;
    const float panelHeight = std::max(200.0f, viewport->Size.y - top - PANEL_MARGIN - FOOTER_SPACE);

    // Panel kenari pencere kenarligi yerine elle cizilir; boylece Col_Border
    // icerideki kontrollerin ince kenarina (temadaki border rengi) karismaz.
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18.0f, 16.0f));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));

    ImGui::SetNextWindowViewport(viewport->ID);
    ImGui::SetNextWindowPos(ImVec2(xPos, viewport->Pos.y + top), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(PANEL_WIDTH, panelHeight), ImGuiCond_Always);

    ImGuiWindowFlags rightPanel_flags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                                        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoTitleBar |
                                        ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoScrollbar |
                                        ImGuiWindowFlags_NoScrollWithMouse;

    ImGui::Begin("Proje Hazirlik", nullptr, rightPanel_flags);
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    // --- SIRÇA ZEMİNİ (Ayarlar ve dosya pencereleriyle ortak likit shader) ---
    ImVec2 winPos = ImGui::GetWindowPos();
    ImVec2 winSize = ImGui::GetWindowSize();
    Kui::DialogFrame::drawBackdrop(drawList, winPos, ImVec2(winPos.x + winSize.x, winPos.y + winSize.y), 0.0f);

    // --- THREAD SONUCUNU YAKALAMA (ANA DÖNGÜDE GPU'YA YAZILIR) ---
    finishPendingImage();

    // --- BASLIK ---
    SircaTheme::pushFont(FontRole::TITLE);
    ImGui::TextUnformatted(tr("Yeni proje"));
    SircaTheme::popFont();
    ImGui::SameLine();
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize("Ctrl+N").x);
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 4.0f);
    ImGui::TextColored(pal().textMuted, "Ctrl+N");
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    // Form kendi içinde kayar; "Oluştur ve aç" altta sabittir, küçük pencerede de hep görünür.
    const float formHeight = std::max(80.0f, ImGui::GetContentRegionAvail().y - CREATE_BUTTON_HEIGHT - CREATE_BUTTON_GAP);
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, FORM_SCROLL_MARGIN);
    ImGui::BeginChild("##NewProjectForm", ImVec2(ImGui::GetContentRegionAvail().x + FORM_SCROLL_MARGIN, formHeight),
                      ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_AlwaysVerticalScrollbar);

    renderDropZone();

    sectionLabel(tr("veya boş tuval"));
    renderPresets();
    renderSizeFields();
    renderBackground();

    // --- AD ---
    sectionLabel(tr("Ad"));
    if (focusNameRequested) {
        ImGui::SetKeyboardFocusHere();
        focusNameRequested = false;
    }
    ImGui::SetNextItemWidth(-FLT_MIN);
    const bool nameSubmitted = ImGui::InputTextWithHint(
        "##ProjAdi", untitledName.c_str(), projectNameBuf, IM_ARRAYSIZE(projectNameBuf),
        ImGuiInputTextFlags_EnterReturnsTrue
    );

    // --- SUNUM ---
    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    Kui::SircaWidgets::toggle(tr("Sunum olarak aç"), &presentationMode);
    ImGui::SetItemTooltip(tr("Sayfa şeridi ve sayfa araçlarıyla açılır; birlikte seçilen görseller sayfa olur.\n"
                          "Kapalıyken her görsel ayrı bir belge (sekme) olarak açılır."));

    renderAdvanced();

    ImGui::EndChild();
    ImGui::PopStyleVar();

    // --- OLUŞTUR VE AÇ ---
    ImGui::SetCursorPosY(ImGui::GetWindowHeight() - CREATE_BUTTON_HEIGHT - 16.0f);

    bool isDisabled = isProcessingImage.load();
    if (isDisabled) ImGui::BeginDisabled();

    ImGui::PushStyleColor(ImGuiCol_Button, pal().accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, pal().accentHover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, pal().accentActive);
    ImGui::PushStyleColor(ImGuiCol_Text, pal().onAccent);

    SircaTheme::pushFont(FontRole::MEDIUM);
    const bool createClicked = ImGui::Button(tr("Oluştur ve aç"), ImVec2(-FLT_MIN, CREATE_BUTTON_HEIGHT));
    SircaTheme::popFont();

    ImGui::PopStyleColor(4);
    if (isDisabled) ImGui::EndDisabled();

    if ((createClicked || nameSubmitted) && !isDisabled) {
        createBlankProject();
    }

    ImGui::End();
    ImGui::PopStyleColor(1);
    ImGui::PopStyleVar(3);
}

void RightPanel::renderDropZone() {
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec2 zoneSize(ImGui::GetContentRegionAvail().x, DROP_ZONE_HEIGHT);
    const ImVec2 zoneMin = ImGui::GetCursorScreenPos();
    const ImVec2 zoneMax(zoneMin.x + zoneSize.x, zoneMin.y + zoneSize.y);

    const bool processing = isProcessingImage.load();

    if (!processing) {
        if (ImGui::InvisibleButton("DropZone", zoneSize)) {
            openImageDialogAndCreate();
        }
    } else {
        ImGui::Dummy(zoneSize);
    }

    const bool hovered = ImGui::IsItemHovered() && !processing;
    drawList->AddRectFilled(zoneMin, zoneMax, col(hovered ? pal().dropZoneBgHover : pal().dropZoneBg), 8.0f);
    drawList->AddRect(zoneMin, zoneMax, col(hovered ? pal().accentHover : SircaTheme::withAlpha(pal().accent, 0.7f)),
                      8.0f, 0, hovered ? 2.0f : 1.4f);

    const float centerX = (zoneMin.x + zoneMax.x) * 0.5f;
    auto centeredText = [&](float y, ImU32 color, const char* text) {
        const ImVec2 size = ImGui::CalcTextSize(text);
        drawList->AddText(ImVec2(centerX - size.x * 0.5f, y), color, text);
    };

    if (processing) {
        const float pulse = 0.5f + 0.5f * std::sin(static_cast<float>(ImGui::GetTime()) * 5.0f);
        const ImU32 color = col(SircaTheme::withAlpha(pal().accent, (120.0f + 135.0f * pulse) / 255.0f));
        ToolboxUI::drawIcon(drawList, Icon::Image_File, ImVec2(centerX - 16.0f, zoneMin.y + 26.0f),
                            ImVec2(centerX + 16.0f, zoneMin.y + 58.0f), color);
        centeredText(zoneMin.y + 76.0f, col(pal().accent), tr("Görsel hazırlanıyor..."));
        const std::string fileName = Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(pendingImagePath).filename());
        centeredText(zoneMin.y + 96.0f, col(pal().textMuted), fileName.c_str());
    } else {
        ToolboxUI::drawIcon(drawList, Icon::Upload, ImVec2(centerX - 16.0f, zoneMin.y + 22.0f),
                            ImVec2(centerX + 16.0f, zoneMin.y + 54.0f), col(pal().accent));
        centeredText(zoneMin.y + 66.0f, hovered ? col(pal().accentHover) : col(pal().text),
                     tr("Görseli pencereye sürükle ya da tıkla"));
        centeredText(zoneMin.y + 86.0f, col(pal().textMuted), tr("Bırakınca proje oluşur ve hemen açılır"));
        centeredText(zoneMin.y + 106.0f, col(pal().textFaint), "PNG · JPG · HEIC · WebP · AVIF · TIFF · RAW · BMP · TGA");
    }

    if (!statusMessage.empty() && ImGui::GetTime() < statusUntil) {
        ImGui::TextColored(pal().accent, "%s", statusMessage.c_str());
    }
}

void RightPanel::renderPresets() {
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const float gap = 8.0f;
    const float available = ImGui::GetContentRegionAvail().x;
    const ImVec2 cardSize((available - gap * 2.0f) / 3.0f, 46.0f);

    for (int i = 0; i < PRESET_COUNT; ++i) {
        if (i % 3 != 0) ImGui::SameLine(0.0f, gap);

        ImGui::PushID(i);
        const ImVec2 cardMin = ImGui::GetCursorScreenPos();
        const ImVec2 cardMax(cardMin.x + cardSize.x, cardMin.y + cardSize.y);

        if (ImGui::InvisibleButton("##Preset", cardSize)) {
            applyPreset(i);
        }

        const bool selected = (selectedPreset == i);
        const bool hovered = ImGui::IsItemHovered();
        drawList->AddRectFilled(cardMin, cardMax,
                                col(selected ? pal().surfaceSelected : (hovered ? pal().surfaceHover : pal().surface)),
                                6.0f);
        drawList->AddRect(cardMin, cardMax, selected ? col(pal().accent) : col(pal().border), 6.0f, 0,
                          selected ? 1.6f : 1.0f);
        drawList->AddText(SircaTheme::font(FontRole::MEDIUM), SircaTheme::fontSize(FontRole::MEDIUM),
                          ImVec2(cardMin.x + 10.0f, cardMin.y + 7.0f), col(pal().text), tr(PRESETS[i].name));
        drawList->AddText(SircaTheme::font(FontRole::SMALL), SircaTheme::fontSize(FontRole::SMALL),
                          ImVec2(cardMin.x + 10.0f, cardMin.y + 26.0f), col(pal().textMuted), tr(PRESETS[i].detail));
        ImGui::PopID();
    }
}

void RightPanel::renderSizeFields() {
    sectionLabel(tr("Boyut"));

    const float fieldWidth = 104.0f;
    bool changed = false;
    const bool inPixels = dimMetric == 0;
    const double unitsPerInch = dimMetric == 2 ? CM_PER_INCH : 1.0;
    const auto physicalField = [&](const char* id, double& inches) {
        double shown = inches * unitsPerInch;
        if (!ImGui::InputDouble(id, &shown, 0.0, 0.0, "%.2f")) return false;
        inches = std::max(0.0, shown) / unitsPerInch;
        return true;
    };

    ImGui::SetNextItemWidth(fieldWidth);
    changed |= inPixels ? ImGui::InputInt("##Width", &docWidth, 0, 0) : physicalField("##WidthUnits", physicalWidth);
    ImGui::SameLine(0.0f, 6.0f);
    ImGui::TextColored(pal().textMuted, "×");
    ImGui::SameLine(0.0f, 6.0f);
    ImGui::SetNextItemWidth(fieldWidth);
    changed |= inPixels ? ImGui::InputInt("##Height", &docHeight, 0, 0) : physicalField("##HeightUnits", physicalHeight);

    if (changed) {
        if (inPixels) {
            docWidth = std::clamp(docWidth, 1, MAX_CANVAS_SIZE);
            docHeight = std::clamp(docHeight, 1, MAX_CANVAS_SIZE);
            updatePhysicalFromPixels();
        } else {
            updatePixelsFromPhysical();
        }
        orientation = docWidth >= docHeight ? 1 : 0;
        updatePresetFromSize();
    }

    ImGui::SameLine(0.0f, 8.0f);
    const char* dimMetrics[] = { "px", tr("inç"), "cm" };
    ImGui::SetNextItemWidth(58.0f);
    ImGui::Combo("##DimMetric", &dimMetric, dimMetrics, IM_ARRAYSIZE(dimMetrics));

    // Yon: dikey / yatay. Secili olmayan yone tiklamak genislik ile yuksekligi yer degistirir.
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    for (int target = 0; target < 2; ++target) {
        ImGui::SameLine(0.0f, target == 0 ? 8.0f : 4.0f);
        ImGui::PushID(target);
        const ImVec2 buttonSize(30.0f, ImGui::GetFrameHeight());
        const ImVec2 buttonMin = ImGui::GetCursorScreenPos();

        if (ImGui::InvisibleButton("##Orientation", buttonSize) && orientation != target) {
            std::swap(docWidth, docHeight);
            std::swap(physicalWidth, physicalHeight);
            orientation = target;
            updatePresetFromSize();
        }
        ImGui::SetItemTooltip(target == 0 ? tr("Dikey") : tr("Yatay"));

        const bool selected = (orientation == target);
        drawList->AddRectFilled(buttonMin, ImVec2(buttonMin.x + buttonSize.x, buttonMin.y + buttonSize.y),
                                col(selected ? pal().surfaceSelected : pal().frameBg), 5.0f);
        drawList->AddRect(buttonMin, ImVec2(buttonMin.x + buttonSize.x, buttonMin.y + buttonSize.y),
                          selected ? col(pal().accent) : col(pal().border), 5.0f);

        const ImVec2 center(buttonMin.x + buttonSize.x * 0.5f, buttonMin.y + buttonSize.y * 0.5f);
        const ImVec2 half = target == 0 ? ImVec2(4.5f, 7.0f) : ImVec2(7.5f, 4.5f);
        drawList->AddRect(ImVec2(center.x - half.x, center.y - half.y), ImVec2(center.x + half.x, center.y + half.y),
                          col(pal().iconTint), 1.5f, 0, 1.5f);
        ImGui::PopID();
    }

    // Basılı ölçüde tuvalin gerçek piksel boyutu çözünürlüğe bağlıdır; birlikte gösterilir.
    if (dimMetric != 0) {
        const bool limited = docWidth == MAX_CANVAS_SIZE || docHeight == MAX_CANVAS_SIZE;
        SircaTheme::pushFont(FontRole::SMALL);
        ImGui::TextColored(limited ? pal().accent : pal().textMuted, tr("%d × %d piksel  ·  %d %s%s"), docWidth, docHeight,
                           resolution, resMetric == 1 ? "piksel/cm" : tr("piksel/inç"), limited ? tr("  ·  en büyük boyut") : "");
        SircaTheme::popFont();
    }
}

void RightPanel::renderBackground() {
    sectionLabel(tr("Arka plan"));

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const float radius = 13.0f;
    const char* tooltips[] = { tr("Beyaz"), tr("Siyah"), tr("Şeffaf"), tr("Özel renk") };

    for (int mode = 0; mode < 4; ++mode) {
        if (mode > 0) ImGui::SameLine(0.0f, 10.0f);
        ImGui::PushID(mode);

        const ImVec2 swatchMin = ImGui::GetCursorScreenPos();
        const ImVec2 center(swatchMin.x + radius + 3.0f, swatchMin.y + radius + 3.0f);

        if (ImGui::InvisibleButton("##Swatch", ImVec2(radius * 2.0f + 6.0f, radius * 2.0f + 6.0f))) {
            bgContentMode = mode;
            if (mode == 0) { bgColor[0] = 1.0f; bgColor[1] = 1.0f; bgColor[2] = 1.0f; }
            if (mode == 1) { bgColor[0] = 0.0f; bgColor[1] = 0.0f; bgColor[2] = 0.0f; }
            if (mode == 3) ImGui::OpenPopup("##CustomBackground");
        }
        ImGui::SetItemTooltip("%s", tooltips[mode]);

        if (mode == 2) {
            // Seffaf: dama deseni
            drawList->AddCircleFilled(center, radius, IM_COL32(205, 205, 205, 255));
            drawList->AddRectFilled(ImVec2(center.x - radius * 0.7f, center.y - radius * 0.7f), center, IM_COL32(150, 150, 150, 255));
            drawList->AddRectFilled(center, ImVec2(center.x + radius * 0.7f, center.y + radius * 0.7f), IM_COL32(150, 150, 150, 255));
        } else if (mode == 3) {
            // Özel: renk çarkı (beyazla karışmaz); seçiliyken ortasında seçilen renk durur.
            constexpr int SEGMENTS = 36;
            constexpr float TWO_PI = 6.2831853f;
            for (int i = 0; i < SEGMENTS; ++i) {
                const float from = TWO_PI * static_cast<float>(i) / SEGMENTS;
                const float to = TWO_PI * (static_cast<float>(i) + 1.05f) / SEGMENTS;
                float r = 0.0f, g = 0.0f, b = 0.0f;
                ImGui::ColorConvertHSVtoRGB(static_cast<float>(i) / SEGMENTS, 0.75f, 0.95f, r, g, b);
                drawList->AddTriangleFilled(center,
                                            ImVec2(center.x + std::cos(from) * radius, center.y + std::sin(from) * radius),
                                            ImVec2(center.x + std::cos(to) * radius, center.y + std::sin(to) * radius),
                                            col(ImVec4(r, g, b, 1.0f)));
            }
            if (bgContentMode == 3) {
                drawList->AddCircleFilled(center, radius * 0.62f, col(ImVec4(bgColor[0], bgColor[1], bgColor[2], 1.0f)));
                drawList->AddCircle(center, radius * 0.62f, col(pal().borderStrong), 0, 1.0f);
            }
        } else {
            const ImVec4 color = mode == 0 ? ImVec4(1, 1, 1, 1) : ImVec4(0, 0, 0, 1);
            drawList->AddCircleFilled(center, radius, ImGui::GetColorU32(color));
            drawList->AddCircle(center, radius, col(pal().borderStrong), 0, 1.0f);
        }

        if (bgContentMode == mode) {
            drawList->AddCircle(center, radius + 3.0f, col(pal().accent), 0, 2.0f);
        }

        if (ImGui::BeginPopup("##CustomBackground")) {
            ImGui::ColorPicker3("##BackgroundPicker", bgColor, ImGuiColorEditFlags_NoSidePreview | ImGuiColorEditFlags_NoAlpha);
            ImGui::EndPopup();
        }

        ImGui::PopID();
    }
}

void RightPanel::renderAdvanced() {
    ImGui::Dummy(ImVec2(0.0f, 6.0f));

    if (ImGui::CollapsingHeader(tr("Gelişmiş"))) {
        ImGui::TextColored(pal().textMuted, tr("Kayıt klasörü"));

        char pathBuf[512];
        strncpy(pathBuf, projectSavePath.c_str(), sizeof(pathBuf));
        pathBuf[sizeof(pathBuf) - 1] = '\0';

        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 84.0f);
        if (ImGui::InputText("##FolderPath", pathBuf, sizeof(pathBuf))) {
            projectSavePath = pathBuf;
        }
        ImGui::SameLine();
        if (ImGui::Button(tr("Gözat"), ImVec2(-FLT_MIN, 0.0f))) {
            std::string chosenFolder = openFolderDialog(projectSavePath);
            if (!chosenFolder.empty()) projectSavePath = chosenFolder;
        }

        ImGui::TextColored(pal().textMuted, tr("Çözünürlük"));
        ImGui::SetNextItemWidth(104.0f);
        bool resolutionChanged = ImGui::InputInt("##Res", &resolution, 0, 0);
        resolution = std::clamp(resolution, 1, 2400);
        ImGui::SameLine();
        const char* resMetrics[] = { tr("piksel/inç"), "piksel/cm" };
        ImGui::SetNextItemWidth(130.0f);
        resolutionChanged |= ImGui::Combo("##ResMetric", &resMetric, resMetrics, IM_ARRAYSIZE(resMetrics));
        // Birim piksel ise piksel boyutu, inç / cm ise basılı boyut sabit kalır.
        if (resolutionChanged) {
            if (dimMetric == 0) {
                updatePhysicalFromPixels();
            } else {
                updatePixelsFromPhysical();
                updatePresetFromSize();
            }
        }
    }
}
