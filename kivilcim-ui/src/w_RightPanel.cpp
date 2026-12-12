#include "w_RightPanel.h"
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
#include "Shaders/LiquidShader.cuh"
#include "TextureUtility/CudaDynamicTexture.cuh"
#include "TextureUtility/TextureUtility.h"
#include "Theme/SircaTheme.h"

// İsimsiz namespace: Sadece bu dosyaya özel yardımcılar
namespace {

constexpr float PANEL_WIDTH = 420.0f;
constexpr float PANEL_MARGIN = 15.0f;
constexpr float FOOTER_SPACE = 22.0f;
constexpr float DROP_ZONE_HEIGHT = 132.0f;
constexpr int MAX_CANVAS_SIZE = 16384;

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

const char* IMAGE_EXTENSIONS[] = { ".png", ".jpg", ".jpeg", ".bmp", ".tga" };

std::string lowerExtension(const std::string& path) {
    std::string extension = std::filesystem::path(path).extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return extension;
}

bool isSupportedImage(const std::string& path) {
    const std::string extension = lowerExtension(path);
    return std::any_of(std::begin(IMAGE_EXTENSIONS), std::end(IMAGE_EXTENSIONS),
                       [&extension](const char* candidate) { return extension == candidate; });
}

std::string fileStem(const std::string& path) {
    return std::filesystem::path(path).stem().string();
}

void sectionLabel(const char* text) {
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    SircaTheme::pushFont(FontRole::SMALL);
    ImGui::TextColored(pal().textMuted, "%s", text);
    SircaTheme::popFont();
}

#ifdef _WIN32
    std::string openFileDialog() {
        char filename[MAX_PATH];
        OPENFILENAMEA ofn;
        ZeroMemory(&filename, sizeof(filename));
        ZeroMemory(&ofn, sizeof(ofn));
        ofn.lStructSize = sizeof(ofn);
        ofn.hwndOwner = NULL;
        ofn.lpstrFilter = "Gorsel Dosyalari\0*.png;*.jpg;*.jpeg;*.bmp;*.tga\0Tum Dosyalar\0*.*\0";
        ofn.lpstrFile = filename;
        ofn.nMaxFile = MAX_PATH;
        ofn.lpstrTitle = "Gorselden Proje Olustur";
        ofn.Flags = OFN_DONTADDTORECENT | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;

        if (GetOpenFileNameA(&ofn)) {
            return std::string(filename);
        }
        return "";
    }

    std::string openFolderDialog() {
        char path[MAX_PATH];
        BROWSEINFOA bi = { 0 };
        bi.lpszTitle = "Proje Kayit Klasorunu Sec";
        bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;

        LPITEMIDLIST pidl = SHBrowseForFolderA(&bi);
        if (pidl != nullptr) {
            std::string result;
            if (SHGetPathFromIDListA(pidl, path)) {
                result = std::string(path);
            }
            CoTaskMemFree(pidl);
            return result;
        }
        return "";
    }
#else
    std::string openFileDialog() { return ""; }
    std::string openFolderDialog() { return ""; }
#endif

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

    untitledName = "İsimsiz proje";
    shaderPreviewTexture = new CudaDynamicTexture(512, 288);
    flowTime = 0.0f;
}

RightPanel::~RightPanel() {
    // THREAD GÜVENLİĞİ: Arka planda okuma yaparken pencere kapanırsa bekle!
    if (workerThread.joinable()) {
        workerThread.join();
    }

    if (shaderPreviewTexture) {
        delete shaderPreviewTexture;
        shaderPreviewTexture = nullptr;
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
        showStatus("Desteklenmeyen dosya türü: " + lowerExtension(path));
        return;
    }

    pendingImagePath = path;
    startImageProcessing(path);
}

void RightPanel::openImageDialogAndCreate() {
    if (isProcessingImage.load()) {
        return;
    }

    const std::string path = openFileDialog();
    if (!path.empty()) {
        createFromImage(path);
    }
}

void RightPanel::handleDroppedFiles(const std::vector<std::string>& paths, float dropX, float dropY) {
    if (paths.empty()) {
        return;
    }

    const bool insideDropZone =
        dropX >= dropZoneRect[0] && dropX <= dropZoneRect[2] &&
        dropY >= dropZoneRect[1] && dropY <= dropZoneRect[3];

    if (!insideDropZone) {
        showStatus("Görseli \"Yeni proje\" alanına bırak");
        return;
    }

    for (const auto& path : paths) {
        if (isSupportedImage(path)) {
            createFromImage(path);
            return;
        }
    }

    showStatus("Desteklenmeyen dosya türü: " + lowerExtension(paths.front()));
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
        showStatus("Görsel okunamadı: " + fileStem(pendingImagePath));
        pendingImagePath.clear();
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
    data.resolution = resolution;
    data.resMetric = resMetric;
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
    orientation = docWidth >= docHeight ? 1 : 0;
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
                                        ImGuiWindowFlags_NoDocking;

    ImGui::Begin("Proje Hazirlik", nullptr, rightPanel_flags);
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    // --- SHADER ÇİZİMİ ---
    flowTime += ImGui::GetIO().DeltaTime;
    cudaSurfaceObject_t surface = shaderPreviewTexture->map();
    Kivilcim::Shaders::launchLiquidFlowShader(
        surface, shaderPreviewTexture->getWidth(), shaderPreviewTexture->getHeight(),
        flowTime, 1.0f, 2.0f, make_float3(0.85f, 0.45f, 0.0f)
    );
    shaderPreviewTexture->unmap();

    ImVec2 winPos = ImGui::GetWindowPos();
    ImVec2 winSize = ImGui::GetWindowSize();
    drawList->AddImage(
        (ImTextureID)(intptr_t)shaderPreviewTexture->getTextureID(),
        winPos, ImVec2(winPos.x + winSize.x, winPos.y + winSize.y)
    );

    // Likit shader hareket olarak hissedilsin ama metnin kontrastini yutmasin.
    drawList->AddRectFilled(winPos, ImVec2(winPos.x + winSize.x, winPos.y + winSize.y), col(pal().shaderScrim));
    drawList->AddRect(winPos, ImVec2(winPos.x + winSize.x, winPos.y + winSize.y), col(pal().panelOutline), 0.0f, 0, 1.2f);

    // --- THREAD SONUCUNU YAKALAMA (ANA DÖNGÜDE GPU'YA YAZILIR) ---
    finishPendingImage();

    // --- BASLIK ---
    SircaTheme::pushFont(FontRole::TITLE);
    ImGui::TextUnformatted("Yeni proje");
    SircaTheme::popFont();
    ImGui::SameLine();
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize("Ctrl+N").x);
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 4.0f);
    ImGui::TextColored(pal().textMuted, "Ctrl+N");
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    renderDropZone();

    sectionLabel("veya boş tuval");
    renderPresets();
    renderSizeFields();
    renderBackground();

    // --- AD ---
    sectionLabel("Ad");
    if (focusNameRequested) {
        ImGui::SetKeyboardFocusHere();
        focusNameRequested = false;
    }
    ImGui::SetNextItemWidth(-FLT_MIN);
    const bool nameSubmitted = ImGui::InputTextWithHint(
        "##ProjAdi", untitledName.c_str(), projectNameBuf, IM_ARRAYSIZE(projectNameBuf),
        ImGuiInputTextFlags_EnterReturnsTrue
    );

    renderAdvanced();

    // --- OLUŞTUR VE AÇ ---
    float buttonHeight = 46.0f;
    float currentY = ImGui::GetCursorPosY();
    float targetY = ImGui::GetWindowHeight() - buttonHeight - 16.0f + ImGui::GetScrollY();
    if (currentY < targetY) ImGui::SetCursorPosY(targetY);

    bool isDisabled = isProcessingImage.load();
    if (isDisabled) ImGui::BeginDisabled();

    ImGui::PushStyleColor(ImGuiCol_Button, pal().accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, pal().accentHover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, pal().accentActive);
    ImGui::PushStyleColor(ImGuiCol_Text, pal().onAccent);

    SircaTheme::pushFont(FontRole::MEDIUM);
    const bool createClicked = ImGui::Button("Oluştur ve aç", ImVec2(-FLT_MIN, buttonHeight));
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

    dropZoneRect[0] = zoneMin.x;
    dropZoneRect[1] = zoneMin.y;
    dropZoneRect[2] = zoneMax.x;
    dropZoneRect[3] = zoneMax.y;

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
        centeredText(zoneMin.y + 76.0f, col(pal().accent), "Görsel hazırlanıyor...");
        const std::string fileName = std::filesystem::path(pendingImagePath).filename().string();
        centeredText(zoneMin.y + 96.0f, col(pal().textMuted), fileName.c_str());
    } else {
        ToolboxUI::drawIcon(drawList, Icon::Upload, ImVec2(centerX - 16.0f, zoneMin.y + 22.0f),
                            ImVec2(centerX + 16.0f, zoneMin.y + 54.0f), col(pal().accent));
        centeredText(zoneMin.y + 66.0f, hovered ? col(pal().accentHover) : col(pal().text),
                     "Görseli buraya sürükle ya da tıkla");
        centeredText(zoneMin.y + 86.0f, col(pal().textMuted), "Bırakınca proje oluşur ve hemen açılır");
        centeredText(zoneMin.y + 106.0f, col(pal().textFaint), "PNG · JPG · BMP · TGA");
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
                          ImVec2(cardMin.x + 10.0f, cardMin.y + 7.0f), col(pal().text), PRESETS[i].name);
        drawList->AddText(SircaTheme::font(FontRole::SMALL), SircaTheme::fontSize(FontRole::SMALL),
                          ImVec2(cardMin.x + 10.0f, cardMin.y + 26.0f), col(pal().textMuted), PRESETS[i].detail);
        ImGui::PopID();
    }
}

void RightPanel::renderSizeFields() {
    sectionLabel("Boyut");

    const float fieldWidth = 104.0f;
    bool changed = false;

    ImGui::SetNextItemWidth(fieldWidth);
    changed |= ImGui::InputInt("##Width", &docWidth, 0, 0);
    ImGui::SameLine(0.0f, 6.0f);
    ImGui::TextColored(pal().textMuted, "×");
    ImGui::SameLine(0.0f, 6.0f);
    ImGui::SetNextItemWidth(fieldWidth);
    changed |= ImGui::InputInt("##Height", &docHeight, 0, 0);

    if (changed) {
        docWidth = std::clamp(docWidth, 1, MAX_CANVAS_SIZE);
        docHeight = std::clamp(docHeight, 1, MAX_CANVAS_SIZE);
        orientation = docWidth >= docHeight ? 1 : 0;
        updatePresetFromSize();
    }

    ImGui::SameLine(0.0f, 8.0f);
    const char* dimMetrics[] = { "px", "inç", "cm" };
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
            orientation = target;
            updatePresetFromSize();
        }
        ImGui::SetItemTooltip(target == 0 ? "Dikey" : "Yatay");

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
}

void RightPanel::renderBackground() {
    sectionLabel("Arka plan");

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const float radius = 13.0f;
    const char* tooltips[] = { "Beyaz", "Siyah", "Şeffaf", "Özel renk" };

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
        } else {
            const ImVec4 color = mode == 0 ? ImVec4(1, 1, 1, 1)
                               : mode == 1 ? ImVec4(0, 0, 0, 1)
                               : ImVec4(bgColor[0], bgColor[1], bgColor[2], 1.0f);
            drawList->AddCircleFilled(center, radius, ImGui::GetColorU32(color));
            drawList->AddCircle(center, radius, col(pal().borderStrong), 0, 1.0f);
        }

        if (mode == 3) {
            ToolboxUI::drawIcon(drawList, Icon::Add, ImVec2(center.x - 6.0f, center.y - 6.0f),
                                ImVec2(center.x + 6.0f, center.y + 6.0f), IM_COL32(255, 255, 255, 200));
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

    if (ImGui::CollapsingHeader("Gelişmiş")) {
        ImGui::TextColored(pal().textMuted, "Kayıt klasörü");

        char pathBuf[512];
        strncpy(pathBuf, projectSavePath.c_str(), sizeof(pathBuf));
        pathBuf[sizeof(pathBuf) - 1] = '\0';

        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 84.0f);
        if (ImGui::InputText("##FolderPath", pathBuf, sizeof(pathBuf))) {
            projectSavePath = pathBuf;
        }
        ImGui::SameLine();
        if (ImGui::Button("Gözat", ImVec2(-FLT_MIN, 0.0f))) {
            std::string chosenFolder = openFolderDialog();
            if (!chosenFolder.empty()) projectSavePath = chosenFolder;
        }

        ImGui::TextColored(pal().textMuted, "Çözünürlük");
        ImGui::SetNextItemWidth(104.0f);
        ImGui::InputInt("##Res", &resolution, 0, 0);
        resolution = std::clamp(resolution, 1, 2400);
        ImGui::SameLine();
        const char* resMetrics[] = { "piksel/inç", "piksel/cm" };
        ImGui::SetNextItemWidth(130.0f);
        ImGui::Combo("##ResMetric", &resMetric, resMetrics, IM_ARRAYSIZE(resMetrics));
    }
}
