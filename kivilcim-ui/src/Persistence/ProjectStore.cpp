#include "Persistence/ProjectStore.h"
#include "Persistence/FileDialogs.h"

#include "Depth/DepthLayerDocument.h"
#include "Persistence/AppPaths.h"
#include "Persistence/KvlcmSerializer.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerStack.h"
#include "TextureUtility/TextureUtility.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <system_error>
#include <vector>

namespace Kui {

namespace {

constexpr const char* PROJECT_FILE = "proje.kvlcm";
constexpr int UNLIMITED_SIDE = 1 << 20;

std::filesystem::path pixelFile(const std::filesystem::path& folder, int layerId) {
    return folder / ("katman_" + std::to_string(layerId) + ".png");
}

std::filesystem::path depthFile(const std::filesystem::path& folder, int layerId) {
    return folder / ("derinlik_" + std::to_string(layerId) + ".kdepth");
}

// Artık katmanı olmayan içerik dosyalarını siler.
void removeStaleFiles(const std::filesystem::path& folder, const std::set<std::string>& keep) {
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(folder, error)) {
        const std::string name = entry.path().filename().string();
        const bool isContent = name.rfind("katman_", 0) == 0 || name.rfind("derinlik_", 0) == 0;
        if (isContent && keep.find(name) == keep.end()) {
            std::filesystem::remove(entry.path(), error);
        }
    }
}

} // namespace

std::filesystem::path ProjectStore::projectFolder(const Kdata::ProjectData& project) {
    const std::filesystem::path base = project.kvlcmDir.empty()
        ? FileDialogs::fromUtf8(AppPaths::defaultProjectsDirectory())
        : FileDialogs::fromUtf8(project.kvlcmDir);
    return base / ("kivilcim_" + std::to_string(project.id));
}

bool ProjectStore::exists(const Kdata::ProjectData& project) {
    std::error_code error;
    return std::filesystem::exists(projectFolder(project) / PROJECT_FILE, error);
}

bool ProjectStore::save(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack) {
    const std::filesystem::path folder = projectFolder(state.project);

    std::error_code error;
    std::filesystem::create_directories(folder, error);
    if (error) {
        std::cerr << "[ProjectStore] Proje klasoru olusturulamadi: " << folder.string() << "\n";
        return false;
    }

    bool success = Kivilcim::KvlcmSerializer::saveProjectData(
        FileDialogs::toUtf8(folder / PROJECT_FILE), state.project, state.layers, state.tools.adjustmentCtx, &state.crop);

    std::set<std::string> keep;
    std::vector<unsigned char> pixels;

    for (const Kdata::Layer& layer : state.layers.layers) {
        if (layer.type == Kdata::LayerType::PIXEL && !layer.isBackground) {
            const std::filesystem::path path = pixelFile(folder, layer.id);
            if (layerStack.downloadPixels(layer.id, pixels) &&
                TextureUtility::savePixelsPng(FileDialogs::toUtf8(path), pixels.data(), layerStack.getWidth(), layerStack.getHeight(), 4)) {
                keep.insert(path.filename().string());
            } else {
                success = false;
            }
        } else if (layer.type == Kdata::LayerType::DEPTH) {
            const std::filesystem::path path = depthFile(folder, layer.id);
            const Kdepth::DepthLayerDocument* document = layerStack.getDepthDocument(layer.id);
            std::ofstream stream(path, std::ios::binary | std::ios::trunc);
            if (document != nullptr && stream && document->save(stream)) {
                keep.insert(path.filename().string());
            } else {
                success = false;
            }
        }
    }

    removeStaleFiles(folder, keep);

    std::cout << "[ProjectStore] " << (success ? "Kaydedildi: " : "Kayit eksik: ") << folder.string() << "\n";
    return success;
}

bool ProjectStore::load(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const AdjustmentPipeline& pipeline) {
    const std::filesystem::path folder = projectFolder(state.project);
    const std::filesystem::path projectPath = folder / PROJECT_FILE;
    if (!exists(state.project)) return false;

    Kdata::ProjectData savedProject = state.project;
    Kdata::LayerData savedLayers;
    Kdata::AdjustmentContext savedAdjustments;
    Kdata::CropData savedCrop;
    if (!Kivilcim::KvlcmSerializer::loadProject(FileDialogs::toUtf8(projectPath), savedProject, savedLayers, &savedAdjustments,
                                                &savedCrop)) {
        std::cerr << "[ProjectStore] Proje dosyasi okunamadi: " << projectPath.string() << "\n";
        return false;
    }

    state.crop = savedCrop;

    // Arka plan initialize ile kurulmuştur; kayıttaki özellikleri uygulanır, diğerleri eklenir.
    Kdata::LayerData& layers = state.layers;
    Kdata::Layer background = layers.layers.empty() ? Kdata::Layer{} : layers.layers.front();
    layers.layers.clear();

    int maxId = 0;
    for (const Kdata::Layer& saved : savedLayers.layers) {
        if (saved.isBackground) {
            background.name = saved.name.empty() ? background.name : saved.name;
            background.isVisible = saved.isVisible;
            background.isLocked = saved.isLocked;
            background.opacity = saved.opacity;
            background.adjustments = saved.adjustments;
            continue;
        }
        maxId = std::max(maxId, saved.id);
    }
    layers.layers.push_back(background);

    for (const Kdata::Layer& saved : savedLayers.layers) {
        if (saved.isBackground) continue;

        if (saved.type == Kdata::LayerType::PIXEL) {
            int width = 0, height = 0, sourceWidth = 0, sourceHeight = 0;
            unsigned char* pixels = TextureUtility::loadFittedPixels(
                FileDialogs::toUtf8(pixelFile(folder, saved.id)), UNLIMITED_SIDE, 4, width, height, sourceWidth, sourceHeight);
            if (pixels == nullptr) continue;

            const bool attached = layerStack.attachPixelLayer(saved.id, pixels, width, height);
            std::free(pixels);
            if (attached) layers.layers.push_back(saved);
        } else if (saved.type == Kdata::LayerType::DEPTH) {
            auto document = std::make_unique<Kdepth::DepthLayerDocument>();
            std::ifstream stream(depthFile(folder, saved.id), std::ios::binary);
            if (!stream ||
                !document->initialize(pipeline.getSourcePixels(), pipeline.getProxyWidth(), pipeline.getProxyHeight()) ||
                !document->load(stream)) {
                std::cerr << "[ProjectStore] Fiziksel katman yuklenemedi: " << saved.name << "\n";
                continue;
            }
            layerStack.attachDepthLayer(saved.id, std::move(document));
            layers.layers.push_back(saved);
        } else if (saved.type == Kdata::LayerType::TEXT || saved.type == Kdata::LayerType::LIGHT ||
                   saved.type == Kdata::LayerType::MATERIAL) {
            // Metnin piksel hali TextPipeline'da, ışığın aydınlatması LightingPipeline'da,
            // materyalin sonucu MaterialPipeline'da yeniden üretilir.
            layers.layers.push_back(saved);
        }
    }

    // Eski kayıtlardaki genel (katmansız) ayarlar arka planın alt öğelerine taşınır.
    const Kdata::AdjustmentContext neutral{};
    auto migrate = [&](Kdata::AdjustmentTool type, bool changed) {
        if (!changed) return;
        Kdata::LayerAdjustment adjustment;
        adjustment.type = type;
        adjustment.params = savedAdjustments;
        layers.layers.front().adjustments.push_back(adjustment);
    };
    if (layers.layers.front().adjustments.empty()) {
        const Kdata::AdjustmentContext& s = savedAdjustments;
        migrate(Kdata::AdjustmentTool::EXPOSURE_GAMMA, s.exposure != neutral.exposure || s.gamma != neutral.gamma);
        migrate(Kdata::AdjustmentTool::COLOR_BALANCE, s.temperature != neutral.temperature || s.tint != neutral.tint);
        migrate(Kdata::AdjustmentTool::BRIGHTNESS_CONTRAST, s.brightness != neutral.brightness || s.contrast != neutral.contrast);
        migrate(Kdata::AdjustmentTool::SHADOWS_HIGHLIGHTS, s.shadows != neutral.shadows || s.highlights != neutral.highlights);
        migrate(Kdata::AdjustmentTool::HUE_SATURATION, s.hue != neutral.hue || s.saturation != neutral.saturation ||
                                                       s.lightness != neutral.lightness);
        migrate(Kdata::AdjustmentTool::BLUR_SHARPEN, s.blur != neutral.blur || s.sharpen != neutral.sharpen);
    }

    // Ayar kimlikleri yeniden dağıtılır (katmanlar arası benzersiz).
    int nextAdjustmentId = 1;
    for (Kdata::Layer& layer : layers.layers) {
        for (Kdata::LayerAdjustment& adjustment : layer.adjustments) adjustment.id = nextAdjustmentId++;
    }
    layers.nextAdjustmentId = nextAdjustmentId;
    layers.activeAdjustmentId = -1;

    layers.nextLayerId = maxId + 1;
    layers.activeLayerIndex = static_cast<int>(layers.layers.size()) - 1;
    layerStack.markContentChanged();

    std::cout << "[ProjectStore] Yuklendi: " << layers.layers.size() << " katman\n";
    return true;
}

} // namespace Kui
