#include "Persistence/ProjectStore.h"
#include "Persistence/FileDialogs.h"
#include "Presentation/PageMotionPlayer.h"

#include "Depth/DepthLayerDocument.h"
#include "Persistence/AppPaths.h"
#include "Persistence/KvlcmSerializer.h"
#include "Platform/Locale.h"
#include "Plugin/PluginRegistry.h"
#include "Render/AdjustmentRegistry.h"
#include "Render/TransitionRegistry.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerStack.h"
#include "Processing/SmartObjects.h"
#include "TextureUtility/TextureUtility.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <cstdio>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace Kui {

namespace {

constexpr const char* PROJECT_FILE = "proje.kvlcm";
constexpr const char* PAGES_FILE = "sayfalar.kvlcm";
constexpr const char* PREVIEW_FILE = "onizleme.png";
constexpr const char* PAGES_HEADER = "KVLCM_SAYFALAR 1";
constexpr const char* LINKS_FILE = "baglantilar.kvlcm";
constexpr const char* LINKS_HEADER = "KVLCM_BAGLANTILAR 1";
constexpr const char* LABEL_FILE = "kunye.kvlcm";
constexpr const char* LABEL_HEADER = "KVLCM_KUNYE 1";
constexpr int UNLIMITED_SIDE = 1 << 20;

std::filesystem::path pixelFile(const std::filesystem::path& folder, int layerId) {
    return folder / ("katman_" + std::to_string(layerId) + ".png");
}

std::filesystem::path smartFile(const std::filesystem::path& folder, int layerId) {
    return folder / ("nesne_" + std::to_string(layerId) + ".png");
}

std::filesystem::path depthFile(const std::filesystem::path& folder, int layerId) {
    return folder / ("derinlik_" + std::to_string(layerId) + ".kdepth");
}

std::filesystem::path maskFile(const std::filesystem::path& folder, int maskId) {
    return folder / ("maske_" + std::to_string(maskId) + ".png");
}

// Katmanların ve ayarların kullandığı piksel maskeleri.
std::vector<int> masksInUse(const Kdata::LayerData& layers) {
    std::vector<int> ids;
    for (const Kdata::Layer& layer : layers.layers) {
        if (layer.pixelMask.exists()) ids.push_back(layer.pixelMask.id);
        for (const Kdata::LayerAdjustment& adjustment : layer.adjustments) {
            if (adjustment.pixelMask.exists()) ids.push_back(adjustment.pixelMask.id);
        }
    }
    return ids;
}

// Artık katmanı olmayan içerik dosyalarını siler.
void removeStaleFiles(const std::filesystem::path& folder, const std::set<std::string>& keep) {
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(folder, error)) {
        const std::string name = FileDialogs::toUtf8(entry.path().filename());
        const bool isContent = name.rfind("katman_", 0) == 0 || name.rfind("derinlik_", 0) == 0 ||
                               name.rfind("maske_", 0) == 0 || name.rfind("nesne_", 0) == 0;
        if (isContent && keep.find(name) == keep.end()) {
            std::filesystem::remove(entry.path(), error);
        }
    }
}

// Projenin ayarlarının geldiği eklentiler (yerleşikler hariç), kimlik ve sürümle. Kurulu olmayan
// eklentinin kaydı, proje açıldığındaki listeden korunur (ayarları etkisiz ama silinmez).
std::vector<std::pair<std::string, std::string>> pluginsInUse(const Kdata::LayerData& layers) {
    std::vector<std::pair<std::string, std::string>> used;
    const auto add = [&](const std::string& id, const std::string& version) {
        const bool known = std::any_of(used.begin(), used.end(), [&](const auto& entry) { return entry.first == id; });
        if (!known && !id.empty()) used.emplace_back(id, version);
    };
    for (const Kdata::Layer& layer : layers.layers) {
        for (const Kdata::LayerAdjustment& adjustment : layer.adjustments) {
            if (const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(adjustment.kind)) {
                if (definition->isBuiltin()) continue;
                const std::optional<Kplugin::PluginInfo> plugin = Kplugin::PluginRegistry::find(definition->pluginId);
                add(definition->pluginId, plugin ? plugin->manifest.version.text() : "?");
                continue;
            }
            // Eklentisi yok: kimliğin "<eklenti>/<ayar>" önekinden; sürüm önceki kayıttan.
            const std::size_t slash = adjustment.kind.find('/');
            if (slash == std::string::npos) continue;
            const std::string pluginId = adjustment.kind.substr(0, slash);
            std::string version = "?";
            for (const auto& [id, savedVersion] : layers.usedPlugins) {
                if (id == pluginId) version = savedVersion;
            }
            add(pluginId, version);
        }
    }
    return used;
}


// Tırnaklı metin: " ve \ kaçışlı.
std::string quote(const std::string& text) {
    std::string result = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') result += '\\';
        result += c;
    }
    return result + "\"";
}

// Satırı sözcüklere ayırır; tırnaklı metin tek sözcüktür.
std::vector<std::string> tokens(const std::string& line) {
    std::vector<std::string> result;
    std::size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) ++i;
        if (i >= line.size()) break;
        std::string token;
        if (line[i] == '"') {
            ++i;
            while (i < line.size() && line[i] != '"') {
                if (line[i] == '\\' && i + 1 < line.size()) ++i;
                token += line[i++];
            }
            ++i;
        } else {
            while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != '\r') token += line[i++];
        }
        result.push_back(token);
    }
    return result;
}

// "KVLCM_X 1" başlığının daha büyük numaralısı mı?
bool isNewerHeader(const std::string& line, const std::string& known) {
    const std::size_t space = known.find(' ');
    if (line.compare(0, space + 1, known, 0, space + 1) != 0) return false;
    return std::atoi(line.c_str() + space + 1) > std::atoi(known.c_str() + space + 1);
}

bool isPng(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    char signature[8] = {};
    return file.read(signature, 8) && std::memcmp(signature, "\x89PNG\r\n\x1a\n", 8) == 0;
}

int activePageId(const Kdata::PagesData& pages) {
    return pages.valid(pages.activeIndex) ? pages.pages[pages.activeIndex].id : 0;
}

} // namespace

std::size_t PageSnapshot::byteSize() const {
    std::size_t total = 0;
    for (const auto& [id, image] : pixels) total += image.rgba.size();
    for (const auto& [id, mask] : masks) total += mask.rgba.size();
    for (const auto& [id, bytes] : depth) total += bytes.size();
    for (const Kdata::Layer& layer : layers.layers) {
        if (layer.smart.source != nullptr) total += layer.smart.source->rgba.size();
    }
    return total;
}

std::filesystem::path ProjectStore::projectFolder(const Kdata::ProjectData& project) {
    const std::filesystem::path base = project.kvlcmDir.empty()
        ? FileDialogs::fromUtf8(AppPaths::defaultProjectsDirectory())
        : FileDialogs::fromUtf8(project.kvlcmDir);
    return base / ("kivilcim_" + std::to_string(project.id));
}

std::filesystem::path ProjectStore::pageFolder(const Kdata::ProjectData& project, int pageId) {
    const std::filesystem::path root = projectFolder(project);
    return pageId == 0 ? root : root / ("sayfa_" + std::to_string(pageId));
}

bool ProjectStore::exists(const Kdata::ProjectData& project) {
    std::error_code error;
    return std::filesystem::exists(projectFolder(project) / PROJECT_FILE, error) ||
           std::filesystem::exists(projectFolder(project) / PAGES_FILE, error);
}

DocumentState ProjectStore::inspect(const Kdata::ProjectData& project) {
    DocumentState state = DocumentState::OK;
    Kdata::PagesData pages;
    loadPages(project, pages, &state);
    if (state == DocumentState::NEWER) return state;
    bool damaged = state == DocumentState::DAMAGED;

    for (const Kdata::PageData& page : pages.pages) {
        const std::filesystem::path folder = pageFolder(project, page.id);
        std::error_code error;
        std::string header;
        if (std::ifstream links(folder / LINKS_FILE); links && std::getline(links, header) && isNewerHeader(header, LINKS_HEADER)) {
            return DocumentState::NEWER;
        }
        if (!std::filesystem::exists(folder / PROJECT_FILE, error)) {
            // Hiç düzenlenmemiş sayfanın kaydı yoktur; içerik dosyası varsa tanımları kaybolmuştur.
            for (const auto& entry : std::filesystem::directory_iterator(folder, error)) {
                const std::string name = FileDialogs::toUtf8(entry.path().filename());
                if (name.rfind("katman_", 0) == 0 || name.rfind("derinlik_", 0) == 0 || name.rfind("maske_", 0) == 0 ||
                    name.rfind("nesne_", 0) == 0) damaged = true;
            }
            continue;
        }
        Kdata::ProjectData saved(0, "");
        Kdata::LayerData layers;
        Kivilcim::KvlcmSerializer::LoadReport report;
        const bool loaded = Kivilcim::KvlcmSerializer::loadProject(FileDialogs::toUtf8(folder / PROJECT_FILE), saved, layers,
                                                                   nullptr, nullptr, &report);
        if (report.newer) return DocumentState::NEWER;
        if (!loaded || report.damaged) damaged = true;
        if (!loaded) continue;
        for (const Kdata::Layer& layer : layers.layers) {
            if (layer.type == Kdata::LayerType::PIXEL && !layer.isBackground) {
                if (!isPng(pixelFile(folder, layer.id))) damaged = true;
            } else if (layer.type == Kdata::LayerType::SMART) {
                if (!isPng(smartFile(folder, layer.id))) damaged = true;
            } else if (layer.type == Kdata::LayerType::DEPTH) {
                std::ifstream stream(depthFile(folder, layer.id), std::ios::binary);
                const Kdepth::DepthLayerDocument::FileState file = Kdepth::DepthLayerDocument::checkFile(stream);
                if (file == Kdepth::DepthLayerDocument::FileState::NEWER) return DocumentState::NEWER;
                if (file == Kdepth::DepthLayerDocument::FileState::INVALID) damaged = true;
            }
        }
        for (const int id : masksInUse(layers)) {
            if (!isPng(maskFile(folder, id))) damaged = true;
        }
    }
    return damaged ? DocumentState::DAMAGED : DocumentState::OK;
}

std::filesystem::path ProjectStore::backup(const Kdata::ProjectData& project) {
    const std::filesystem::path source = projectFolder(project);
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "_yedek_%Y%m%d_%H%M%S", &local);
    const std::string name = FileDialogs::toUtf8(source.filename()) + stamp;

    std::error_code error;
    std::filesystem::path target = source.parent_path() / name;
    for (int n = 2; std::filesystem::exists(target, error); ++n) target = source.parent_path() / (name + "_" + std::to_string(n));
    if (!std::filesystem::create_directory(target, error) || error) return {};
    std::filesystem::copy(source, target, std::filesystem::copy_options::recursive, error);
    if (error) {
        std::cerr << "[ProjectStore] Yedek alinamadi: " << error.message() << "\n";
        std::error_code ignored;
        std::filesystem::remove_all(target, ignored);   // az önce açılan yarım kopya
        return {};
    }
    std::cout << "[ProjectStore] Yedeklendi: " << FileDialogs::toUtf8(target) << "\n";
    return target;
}

bool ProjectStore::capture(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack, PageSnapshot& out) {
    out = PageSnapshot{};
    out.layers = state.layers;
    out.layers.usedPlugins = pluginsInUse(state.layers);
    out.crop = state.crop;
    out.legacyAdjustments = state.tools.adjustmentCtx;
    out.selection = state.selection.shapes;

    bool success = true;
    for (const Kdata::Layer& layer : state.layers.layers) {
        if (layer.type == Kdata::LayerType::PIXEL && !layer.isBackground) {
            PageSnapshot::Pixels image;
            if (layerStack.downloadPixels(layer.id, image.rgba)) {
                image.width = layerStack.getWidth();
                image.height = layerStack.getHeight();
                out.pixels.emplace(layer.id, std::move(image));
            } else {
                success = false;
            }
        } else if (layer.type == Kdata::LayerType::DEPTH) {
            const Kdepth::DepthLayerDocument* document = layerStack.getDepthDocument(layer.id);
            std::ostringstream stream(std::ios::binary);
            if (document != nullptr && document->save(stream)) {
                out.depth.emplace(layer.id, stream.str());
            } else {
                success = false;
            }
        }
    }
    for (const int id : masksInUse(state.layers)) {
        PageSnapshot::Pixels mask;
        if (layerStack.downloadMask(id, mask.rgba)) {
            mask.width = layerStack.getWidth();
            mask.height = layerStack.getHeight();
            out.masks.emplace(id, std::move(mask));
        } else {
            success = false;
        }
    }
    return success;
}

bool ProjectStore::write(const std::filesystem::path& folder, const Kdata::ProjectData& page, const PageSnapshot& snapshot) {
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    if (error) {
        std::cerr << "[ProjectStore] Proje klasoru olusturulamadi: " << FileDialogs::toUtf8(folder) << "\n";
        return false;
    }

    // Önce geçici dosyaya: yarıda kalan yazım eski tanımları bozmaz.
    const std::filesystem::path temporary = folder / "proje.kvlcm.yaziliyor";
    bool success = Kivilcim::KvlcmSerializer::saveProjectData(
        FileDialogs::toUtf8(temporary), page, snapshot.layers, snapshot.legacyAdjustments, &snapshot.crop);
    if (success) {
        std::filesystem::rename(temporary, folder / PROJECT_FILE, error);
        success = !error;
    }

    std::set<std::string> keep;
    for (const Kdata::Layer& layer : snapshot.layers.layers) {
        if (layer.type == Kdata::LayerType::PIXEL && !layer.isBackground) {
            const auto found = snapshot.pixels.find(layer.id);
            const std::filesystem::path path = pixelFile(folder, layer.id);
            if (found != snapshot.pixels.end() &&
                TextureUtility::savePixelsPng(FileDialogs::toUtf8(path), found->second.rgba.data(), found->second.width,
                                              found->second.height, 4)) {
                keep.insert(FileDialogs::toUtf8(path.filename()));
            } else {
                success = false;
            }
        } else if (layer.type == Kdata::LayerType::SMART) {
            const std::filesystem::path path = smartFile(folder, layer.id);
            const Kdata::SmartSource* source = layer.smart.source.get();
            if (source != nullptr && !source->rgba.empty() &&
                TextureUtility::savePixelsPng(FileDialogs::toUtf8(path), source->rgba.data(), source->width, source->height, 4)) {
                keep.insert(FileDialogs::toUtf8(path.filename()));
            } else {
                success = false;
            }
        } else if (layer.type == Kdata::LayerType::DEPTH) {
            const auto found = snapshot.depth.find(layer.id);
            const std::filesystem::path path = depthFile(folder, layer.id);
            std::ofstream stream(path, std::ios::binary | std::ios::trunc);
            if (found != snapshot.depth.end() && stream) {
                stream.write(found->second.data(), static_cast<std::streamsize>(found->second.size()));
                if (stream) keep.insert(FileDialogs::toUtf8(path.filename()));
                else success = false;
            } else {
                success = false;
            }
        }
    }

    for (const int id : masksInUse(snapshot.layers)) {
        const auto found = snapshot.masks.find(id);
        const std::filesystem::path path = maskFile(folder, id);
        if (found != snapshot.masks.end() &&
            TextureUtility::savePixelsPng(FileDialogs::toUtf8(path), found->second.rgba.data(), found->second.width,
                                          found->second.height, 1)) {
            keep.insert(FileDialogs::toUtf8(path.filename()));
        } else {
            success = false;
        }
    }

    if (success) removeStaleFiles(folder, keep);   // eksik kayıtta eski dosyalar kalır
    std::cout << "[ProjectStore] " << (success ? "Kaydedildi: " : "Kayit eksik: ") << FileDialogs::toUtf8(folder) << "\n";
    return success;
}

bool ProjectStore::save(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack) {
    PageSnapshot snapshot;
    const bool captured = capture(state, layerStack, snapshot);
    const bool written = write(pageFolder(state.project, activePageId(state.pages)), state.project, snapshot);
    return captured && written;
}

bool ProjectStore::read(const std::filesystem::path& folder, PageSnapshot& out) {
    out = PageSnapshot{};
    const std::filesystem::path projectPath = folder / PROJECT_FILE;
    std::error_code error;
    if (!std::filesystem::exists(projectPath, error)) return false;

    Kdata::ProjectData savedProject(0, "");
    Kivilcim::KvlcmSerializer::LoadReport report;
    const bool loaded = Kivilcim::KvlcmSerializer::loadProject(FileDialogs::toUtf8(projectPath), savedProject, out.layers,
                                                               &out.legacyAdjustments, &out.crop, &report);
    out.incomplete = !loaded || report.damaged;
    if (!loaded) {
        std::cerr << "[ProjectStore] Proje dosyasi okunamadi: " << FileDialogs::toUtf8(projectPath) << "\n";
        return false;
    }

    for (Kdata::Layer& saved : out.layers.layers) {
        if (saved.isBackground) continue;
        if (saved.type == Kdata::LayerType::PIXEL) {
            int width = 0, height = 0, sourceWidth = 0, sourceHeight = 0;
            unsigned char* pixels = TextureUtility::loadFittedPixels(
                FileDialogs::toUtf8(pixelFile(folder, saved.id)), UNLIMITED_SIDE, 4, width, height, sourceWidth, sourceHeight);
            if (pixels == nullptr) {
                out.incomplete = true;
                continue;
            }
            PageSnapshot::Pixels image;
            image.rgba.assign(pixels, pixels + static_cast<std::size_t>(width) * height * 4);
            image.width = width;
            image.height = height;
            std::free(pixels);
            out.pixels.emplace(saved.id, std::move(image));
        } else if (saved.type == Kdata::LayerType::SMART) {
            const std::string name = saved.smart.source != nullptr ? saved.smart.source->name : std::string();
            saved.smart.source = SmartObjects::load(FileDialogs::toUtf8(smartFile(folder, saved.id)), name);
            if (saved.smart.source == nullptr) out.incomplete = true;
        } else if (saved.type == Kdata::LayerType::DEPTH) {
            std::ifstream stream(depthFile(folder, saved.id), std::ios::binary);
            if (!stream) {
                out.incomplete = true;
                continue;
            }
            std::ostringstream bytes(std::ios::binary);
            bytes << stream.rdbuf();
            out.depth.emplace(saved.id, bytes.str());
        }
    }
    for (const int id : masksInUse(out.layers)) {
        int width = 0, height = 0, sourceWidth = 0, sourceHeight = 0;
        unsigned char* pixels = TextureUtility::loadFittedPixels(
            FileDialogs::toUtf8(maskFile(folder, id)), UNLIMITED_SIDE, 4, width, height, sourceWidth, sourceHeight);
        if (pixels == nullptr) {
            out.incomplete = true;
            continue;
        }
        PageSnapshot::Pixels mask;
        mask.rgba.resize(static_cast<std::size_t>(width) * height);
        for (std::size_t i = 0; i < mask.rgba.size(); ++i) mask.rgba[i] = pixels[i * 4];   // gri: kırmızı kanal yeter
        mask.width = width;
        mask.height = height;
        std::free(pixels);
        out.masks.emplace(id, std::move(mask));
    }
    return true;
}

bool ProjectStore::load(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const AdjustmentPipeline& pipeline,
                        bool* incomplete) {
    PageSnapshot snapshot;
    const bool found = read(pageFolder(state.project, activePageId(state.pages)), snapshot);
    const bool complete = (!found || restore(state, layerStack, pipeline, snapshot)) && !snapshot.incomplete;
    if (incomplete != nullptr) *incomplete = !complete;
    return found;
}

bool ProjectStore::restore(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const AdjustmentPipeline& pipeline,
                           const PageSnapshot& snapshot) {
    bool complete = true;
    const Kdata::LayerData& savedLayers = snapshot.layers;
    state.crop = snapshot.crop;
    state.selection.shapes = snapshot.selection;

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
            background.pixelMask = saved.pixelMask;
            background.liquify = saved.liquify;
            continue;
        }
        maxId = std::max(maxId, saved.id);
    }
    layers.layers.push_back(background);

    for (const Kdata::Layer& saved : savedLayers.layers) {
        if (saved.isBackground) continue;

        if (saved.type == Kdata::LayerType::PIXEL) {
            const auto found = snapshot.pixels.find(saved.id);
            if (found != snapshot.pixels.end() &&
                layerStack.attachPixelLayer(saved.id, found->second.rgba.data(), found->second.width, found->second.height)) {
                layers.layers.push_back(saved);
            } else {
                std::cerr << "[ProjectStore] Piksel katmani yuklenemedi: " << saved.name << "\n";
                complete = false;
            }
        } else if (saved.type == Kdata::LayerType::DEPTH) {
            const auto found = snapshot.depth.find(saved.id);
            auto document = std::make_unique<Kdepth::DepthLayerDocument>();
            std::istringstream stream(found != snapshot.depth.end() ? found->second : std::string(), std::ios::binary);
            if (found == snapshot.depth.end() ||
                !document->initialize(pipeline.getSourcePixels(), pipeline.getProxyWidth(), pipeline.getProxyHeight()) ||
                !document->load(stream)) {
                std::cerr << "[ProjectStore] Fiziksel katman yuklenemedi: " << saved.name << "\n";
                complete = false;
                continue;
            }
            layerStack.attachDepthLayer(saved.id, std::move(document));
            layers.layers.push_back(saved);
        } else if (saved.type == Kdata::LayerType::GROUP || saved.type == Kdata::LayerType::ADJUSTMENT) {
            layers.layers.push_back(saved);
        } else if (saved.type == Kdata::LayerType::SMART) {
            if (saved.smart.source != nullptr && !saved.smart.source->rgba.empty()) layers.layers.push_back(saved);
            else complete = false;
        } else if (saved.type == Kdata::LayerType::TEXT || saved.type == Kdata::LayerType::SHAPE ||
                   saved.type == Kdata::LayerType::LIGHT || saved.type == Kdata::LayerType::MATERIAL) {
            // Metnin piksel hali TextPipeline'da, şeklinki ShapePipeline'da, ışığın aydınlatması LightingPipeline'da,
            // materyalin sonucu MaterialPipeline'da yeniden üretilir.
            layers.layers.push_back(saved);
        }
    }

    // Eski kayıtlardaki genel (katmansız) ayarlar arka planın alt öğelerine taşınır
    // (eski tür numaraları: 4 pozlama, 3 renk dengesi, 1 parlaklık, 5 gölge, 2 ton, 6 bulanıklık; bu sırayla).
    if (layers.layers.front().adjustments.empty()) {
        for (const int legacyType : {4, 3, 1, 5, 2, 6}) {
            if (Kdata::LegacyAdjustments::changed(legacyType, snapshot.legacyAdjustments)) {
                layers.layers.front().adjustments.push_back(
                    Kdata::LegacyAdjustments::fromContext(legacyType, snapshot.legacyAdjustments));
            }
        }
    }

    // Kayıtlı eklentiler: kurulu olmayanlar bildirilir (ayarları etkisiz geçer, kaydederken korunur).
    layers.usedPlugins = savedLayers.usedPlugins;
    for (const auto& [pluginId, version] : layers.usedPlugins) {
        const std::optional<Kplugin::PluginInfo> plugin = Kplugin::PluginRegistry::find(pluginId);
        if (!plugin || plugin->status != Kplugin::Status::ACTIVE) {
            std::cout << "[ProjectStore] Eklenti bulunamadi: " << pluginId << " " << version
                      << " (ayarlari etkisiz gecer, kayitta korunur)\n";
        } else if (plugin->manifest.version.text() != version) {
            std::cout << "[ProjectStore] Eklenti surumu farkli: " << pluginId << " kayitta " << version << ", kurulu "
                      << plugin->manifest.version.text() << "\n";
        }
    }

    // Ayar kimlikleri yeniden dağıtılır (katmanlar arası benzersiz).
    int nextAdjustmentId = 1;
    for (Kdata::Layer& layer : layers.layers) {
        for (Kdata::LayerAdjustment& adjustment : layer.adjustments) adjustment.id = nextAdjustmentId++;
    }
    layers.nextAdjustmentId = nextAdjustmentId;
    layers.activeAdjustmentId = -1;

    // Piksel maskeleri; dosyası okunamayan maske kaldırılır.
    int maxMaskId = 0;
    const auto attachMask = [&](Kdata::PixelMask& mask) {
        if (!mask.exists()) return;
        maxMaskId = std::max(maxMaskId, mask.id);
        const auto found = snapshot.masks.find(mask.id);
        if (found == snapshot.masks.end() ||
            !layerStack.attachMask(mask.id, found->second.rgba.data(), found->second.width, found->second.height)) {
            std::cerr << "[ProjectStore] Maske yuklenemedi: " << mask.id << "\n";
            mask = {};
            complete = false;
        }
    };
    for (Kdata::Layer& layer : layers.layers) {
        attachMask(layer.pixelMask);
        for (Kdata::LayerAdjustment& adjustment : layer.adjustments) attachMask(adjustment.pixelMask);
    }
    layers.nextMaskId = maxMaskId + 1;
    layers.maskEditing = false;
    layers.maskRequest = Kdata::MaskRequest::NONE;

    layers.nextLayerId = maxId + 1;
    layers.activeLayerIndex = static_cast<int>(layers.layers.size()) - 1;
    Kdata::LayerTree::normalize(layers);
    layerStack.markContentChanged();

    std::cout << "[ProjectStore] Yuklendi: " << layers.layers.size() << " katman\n";
    return complete;
}

namespace {

// Proje klasörünün içindeki yollar göreli yazılır (ör. sesler/muzik.mp3); dışındakiler mutlak.
std::string storedPath(const std::filesystem::path& root, const std::string& pathUtf8) {
    std::error_code error;
    const std::filesystem::path path = FileDialogs::fromUtf8(pathUtf8);
    const std::filesystem::path relative = std::filesystem::relative(path, root, error);
    if (error || relative.empty() || relative.native().rfind(L"..", 0) == 0) return pathUtf8;
    return FileDialogs::toUtf8(relative.generic_wstring());
}

std::string resolvedPath(const std::filesystem::path& root, const std::string& storedUtf8) {
    const std::filesystem::path path = FileDialogs::fromUtf8(storedUtf8);
    if (path.is_absolute()) return storedUtf8;
    return FileDialogs::toUtf8(root / path);
}

}  // namespace

bool ProjectStore::savePages(const Kdata::ProjectData& project, const Kdata::PagesData& pages) {
    const std::filesystem::path root = projectFolder(project);
    std::error_code error;
    std::filesystem::create_directories(root, error);

    const std::filesystem::path path = root / PAGES_FILE;
    const std::filesystem::path temporary = root / "sayfalar.kvlcm.yaziliyor";
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        if (!file) return false;
        file << PAGES_HEADER << "\n";
        file << "# SAYFA <kimlik> <genislik> <yukseklik> <r> <g> <b> \"<ad>\" \"<gorsel>\"\n";
        file << "SONRAKI " << pages.nextPageId << "\n";
        file << "ETKIN " << std::max(0, pages.activeIndex) << "\n";
        file << "SUNUM " << (pages.presentation ? 1 : 0) << "\n";
        const Kdata::PresentationSettings& settings = pages.settings;
        char number[64];
        if (!settings.musicPath.empty()) {
            std::snprintf(number, sizeof(number), "%.3f", settings.musicVolume);
            file << "MUZIK " << quote(storedPath(root, settings.musicPath)) << " " << number << " "
                 << (settings.musicLoop ? 1 : 0) << " " << (settings.duckMusic ? 1 : 0) << "\n";
        }
        std::snprintf(number, sizeof(number), "%.2f", settings.autoAdvance);
        file << "GOSTERIM " << number << " " << (settings.loopShow ? 1 : 0) << " " << (settings.advanceAfterAudio ? 1 : 0) << "\n";
        if (settings.slideWidth > 0 && settings.slideHeight > 0) {
            file << "SLAYT " << settings.slideWidth << " " << settings.slideHeight << "\n";
        }
        char color[64];
        for (const Kdata::PageData& page : pages.pages) {
            std::snprintf(color, sizeof(color), "%.4f %.4f %.4f", page.bgColor[0], page.bgColor[1], page.bgColor[2]);
            file << "SAYFA " << page.id << " " << page.width << " " << page.height << " " << color << " "
                 << quote(page.name) << " " << quote(page.imagePath) << "\n";
        }
        for (const Kdata::PageData& page : pages.pages) {
            if (page.audioPath.empty()) continue;
            std::snprintf(number, sizeof(number), "%.3f", page.audioVolume);
            file << "SES " << page.id << " " << quote(storedPath(root, page.audioPath)) << " " << number << "\n";
        }
        // HAREKET <sayfa> <tür> <süre> <güç>
        for (const Kdata::PageData& page : pages.pages) {
            if (page.motion.kind == Kdata::PageMotionKind::NONE) continue;
            std::snprintf(number, sizeof(number), "%.2f %.3f", page.motion.duration, page.motion.strength);
            file << "HAREKET " << page.id << " " << PageMotionPlayer::keyword(page.motion.kind) << " " << number << "\n";
        }
        // GECIS <sayfa> "<eklenti>/<geçiş>" <süre> <yön> [anahtar değer]...
        for (const Kdata::PageData& page : pages.pages) {
            const Kdata::PageTransition& transition = page.transition;
            if (transition.id.empty()) continue;
            std::snprintf(number, sizeof(number), "%.3f", transition.duration);
            file << "GECIS " << page.id << " " << quote(transition.id) << " " << number << " "
                 << Krender::directionKeyword(static_cast<Krender::TransitionDirection>(std::clamp(transition.direction, 0, 3)));
            for (const auto& [key, value] : transition.values) {
                std::snprintf(number, sizeof(number), "%.6g", value);
                file << " " << key << " " << number;
            }
            file << "\n";
        }
        if (!file) return false;
    }
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(path, error);
        std::filesystem::rename(temporary, path, error);
        if (error) return false;
    }

    // Silinen sayfaların klasörleri.
    std::set<std::string> listed;
    for (const Kdata::PageData& page : pages.pages) listed.insert("sayfa_" + std::to_string(page.id));
    for (const auto& entry : std::filesystem::directory_iterator(root, error)) {
        const std::string name = FileDialogs::toUtf8(entry.path().filename());
        if (entry.is_directory(error) && name.rfind("sayfa_", 0) == 0 && listed.find(name) == listed.end()) {
            std::filesystem::remove_all(entry.path(), error);
        }
    }
    // İlk kayıtta; sonraki ad değişikliklerini kütüphane yazar (açık belgenin adı eski kalmış olabilir).
    if (loadLabel(root).name.empty()) saveLabel(project);
    return true;
}

ProjectLabel ProjectStore::loadLabel(const std::filesystem::path& projectFolder) {
    ProjectLabel label;
    std::ifstream file(projectFolder / LABEL_FILE, std::ios::binary);
    std::string line;
    while (std::getline(file, line)) {
        const std::vector<std::string> words = tokens(line);
        if (words.size() < 2) continue;
        if (words[0] == "AD" && FileDialogs::isValidUtf8(words[1])) label.name = words[1];
        else if (words[0] == "LISTE_DISI") label.unlisted = words[1] == "1";
    }
    return label;
}

bool ProjectStore::saveLabel(const Kdata::ProjectData& project, bool unlisted) {
    if (!exists(project)) return false;
    const std::filesystem::path root = projectFolder(project);
    std::string name = project.name;
    std::replace_if(name.begin(), name.end(), [](char c) { return c == '\n' || c == '\r'; }, ' ');
    std::error_code error;
    if (const ProjectLabel current = loadLabel(root);
        std::filesystem::exists(root / LABEL_FILE, error) && current.name == name && current.unlisted == unlisted) {
        return true;
    }
    const std::filesystem::path temporary = root / "kunye.kvlcm.yaziliyor";
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        file << LABEL_HEADER << "\n" << "AD " << quote(name) << "\n" << "LISTE_DISI " << (unlisted ? 1 : 0) << "\n";
        if (!file) return false;
    }
    std::filesystem::rename(temporary, root / LABEL_FILE, error);
    return !error;
}

void ProjectStore::loadPages(const Kdata::ProjectData& project, Kdata::PagesData& pages, DocumentState* state) {
    bool newer = false, damaged = false;
    pages.pages.clear();
    pages.activeIndex = 0;
    pages.nextPageId = 1;
    pages.structureModified = false;
    pages.presentation = false;
    pages.settings = Kdata::PresentationSettings{};
    struct AudioLine {
        int pageId;
        std::string path;
        float volume;
    };
    std::vector<AudioLine> audioLines;   // SES satırları sayfa satırlarından sonra gelir
    std::map<int, Kdata::PageMotion> motions;           // HAREKET satırları
    std::map<int, Kdata::PageTransition> transitions;   // GECIS satırları (sayfa kimliğiyle)

    std::error_code existsError;
    const std::filesystem::path pagesPath = projectFolder(project) / PAGES_FILE;
    const bool listExists = std::filesystem::exists(pagesPath, existsError);
    std::ifstream file(pagesPath, std::ios::binary);
    std::string line;
    if (file && std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        newer = isNewerHeader(line, PAGES_HEADER);
        if (line == PAGES_HEADER) {
            while (std::getline(file, line)) {
                const std::vector<std::string> words = tokens(line);
                if (words.empty() || words[0].empty() || words[0][0] == '#') continue;
                try {
                    if (words[0] == "SONRAKI" && words.size() >= 2) {
                        pages.nextPageId = std::max(1, std::stoi(words[1]));
                    } else if (words[0] == "ETKIN" && words.size() >= 2) {
                        pages.activeIndex = std::stoi(words[1]);
                    } else if (words[0] == "SUNUM" && words.size() >= 2) {
                        pages.presentation = std::stoi(words[1]) != 0;
                    } else if (words[0] == "MUZIK" && words.size() >= 2) {
                        Kdata::PresentationSettings& settings = pages.settings;
                        settings.musicPath = resolvedPath(projectFolder(project), words[1]);
                        if (words.size() >= 3) settings.musicVolume = std::clamp(std::stof(words[2]), 0.0f, 1.0f);
                        if (words.size() >= 4) settings.musicLoop = std::stoi(words[3]) != 0;
                        if (words.size() >= 5) settings.duckMusic = std::stoi(words[4]) != 0;
                    } else if (words[0] == "GOSTERIM" && words.size() >= 3) {
                        pages.settings.autoAdvance = std::max(0.0f, std::stof(words[1]));
                        pages.settings.loopShow = std::stoi(words[2]) != 0;
                        if (words.size() >= 4) pages.settings.advanceAfterAudio = std::stoi(words[3]) != 0;
                    } else if (words[0] == "SLAYT" && words.size() >= 3) {
                        pages.settings.slideWidth = std::stoi(words[1]);
                        pages.settings.slideHeight = std::stoi(words[2]);
                    } else if (words[0] == "SES" && words.size() >= 3) {
                        audioLines.push_back({std::stoi(words[1]), resolvedPath(projectFolder(project), words[2]),
                                              words.size() >= 4 ? std::clamp(std::stof(words[3]), 0.0f, 1.0f) : 1.0f});
                    } else if (words[0] == "GECIS" && words.size() >= 5) {
                        Kdata::PageTransition transition;
                        transition.id = words[2];
                        transition.duration = std::clamp(std::stof(words[3]), 0.1f, 10.0f);
                        Krender::TransitionDirection direction = Krender::TransitionDirection::LEFT;
                        if (Krender::parseDirection(words[4], direction)) transition.direction = static_cast<int>(direction);
                        for (std::size_t i = 5; i + 1 < words.size(); i += 2) transition.values[words[i]] = std::stof(words[i + 1]);
                        transitions[std::stoi(words[1])] = std::move(transition);
                    } else if (words[0] == "HAREKET" && words.size() >= 5) {
                        Kdata::PageMotion motion;
                        if (PageMotionPlayer::parse(words[2], motion.kind)) {
                            motion.duration = std::clamp(std::stof(words[3]), 0.5f, 600.0f);
                            motion.strength = std::clamp(std::stof(words[4]), 0.0f, 1.0f);
                            motions[std::stoi(words[1])] = motion;
                        } else {
                            newer = true;       // sonraki sürümün hareketi
                        }
                    } else if (words[0] == "SAYFA" && words.size() >= 9) {
                        Kdata::PageData page;
                        page.id = std::stoi(words[1]);
                        page.width = std::stoi(words[2]);
                        page.height = std::stoi(words[3]);
                        for (int c = 0; c < 3; ++c) page.bgColor[c] = std::stof(words[4 + c]);
                        page.name = words[7];
                        page.imagePath = words[8];
                        const bool duplicate = std::any_of(pages.pages.begin(), pages.pages.end(),
                                                           [&](const Kdata::PageData& other) { return other.id == page.id; });
                        if (page.id >= 0 && !duplicate) pages.pages.push_back(page);
                        else damaged = true;
                    } else {
                        static const std::set<std::string> KNOWN = {"SONRAKI", "ETKIN", "SUNUM", "MUZIK", "GOSTERIM", "SLAYT", "SES", "GECIS", "HAREKET", "SAYFA"};
                        (KNOWN.count(words[0]) != 0 ? damaged : newer) = true;   // eksik satır / sonraki sürümün satırı
                    }
                } catch (const std::exception&) {
                    damaged = true;
                    std::cerr << "[ProjectStore] Sayfa satiri okunamadi: " << line << "\n";
                }
            }
        }
    }

    if (listExists && pages.pages.empty()) damaged = true;
    if (state != nullptr) *state = newer ? DocumentState::NEWER : damaged ? DocumentState::DAMAGED : DocumentState::OK;

    if (pages.pages.empty()) {
        // Eski kayıt (ya da yeni proje): projenin kendisi tek sayfadır.
        Kdata::PageData page;
        page.id = 0;
        page.name = std::string(Kcore::tr("Sayfa ")) + "1";
        page.imagePath = project.imagePath;
        page.width = project.projectWidth;
        page.height = project.projectHeight;
        for (int c = 0; c < 3; ++c) page.bgColor[c] = project.bgColor[c];
        pages.pages.push_back(page);
        pages.activeIndex = 0;
    }
    for (const Kdata::PageData& page : pages.pages) pages.nextPageId = std::max(pages.nextPageId, page.id + 1);
    if (!pages.valid(pages.activeIndex)) pages.activeIndex = 0;
    if (pages.count() > 1) pages.presentation = true;   // SUNUM satırı olmayan çok sayfalı kayıtlar
    for (const AudioLine& line : audioLines) {
        for (Kdata::PageData& page : pages.pages) {
            if (page.id != line.pageId) continue;
            page.audioPath = line.path;
            page.audioVolume = line.volume;
        }
    }
    for (Kdata::PageData& page : pages.pages) {
        if (const auto found = transitions.find(page.id); found != transitions.end()) page.transition = found->second;
        if (const auto found = motions.find(page.id); found != motions.end()) page.motion = found->second;
    }
}

namespace {
bool sameFileContent(const std::filesystem::path& a, const std::filesystem::path& b) {
    std::error_code error;
    if (std::filesystem::file_size(a, error) != std::filesystem::file_size(b, error) || error) return false;
    std::ifstream first(a, std::ios::binary), second(b, std::ios::binary);
    char bufferA[65536], bufferB[65536];
    while (first && second) {
        first.read(bufferA, sizeof(bufferA));
        second.read(bufferB, sizeof(bufferB));
        if (first.gcount() != second.gcount() || std::memcmp(bufferA, bufferB, static_cast<std::size_t>(first.gcount())) != 0) return false;
    }
    return true;
}
}  // namespace

// Sunum sesleri proje klasörünün sesler/ alt klasörüne kopyalanır (proje taşınınca da çalsın).
std::string ProjectStore::importAudio(const Kdata::ProjectData& project, const std::string& sourceUtf8, std::string& error) {
    const std::filesystem::path source = FileDialogs::fromUtf8(sourceUtf8);
    const std::filesystem::path folder = projectFolder(project) / "sesler";
    std::error_code code;
    std::filesystem::create_directories(folder, code);
    if (code) {
        error = Kcore::tr("Ses klasörü oluşturulamadı.");
        return {};
    }
    // Zaten proje klasöründeyse kopyalanmaz.
    const std::filesystem::path canonicalSource = std::filesystem::weakly_canonical(source, code);
    const std::filesystem::path canonicalFolder = std::filesystem::weakly_canonical(folder, code);
    if (canonicalSource.parent_path() == canonicalFolder) return FileDialogs::toUtf8(canonicalSource);

    const std::wstring stem = source.stem().wstring();
    const std::wstring extension = source.extension().wstring();
    std::filesystem::path target = folder / source.filename();
    for (int n = 2; std::filesystem::exists(target, code) && n < 1000; ++n) {
        if (sameFileContent(source, target)) return FileDialogs::toUtf8(target);   // aynı ses zaten kopyalanmış
        target = folder / (stem + L"_" + std::to_wstring(n) + extension);
    }
    std::filesystem::copy_file(source, target, code);
    if (code) {
        error = Kcore::tr("Ses dosyası kopyalanamadı: ") + code.message();
        return {};
    }
    return FileDialogs::toUtf8(target);
}

// ---------------------------------------------------------------- bağlantılar
std::vector<PageLink> ProjectStore::loadLinks(const std::filesystem::path& folder) {
    std::vector<PageLink> links;
    std::ifstream stream(folder / LINKS_FILE);
    std::string line;
    if (!stream || !std::getline(stream, line) || line.rfind(LINKS_HEADER, 0) != 0) return links;
    while (std::getline(stream, line)) {
        std::istringstream fields(line);
        std::string keyword;
        PageLink link;
        if (fields >> keyword && keyword == "BAGLANTI" &&
            fields >> link.layerId >> link.sourceProject >> link.sourcePage >> link.revision) {
            links.push_back(link);
        }
    }
    return links;
}

bool ProjectStore::saveLinks(const std::filesystem::path& folder, const std::vector<PageLink>& links) {
    std::error_code error;
    if (links.empty()) {
        std::filesystem::remove(folder / LINKS_FILE, error);
        return true;
    }
    std::filesystem::create_directories(folder, error);
    std::ofstream stream(folder / LINKS_FILE, std::ios::trunc);
    if (!stream) return false;
    stream << LINKS_HEADER << "\n";
    stream << "# BAGLANTI <katman (-1: sayfa)> <kaynak proje> <kaynak sayfa> <surum>\n";
    for (const PageLink& link : links) {
        stream << "BAGLANTI " << link.layerId << " " << link.sourceProject << " " << link.sourcePage << " " << link.revision
               << "\n";
    }
    return static_cast<bool>(stream);
}

long long ProjectStore::pageRevision(const Kdata::ProjectData& project, int pageId) {
    std::error_code error;
    const auto time = std::filesystem::last_write_time(pageFolder(project, pageId) / PROJECT_FILE, error);
    if (error) return 0;
    return static_cast<long long>(time.time_since_epoch().count());
}

bool ProjectStore::savePreview(const std::filesystem::path& folder, const std::vector<unsigned char>& rgba, int width,
                               int height) {
    if (rgba.empty() || width <= 0 || height <= 0) return false;
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    return TextureUtility::savePixelsPng(FileDialogs::toUtf8(folder / PREVIEW_FILE), rgba.data(), width, height, 4);
}

std::vector<unsigned char> ProjectStore::loadPreview(const std::filesystem::path& folder, int& width, int& height) {
    width = 0;
    height = 0;
    std::vector<unsigned char> result;
    std::error_code error;
    const std::filesystem::path path = folder / PREVIEW_FILE;
    if (!std::filesystem::exists(path, error)) return result;
    int sourceWidth = 0, sourceHeight = 0;
    unsigned char* pixels =
        TextureUtility::loadFittedPixels(FileDialogs::toUtf8(path), UNLIMITED_SIDE, 4, width, height, sourceWidth, sourceHeight);
    if (pixels == nullptr) return result;
    result.assign(pixels, pixels + static_cast<std::size_t>(width) * height * 4);
    std::free(pixels);
    return result;
}

} // namespace Kui
