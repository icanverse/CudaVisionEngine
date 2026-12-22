#include "Persistence/ProjectStore.h"
#include "Persistence/FileDialogs.h"

#include "Depth/DepthLayerDocument.h"
#include "Persistence/AppPaths.h"
#include "Persistence/KvlcmSerializer.h"
#include "Plugin/PluginRegistry.h"
#include "Render/AdjustmentRegistry.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerStack.h"
#include "TextureUtility/TextureUtility.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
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

int activePageId(const Kdata::PagesData& pages) {
    return pages.valid(pages.activeIndex) ? pages.pages[pages.activeIndex].id : 0;
}

} // namespace

std::size_t PageSnapshot::byteSize() const {
    std::size_t total = 0;
    for (const auto& [id, image] : pixels) total += image.rgba.size();
    for (const auto& [id, bytes] : depth) total += bytes.size();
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
    return success;
}

bool ProjectStore::write(const std::filesystem::path& folder, const Kdata::ProjectData& page, const PageSnapshot& snapshot) {
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    if (error) {
        std::cerr << "[ProjectStore] Proje klasoru olusturulamadi: " << folder.string() << "\n";
        return false;
    }

    bool success = Kivilcim::KvlcmSerializer::saveProjectData(
        FileDialogs::toUtf8(folder / PROJECT_FILE), page, snapshot.layers, snapshot.legacyAdjustments, &snapshot.crop);

    std::set<std::string> keep;
    for (const Kdata::Layer& layer : snapshot.layers.layers) {
        if (layer.type == Kdata::LayerType::PIXEL && !layer.isBackground) {
            const auto found = snapshot.pixels.find(layer.id);
            const std::filesystem::path path = pixelFile(folder, layer.id);
            if (found != snapshot.pixels.end() &&
                TextureUtility::savePixelsPng(FileDialogs::toUtf8(path), found->second.rgba.data(), found->second.width,
                                              found->second.height, 4)) {
                keep.insert(path.filename().string());
            } else {
                success = false;
            }
        } else if (layer.type == Kdata::LayerType::DEPTH) {
            const auto found = snapshot.depth.find(layer.id);
            const std::filesystem::path path = depthFile(folder, layer.id);
            std::ofstream stream(path, std::ios::binary | std::ios::trunc);
            if (found != snapshot.depth.end() && stream) {
                stream.write(found->second.data(), static_cast<std::streamsize>(found->second.size()));
                if (stream) keep.insert(path.filename().string());
                else success = false;
            } else {
                success = false;
            }
        }
    }

    removeStaleFiles(folder, keep);
    std::cout << "[ProjectStore] " << (success ? "Kaydedildi: " : "Kayit eksik: ") << folder.string() << "\n";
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
    if (!Kivilcim::KvlcmSerializer::loadProject(FileDialogs::toUtf8(projectPath), savedProject, out.layers,
                                                &out.legacyAdjustments, &out.crop)) {
        std::cerr << "[ProjectStore] Proje dosyasi okunamadi: " << projectPath.string() << "\n";
        return false;
    }

    for (const Kdata::Layer& saved : out.layers.layers) {
        if (saved.isBackground) continue;
        if (saved.type == Kdata::LayerType::PIXEL) {
            int width = 0, height = 0, sourceWidth = 0, sourceHeight = 0;
            unsigned char* pixels = TextureUtility::loadFittedPixels(
                FileDialogs::toUtf8(pixelFile(folder, saved.id)), UNLIMITED_SIDE, 4, width, height, sourceWidth, sourceHeight);
            if (pixels == nullptr) continue;
            PageSnapshot::Pixels image;
            image.rgba.assign(pixels, pixels + static_cast<std::size_t>(width) * height * 4);
            image.width = width;
            image.height = height;
            std::free(pixels);
            out.pixels.emplace(saved.id, std::move(image));
        } else if (saved.type == Kdata::LayerType::DEPTH) {
            std::ifstream stream(depthFile(folder, saved.id), std::ios::binary);
            if (!stream) continue;
            std::ostringstream bytes(std::ios::binary);
            bytes << stream.rdbuf();
            out.depth.emplace(saved.id, bytes.str());
        }
    }
    return true;
}

bool ProjectStore::load(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const AdjustmentPipeline& pipeline) {
    PageSnapshot snapshot;
    if (!read(pageFolder(state.project, activePageId(state.pages)), snapshot)) return false;
    restore(state, layerStack, pipeline, snapshot);
    return true;
}

void ProjectStore::restore(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const AdjustmentPipeline& pipeline,
                           const PageSnapshot& snapshot) {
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
            continue;
        }
        maxId = std::max(maxId, saved.id);
    }
    layers.layers.push_back(background);

    for (const Kdata::Layer& saved : savedLayers.layers) {
        if (saved.isBackground) continue;

        if (saved.type == Kdata::LayerType::PIXEL) {
            const auto found = snapshot.pixels.find(saved.id);
            if (found == snapshot.pixels.end()) continue;
            if (layerStack.attachPixelLayer(saved.id, found->second.rgba.data(), found->second.width, found->second.height)) {
                layers.layers.push_back(saved);
            }
        } else if (saved.type == Kdata::LayerType::DEPTH) {
            const auto found = snapshot.depth.find(saved.id);
            auto document = std::make_unique<Kdepth::DepthLayerDocument>();
            std::istringstream stream(found != snapshot.depth.end() ? found->second : std::string(), std::ios::binary);
            if (found == snapshot.depth.end() ||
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

    layers.nextLayerId = maxId + 1;
    layers.activeLayerIndex = static_cast<int>(layers.layers.size()) - 1;
    layerStack.markContentChanged();

    std::cout << "[ProjectStore] Yuklendi: " << layers.layers.size() << " katman\n";
}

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
        char color[64];
        for (const Kdata::PageData& page : pages.pages) {
            std::snprintf(color, sizeof(color), "%.4f %.4f %.4f", page.bgColor[0], page.bgColor[1], page.bgColor[2]);
            file << "SAYFA " << page.id << " " << page.width << " " << page.height << " " << color << " "
                 << quote(page.name) << " " << quote(page.imagePath) << "\n";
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
        const std::string name = entry.path().filename().string();
        if (entry.is_directory(error) && name.rfind("sayfa_", 0) == 0 && listed.find(name) == listed.end()) {
            std::filesystem::remove_all(entry.path(), error);
        }
    }
    return true;
}

void ProjectStore::loadPages(const Kdata::ProjectData& project, Kdata::PagesData& pages) {
    pages.pages.clear();
    pages.activeIndex = 0;
    pages.nextPageId = 1;
    pages.structureModified = false;
    pages.presentation = false;

    std::ifstream file(projectFolder(project) / PAGES_FILE, std::ios::binary);
    std::string line;
    if (file && std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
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
                    }
                } catch (const std::exception&) {
                    std::cerr << "[ProjectStore] Sayfa satiri okunamadi: " << line << "\n";
                }
            }
        }
    }

    if (pages.pages.empty()) {
        // Eski kayıt (ya da yeni proje): projenin kendisi tek sayfadır.
        Kdata::PageData page;
        page.id = 0;
        page.name = "Sayfa 1";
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
}

// ---------------------------------------------------------------- bağlantılar
namespace {
constexpr const char* LINKS_FILE = "baglantilar.kvlcm";
constexpr const char* LINKS_HEADER = "KVLCM_BAGLANTILAR 1";
} // namespace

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
