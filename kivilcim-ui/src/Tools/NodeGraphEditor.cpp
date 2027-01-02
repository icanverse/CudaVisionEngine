#include "Tools/NodeGraphEditor.h"
#include "Platform/Locale.h"

#include "Dialogs/DialogFrame.h"
#include "Layers/ToolboxIconButton.h"
#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"
#include "Processing/AdjustmentPipeline.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include "Codegen/MaterialCodegen.h"
#include "Codegen/TransitionCodegen.h"
#include "Codegen/TransitionGenerator.h"
#include "Cuda/CudaBuffer.cuh"
#include "Io/MaterialFile.h"
#include "Platform/Resources.h"
#include "Plugin/PluginInstaller.h"
#include "Plugin/PluginRegistry.h"
#include "Presentation/TransitionPlayer.h"
#include "Render/TransitionRegistry.h"
#include "Runtime/MaterialCompiler.h"
#include "TextureUtility/CudaDynamicTexture.cuh"
#include "node-editor/imgui_node_editor.h"

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using Kcore::tr;

namespace ed = ax::NodeEditor;

namespace Kui {

namespace {

constexpr float LIBRARY_WIDTH = 210.0f;
constexpr float SIDE_PANEL_WIDTH = 320.0f;
constexpr int PREVIEW_SIZE = 576;              // çizilen boyutun ~2 katı: yüksek DPI ve yakınlaştırmada keskin
constexpr int THUMB_SIZE = 160;               // düğüm önizlemesi (çizilen boyutun ~2 katı)
constexpr int MAX_THUMBS = 48;                // şerit: 160 × 7680
constexpr float THUMB_DRAW = 88.0f;
constexpr float PIN_RADIUS = 4.5f;
constexpr int IMAGE_PREVIEW_SIDE = 640;        // kullanıcının görselinde önizleme
constexpr std::size_t MAX_UNDO = 100;
constexpr int PAGE_THUMB_WIDTH = 192;          // geçiş kipinde düğüm önizlemesi (16:9)
constexpr int PAGE_THUMB_HEIGHT = 108;
constexpr int THUMBS_PER_FRAME = 6;            // geçiş kipinde her karede yenilenen düğüm önizlemesi
constexpr float TRANSITION_PAUSE = 0.7f;       // iki oynatma arasında yeni sayfada bekleme (sn)
constexpr float TEMPLATE_STRIP_HEIGHT = 50.0f;
constexpr int PORT_SLOTS = 32;                 // pin kimliği: düğüm × 64 + (çıkış ? 32 : 0) + port
Knode::Language language() { return Kcore::Locale::english() ? Knode::Language::ENGLISH : Knode::Language::TURKISH; }

// --------------------------------------------------------------- kimlik kodlama
ed::PinId pinId(int node, bool output, int port) {
    return ed::PinId(static_cast<uintptr_t>(node) * 64 + (output ? PORT_SLOTS : 0) + static_cast<uintptr_t>(port));
}
void decodePin(ed::PinId id, int& node, bool& output, int& port) {
    const uintptr_t value = id.Get();
    node = static_cast<int>(value / 64);
    output = (value % 64) >= static_cast<uintptr_t>(PORT_SLOTS);
    port = static_cast<int>(value % PORT_SLOTS);
}
ed::LinkId linkId(const Knode::NodeLink& link) {
    return ed::LinkId(static_cast<uintptr_t>(link.toNode) * 64 + static_cast<uintptr_t>(link.toPort) + 1);
}
void decodeLink(ed::LinkId id, int& toNode, int& toPort) {
    const uintptr_t value = id.Get() - 1;
    toNode = static_cast<int>(value / 64);
    toPort = static_cast<int>(value % 64);
}

// --------------------------------------------------------------- renkler
ImU32 typeColor(Knode::PortType type, float alpha = 1.0f) {
    const int a = static_cast<int>(alpha * 255.0f);
    switch (type) {
        case Knode::PortType::NUMBER: return IM_COL32(170, 170, 176, a);
        case Knode::PortType::VECTOR: return IM_COL32(127, 119, 221, a);
        default:                      return IM_COL32(239, 159, 39, a);
    }
}

ImU32 categoryColor(Knode::NodeCategory category) {
    switch (category) {
        case Knode::NodeCategory::INPUT:    return IM_COL32(29, 158, 117, 255);
        case Knode::NodeCategory::CONSTANT: return IM_COL32(110, 110, 118, 255);
        case Knode::NodeCategory::MATH:     return IM_COL32(83, 74, 183, 255);
        case Knode::NodeCategory::NOISE:    return IM_COL32(95, 94, 90, 255);
        case Knode::NodeCategory::PATTERN:  return IM_COL32(216, 90, 48, 255);
        case Knode::NodeCategory::LIGHT:    return IM_COL32(186, 117, 23, 255);
        case Knode::NodeCategory::EFFECT:   return IM_COL32(212, 83, 126, 255);
        default:                            return SircaTheme::u32(SircaTheme::palette().accent);
    }
}

constexpr Knode::NodeCategory CATEGORIES[] = {
    Knode::NodeCategory::INPUT, Knode::NodeCategory::CONSTANT, Knode::NodeCategory::MATH, Knode::NodeCategory::NOISE,
    Knode::NodeCategory::PATTERN, Knode::NodeCategory::LIGHT, Knode::NodeCategory::EFFECT};

// Büyük / küçük harf duyarsız arama (ASCII; Türkçe harfler olduğu gibi karşılaştırılır).
bool matches(const char* text, const char* filter) {
    if (filter == nullptr || filter[0] == '\0') return true;
    const std::string haystack(text);
    const std::string needle(filter);
    const auto lower = [](std::string value) {
        for (char& c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return value;
    };
    return lower(haystack).find(lower(needle)) != std::string::npos;
}

std::string formatValue(const Knode::PortDefinition& port, const Knode::NodeValue& value) {
    char text[64];
    if (port.type == Knode::PortType::NUMBER) std::snprintf(text, sizeof(text), "%.2f", value.x);
    else std::snprintf(text, sizeof(text), "%.2f %.2f %.2f", value.x, value.y, value.z);
    return text;
}

// Kütüphanede görünürlük: geçişe özgü düğümler yalnızca geçişte, geçişte anlamsız olanlar yalnızca materyalde.
bool offered(const Knode::NodeDefinition& definition, Knode::GraphContext context) {
    if (context == Knode::GraphContext::TRANSITION) return (definition.contexts & Knode::IN_TRANSITION) != 0;
    return definition.contexts != static_cast<unsigned>(Knode::IN_TRANSITION);
}

// Belgede tek sayfa varken önizlemenin ikinci sayfası: sade bir manzara (RGBA, satır 0 alt kenar).
std::vector<unsigned char> samplePage(int width, int height, bool second) {
    std::vector<unsigned char> pixels(static_cast<std::size_t>(width) * height * 4);
    const auto put = [&](int x, int y, float r, float g, float b) {
        unsigned char* p = pixels.data() + (static_cast<std::size_t>(y) * width + x) * 4;
        p[0] = static_cast<unsigned char>(r), p[1] = static_cast<unsigned char>(g), p[2] = static_cast<unsigned char>(b), p[3] = 255;
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float u = static_cast<float>(x) / width, v = static_cast<float>(y) / height;
            const float ridge = 0.38f + 0.12f * std::sin(u * 7.0f + (second ? 2.0f : 0.0f)) + 0.05f * std::sin(u * 17.0f);
            const float dx = (u - (second ? 0.28f : 0.72f)) * width / height, dy = v - 0.74f;
            const bool sun = dx * dx + dy * dy < 0.014f;
            if (v < ridge - 0.16f) second ? put(x, y, 32, 38, 74) : put(x, y, 38, 70, 83);
            else if (v < ridge) second ? put(x, y, 58, 62, 112) : put(x, y, 52, 98, 110);
            else if (sun) put(x, y, 250, 199, 117);
            else second ? put(x, y, 92 + 50 * v, 84 + 40 * v, 168 + 20 * v) : put(x, y, 244 - 60 * v, 156 + 30 * v, 126 + 60 * v);
        }
    }
    return pixels;
}

// "Gün batımı 2" → "gun_batimi_2" (eklenti kimliği için).
std::string identifierOf(const std::string& name) {
    static const std::pair<const char*, char> LETTERS[] = {{"ç", 'c'}, {"Ç", 'c'}, {"ğ", 'g'}, {"Ğ", 'g'}, {"ı", 'i'}, {"İ", 'i'},
                                                           {"ö", 'o'}, {"Ö", 'o'}, {"ş", 's'}, {"Ş", 's'}, {"ü", 'u'}, {"Ü", 'u'}};
    std::string result;
    for (std::size_t i = 0; i < name.size() && result.size() < 32;) {
        const unsigned char c = static_cast<unsigned char>(name[i]);
        if (c < 128) {
            if (std::isalnum(c)) result += static_cast<char>(std::tolower(c));
            else if (!result.empty() && result.back() != '_') result += '_';
            ++i;
            continue;
        }
        for (const auto& [text, letter] : LETTERS) {
            if (name.compare(i, 2, text) == 0) result += letter;
        }
        ++i;
        while (i < name.size() && (static_cast<unsigned char>(name[i]) & 0xC0) == 0x80) ++i;
    }
    while (!result.empty() && result.back() == '_') result.pop_back();
    return result.empty() ? "adsiz" : result;
}

void drawPin(bool connected, Knode::PortType type) {
    const float size = PIN_RADIUS * 2.0f + 2.0f;
    const ImVec2 min = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(size, ImGui::GetTextLineHeight()));
    const ImVec2 center(min.x + size * 0.5f, min.y + ImGui::GetTextLineHeight() * 0.5f);
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    if (connected) drawList->AddCircleFilled(center, PIN_RADIUS, typeColor(type));
    else drawList->AddCircle(center, PIN_RADIUS, typeColor(type), 0, 1.6f);
}

} // namespace

// ------------------------------------------------------------------ GPU kaynakları
struct NodeGraphEditor::Gpu {
    std::unique_ptr<Knode::MaterialCompiler> compiler;
    std::map<std::uint64_t, Knode::GeneratedMaterial> generated;   // kaynak özeti → parametre düzeni
    std::uint64_t lastStructure = 0;
    bool hasStructure = false;

    std::vector<float> hostParameters;
    Kivilcim::Core::Cuda::CudaBuffer<float> parameters;

    Kivilcim::Core::Cuda::CudaBuffer<float> previewPixels;
    std::unique_ptr<CudaDynamicTexture> previewTexture;
    std::unique_ptr<CudaDynamicTexture> imageTexture;              // kullanıcının görselinde

    Kivilcim::Core::Cuda::CudaBuffer<float> thumbPixels;           // düşey şerit: düğüm başına THUMB × THUMB
    std::unique_ptr<CudaDynamicTexture> thumbTexture;
    std::map<int, int> thumbSlots;                                  // düğüm → şerit yuvası
    bool thumbsValid = false;
    std::string runtimeError;

    // Geçiş kipi
    std::unique_ptr<Krender::LiveTransition> live;
    TransitionPlayer player;
    Knode::GeneratedMaterial wantedLayout;                          // istenen kaynağın parametre düzeni
    Knode::GeneratedMaterial activeLayout;                          // çizilen programınki
    bool lastWasTransition = false;
    unsigned int previewFrame = 0;
    std::uint64_t capturedKey = 0;
    bool captured = false;
    unsigned int pageThumbs = 0;                                    // düşey şerit, RGBA8
    std::map<int, int> pageThumbSlots;
    std::size_t nextThumb = 0;
    std::vector<unsigned char> thumbBytes;

    Gpu() = default;
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
    ~Gpu() {
        if (pageThumbs != 0) glDeleteTextures(1, &pageThumbs);
    }
};

NodeGraphEditor::NodeGraphEditor() = default;

NodeGraphEditor::~NodeGraphEditor() {
    release();
}

void NodeGraphEditor::release() {
    gpu.reset();
    previewImage.release();
    if (editor != nullptr) {
        ed::DestroyEditor(editor);
        editor = nullptr;
    }
}

// ------------------------------------------------------------------ dosya
void NodeGraphEditor::newGraph() {
    graph = Knode::NodeGraph();
    graph.name = tr("Yeni materyal");
    graph.context = Knode::GraphContext::IMAGE;
    // Başlangıç: görüntü + renk → karıştır → çıkış. Hemen uygulansa da görüntüyü kapatmaz.
    const Knode::Node output = *graph.outputNode();   // kopya: addNode listeyi büyütünce işaretçi geçersizleşir
    const Knode::Node* added = graph.addNode("girdiRenk", output.x - 560.0f, output.y - 130.0f);
    const int image = added != nullptr ? added->id : -1;
    added = graph.addNode("renk", output.x - 560.0f, output.y + 90.0f);
    const int color = added != nullptr ? added->id : -1;
    added = graph.addNode("karistir", output.x - 270.0f, output.y - 20.0f);
    const int mix = added != nullptr ? added->id : -1;
    if (image >= 0 && color >= 0 && mix >= 0) {
        graph.connect(image, 0, mix, 0);
        graph.connect(color, 0, mix, 1);
        graph.setValue(mix, 2, {0.35f, 0.0f, 0.0f});
        graph.connect(mix, 0, output.id, 0);
    }
    filePath.clear();
    dirty = false;
    linkedLayerId = -1;
    awaitingLayer = false;
    transitionPluginId.clear();
    selectedNode = -1;
    message.clear();
    messageIsError = true;
    undoStack.clear();
    redoStack.clear();
    historyText.clear();
    if (editor != nullptr) {
        ed::DestroyEditor(editor);
        editor = nullptr;
    }
    placedNodes.clear();
    fitCountdown = 2;
}

void NodeGraphEditor::openGraph() {
    const std::string path = FileDialogs::openFile(filePath.empty() ? AppPaths::defaultMaterialsDirectory() : filePath, tr("Materyal grafiği aç"),
                                                   tr("Kıvılcım materyali"), Knode::MaterialFile::EXTENSION);
    if (path.empty()) return;
    Knode::NodeGraph loaded;
    std::vector<std::string> errors;
    if (!Knode::MaterialFile::load(path, loaded, errors)) {
        message = tr("Açılamadı: ") + (errors.empty() ? std::string(tr("bilinmeyen hata")) : errors.front());
        return;
    }
    newGraph();
    graph = std::move(loaded);
    filePath = path;
    message = errors.empty() ? std::string() : std::to_string(errors.size()) + tr(" satır atlandı: ") + errors.front();
}

bool NodeGraphEditor::saveGraph(bool saveAs) {
    std::string path = filePath;
    if (saveAs || path.empty()) {
        const std::string suggestion = AppPaths::defaultMaterialsDirectory() + "/" + FileDialogs::sanitizeFileName(graph.name) +
                                       Knode::MaterialFile::EXTENSION;
        path = FileDialogs::saveFile(filePath.empty() ? suggestion : filePath, tr("Materyal grafiğini kaydet"),
                                     tr("Kıvılcım materyali"), Knode::MaterialFile::EXTENSION);
        if (path.empty()) return false;
    }
    std::string error;
    if (!Knode::MaterialFile::save(graph, path, error)) {
        message = tr("Kaydedilemedi: ") + error;
        return false;
    }
    filePath = path;
    dirty = false;
    message = tr("Kaydedildi");
    return true;
}

// ------------------------------------------------------------------ geçiş grafikleri
void NodeGraphEditor::loadTemplates() {
    if (templatesLoaded) return;
    templatesLoaded = true;
    std::error_code code;
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(Kcore::Resources::path("gecis_grafikleri"), code)) {
        if (entry.path().extension() == Knode::MaterialFile::EXTENSION) files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());   // dosya adları sıra numarasıyla başlar
    for (const std::filesystem::path& path : files) {
        std::ifstream file(path, std::ios::binary);
        std::ostringstream text;
        text << file.rdbuf();
        Knode::NodeGraph loaded;
        std::vector<std::string> errors;
        if (Knode::MaterialFile::read(text.str(), loaded, errors)) templates.push_back({loaded.name, text.str(), FileDialogs::toUtf8(path.stem())});
    }
}

void NodeGraphEditor::newTransition() {
    newGraph();
    graph = Knode::TransitionGenerator::starter();
    graph.name = tr("Yeni geçiş");
    transitionPlaying = true;
    transitionClock = 0.0f;
}

void NodeGraphEditor::openTransition(const std::string& pluginId) {
    const std::optional<Kplugin::PluginInfo> plugin = Kplugin::PluginRegistry::find(pluginId);
    Knode::NodeGraph loaded;
    std::vector<std::string> errors;
    const std::string path = plugin ? FileDialogs::toUtf8(plugin->file(Knode::TransitionCodegen::GRAPH_FILE)) : std::string();
    if (path.empty() || !Knode::MaterialFile::load(path, loaded, errors)) {
        newTransition();
        message = tr("Geçişin düğümleri okunamadı; yeni geçiş açıldı.");
        return;
    }
    newTransition();
    graph = std::move(loaded);
    transitionPluginId = pluginId;
}

void NodeGraphEditor::openWish(const Kdata::NodeGraphContext::TransitionWish& wish) {
    loadTemplates();
    Knode::NodeGraph next;
    std::vector<std::string> errors;
    const auto ready = std::find_if(templates.begin(), templates.end(), [&](const Template& item) {
        return !wish.ready.empty() && item.file.ends_with("_" + wish.ready);
    });
    if (ready != templates.end() && Knode::MaterialFile::read(ready->text, next, errors)) {
        next.name = tr(ready->name);
    } else {
        std::random_device random;
        next = Knode::TransitionGenerator::random(random());
        next.name = tr("Rastgele geçiş");
    }
    next.duration = std::clamp(next.duration / std::max(wish.speed, 0.1f), 0.2f, 5.0f);
    if (unsigned code = 0; std::sscanf(wish.color.c_str(), "#%06x", &code) == 1) {
        const float red = ((code >> 16) & 255) / 255.0f, green = ((code >> 8) & 255) / 255.0f, blue = (code & 255) / 255.0f;
        float hue = 0.0f, saturation = 0.0f, value = 0.0f;
        ImGui::ColorConvertRGBtoHSV(red, green, blue, hue, saturation, value);
        std::vector<int> colors, hues;
        for (const Knode::Node& node : next.nodes()) {
            if (node.type == "renk") colors.push_back(node.id);
            else if (node.type == "hsvRenk") hues.push_back(node.id);
        }
        const auto set = [&](int id, const char* input, Knode::NodeValue amount) { next.setValue(id, next.find(id)->definition()->inputIndex(input), amount); };
        for (const int id : colors) set(id, "renk", {red, green, blue});
        for (const int id : hues) {
            set(id, "ton", {hue});
            set(id, "doygunluk", {saturation});
        }
    }
    newTransition();
    graph = std::move(next);
}

void NodeGraphEditor::applyTransitionGraph(Knode::NodeGraph next) {
    std::vector<std::string> history = std::move(undoStack);
    history.push_back(Knode::MaterialFile::write(graph));
    if (history.size() > MAX_UNDO) history.erase(history.begin());
    newTransition();
    graph = std::move(next);
    undoStack = std::move(history);
}

// Paket geçici klasöre yazılır, eklenti gibi denetlenip kurulur. Var olan geçiş yerinde güncellenir.
bool NodeGraphEditor::saveTransition() {
    namespace fs = std::filesystem;
    messageIsError = true;
    std::string id = transitionPluginId;
    if (id.empty()) {
        std::random_device random;
        char suffix[8];
        std::snprintf(suffix, sizeof(suffix), "_%04x", static_cast<unsigned>(random() & 0xFFFFu));
        id = USER_TRANSITION_PREFIX + identifierOf(graph.name) + suffix;
    }
    using Codegen = Knode::TransitionCodegen;
    const Codegen::Package package = Codegen::package(graph, id, {});
    std::error_code code;
    const fs::path folder = fs::temp_directory_path(code) / ("sirca_" + id);
    const std::pair<const char*, const std::string*> files[] = {
        {Kplugin::MANIFEST_FILE, &package.manifest}, {Codegen::KERNEL_FILE, &package.kernel}, {Codegen::GRAPH_FILE, &package.graph}};
    bool written = true;
    for (const auto& [name, text] : files) {
        fs::create_directories((folder / name).parent_path(), code);
        std::ofstream file(folder / name, std::ios::binary | std::ios::trunc);
        file.write(text->data(), static_cast<std::streamsize>(text->size()));
        written = written && static_cast<bool>(file);
    }
    Kplugin::InstallResult result;
    if (!written) result.message = tr("geçici klasöre yazılamadı");
    else result = Kplugin::PluginInstaller::installFrom(folder);
    for (const auto& [name, text] : files) fs::remove(folder / name, code);   // yalnızca az önce yazılanlar
    fs::remove((folder / Codegen::KERNEL_FILE).parent_path(), code);
    fs::remove(folder, code);

    std::string error;
    if (result.ok && result.restartNeeded && !Krender::TransitionRegistry::reload(id, error)) {
        result.ok = false;
        result.message = error;
    }
    if (!result.ok) {
        message = tr("Kaydedilemedi: ") + tr(result.message);
        return false;
    }
    transitionPluginId = id;
    dirty = false;
    messageIsError = false;
    message = tr("Geçiş kaydedildi. Sayfa şeridinde iki sayfanın arasındaki düğmeden seçebilirsiniz.");
    return true;
}

// ------------------------------------------------------------------ geri alma
void NodeGraphEditor::trackHistory() {
    // Sürükleme / yazma sürerken beklenir: bütün hareket tek adım olur.
    if (ImGui::IsAnyItemActive() || ImGui::IsMouseDown(ImGuiMouseButton_Left)) return;
    std::string text = Knode::MaterialFile::write(graph);
    if (text == historyText) return;
    if (!historyText.empty() && dirty) {
        undoStack.push_back(std::move(historyText));
        if (undoStack.size() > MAX_UNDO) undoStack.erase(undoStack.begin());
        redoStack.clear();
    }
    historyText = std::move(text);
}

void NodeGraphEditor::stepHistory(bool forward) {
    std::vector<std::string>& source = forward ? redoStack : undoStack;
    std::vector<std::string>& target = forward ? undoStack : redoStack;
    if (source.empty()) return;
    Knode::NodeGraph restored;
    std::vector<std::string> errors;
    const std::string text = std::move(source.back());
    source.pop_back();
    if (!Knode::MaterialFile::read(text, restored, errors)) return;
    target.push_back(Knode::MaterialFile::write(graph));
    graph = std::move(restored);
    historyText = Knode::MaterialFile::write(graph);
    placedNodes.clear();        // konumlar grafikten yeniden verilir
    if (graph.find(selectedNode) == nullptr) selectedNode = -1;
    dirty = true;
}

// Bağlı katmanda duran grafik kayıtlı sayılır (proje dosyasına yazılır).
bool NodeGraphEditor::hasUnsavedChanges(const Kdata::WorkspaceStateData& state) const {
    if (!dirty) return false;
    for (const Kdata::Layer& layer : state.layers.layers) {
        if (layer.id == linkedLayerId && layer.type == Kdata::LayerType::MATERIAL) {
            return layer.material.graphText != Knode::MaterialFile::write(graph);
        }
    }
    return true;
}

void NodeGraphEditor::requestAction(PendingAction action, Kdata::WorkspaceStateData& state) {
    if (hasUnsavedChanges(state)) {
        pendingAction = action;
        ImGui::OpenPopup(tr("Kaydedilmemiş değişiklikler##NodeGraph"));
        return;
    }
    performAction(action, state);
}

void NodeGraphEditor::performAction(PendingAction action, Kdata::WorkspaceStateData& state) {
    switch (action) {
        case PendingAction::NEW:
            if (transitionMode()) newTransition();
            else newGraph();
            break;
        case PendingAction::OPEN:  openGraph(); break;
        case PendingAction::MATERIAL:   newGraph(); break;
        case PendingAction::TRANSITION:
            if (requestedWish) openWish(*requestedWish);
            else if (requestedPluginId.empty()) newTransition();
            else openTransition(requestedPluginId);
            break;
        case PendingAction::LAYER: openLayerGraph(state, pendingLayerId); break;
        case PendingAction::CLOSE:
            isOpen = false;
            state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
            break;
        default: break;
    }
}

// ------------------------------------------------------------------ derleme ve önizleme
void NodeGraphEditor::updateMaterial(float deltaTime) {
    if (!gpu) gpu = std::make_unique<Gpu>();
    Gpu& g = *gpu;
    if (!g.compiler) g.compiler = std::make_unique<Knode::MaterialCompiler>();
    if (animate) time += deltaTime;

    // Yapı değiştiyse yeniden üret ve derleme iste (değerler derleme gerektirmez).
    const std::uint64_t structure = graph.structureHash();
    if (!g.hasStructure || structure != g.lastStructure) {
        g.hasStructure = true;
        g.lastStructure = structure;
        Knode::GeneratedMaterial material = Knode::MaterialCodegen::generate(graph);
        const std::uint64_t hash = material.sourceHash;
        g.generated[hash] = std::move(material);
        g.compiler->request(g.generated[hash]);
        g.thumbsValid = false;
    }
    g.compiler->update();

    const Knode::MaterialProgram* program = g.compiler->program();
    const auto active = g.generated.find(g.compiler->activeSourceHash());
    if (program == nullptr || active == g.generated.end()) return;
    while (g.generated.size() > 32) {
        auto oldest = g.generated.begin();
        if (oldest == active) ++oldest;
        if (oldest == g.generated.end()) break;
        g.generated.erase(oldest);
    }

    // Parametreler: etkin programın düzeniyle (derleme sürerken eski düzen).
    Knode::MaterialCodegen::fillParameters(graph, active->second, g.hostParameters);
    if (g.hostParameters.empty()) g.hostParameters.push_back(0.0f);
    if (g.parameters.size() < g.hostParameters.size()) g.parameters.resizeDiscard(g.hostParameters.size());
    g.parameters.copyFromHost(g.hostParameters.data(), g.hostParameters.size());

    std::string error;
    // Büyük önizleme
    if (!g.previewTexture) {
        g.previewTexture = std::make_unique<CudaDynamicTexture>(PREVIEW_SIZE, PREVIEW_SIZE);
        g.previewPixels.resizeDiscard(static_cast<std::size_t>(PREVIEW_SIZE) * PREVIEW_SIZE * 4);
    }
    // previewShape 0: kullanıcının görseli; 1-3: küre, küp, düzlem.
    bool previewOk = false;
    if (previewShape == 0 && !previewImage.empty()) {
        previewOk = previewImage.render(*program, g.hostParameters, time, g.imageTexture, error);
    } else {
        previewOk = program->preview(g.previewPixels.data(), PREVIEW_SIZE, PREVIEW_SIZE, g.parameters.data(), time, -1,
                                     static_cast<Knode::PreviewShape>(std::max(0, previewShape - 1)), time * 0.45f, nullptr, error);
        if (previewOk) g.previewTexture->updateFromDeviceData(g.previewPixels.data(), 4, 1.0f);
    }

    // Düğüm önizlemeleri: her düğümün ilk çıkışı, düşey şeritte kendi yuvasına.
    if (!g.thumbTexture) {
        g.thumbTexture = std::make_unique<CudaDynamicTexture>(THUMB_SIZE, THUMB_SIZE * MAX_THUMBS);
        g.thumbPixels.resizeDiscard(static_cast<std::size_t>(THUMB_SIZE) * THUMB_SIZE * MAX_THUMBS * 4);
    }
    g.thumbSlots.clear();
    bool thumbsOk = previewOk;
    const std::size_t slotFloats = static_cast<std::size_t>(THUMB_SIZE) * THUMB_SIZE * 4;
    for (const Knode::Node& node : graph.nodes()) {
        const Knode::NodeDefinition* definition = node.definition();
        if (definition == nullptr || definition->outputs.empty()) continue;
        if (static_cast<int>(g.thumbSlots.size()) >= MAX_THUMBS) break;
        // Derleme sürerken yeni düğümün probu eski programda yoktur: önizlemesi derlenince görünür.
        if (!g.compiler->isCurrent() && active->second.source.find(" n" + std::to_string(node.id) + "_0;") == std::string::npos) continue;
        const int slot = static_cast<int>(g.thumbSlots.size());
        thumbsOk = thumbsOk && program->preview(g.thumbPixels.data() + slotFloats * slot, THUMB_SIZE, THUMB_SIZE, g.parameters.data(), time,
                                                Knode::MaterialCodegen::probeId(node.id, 0), Knode::PreviewShape::SPHERE, time * 0.45f,
                                                nullptr, error);
        g.thumbSlots[node.id] = slot;
    }
    if (thumbsOk && !g.thumbSlots.empty()) g.thumbTexture->updateFromDeviceData(g.thumbPixels.data(), 4, 1.0f);
    g.thumbsValid = thumbsOk;
    g.runtimeError = error;
}

// Önizlemenin iki sayfası: etkin sayfa ve öncesi (ilk sayfada sonrası); tek sayfada ikincisi örnek manzara.
void NodeGraphEditor::captureTransitionPages(const Kdata::WorkspaceStateData& state) {
    Gpu& g = *gpu;
    const Kdata::PagesData& pages = state.pages;
    const int active = pages.valid(pages.activeIndex) ? pages.activeIndex : -1;
    const int from = active > 0 ? active - 1 : active;
    const int to = active > 0 ? active : (active == 0 && pages.valid(1) ? 1 : -2);
    const auto texture = [&](int index) {
        // Sayfa listesi boşsa (tek görsel) belgenin kendisi.
        if (index < 0) return active < 0 && index == from ? state.project.proxyID : 0u;
        return index == active && state.project.proxyID != 0 ? state.project.proxyID : pages.pages[index].thumbnail;
    };
    const std::uint64_t key = (static_cast<std::uint64_t>(texture(from)) << 32) | texture(to);
    if (g.captured && g.capturedKey == key) return;
    const auto capture = [&](TransitionPlayer::Slot slot, int index, bool second) {
        if (const unsigned int id = texture(index); id != 0) {
            const float width = index >= 0 ? static_cast<float>(pages.pages[index].width) : 0.0f;    // 0: dokunun boyutu
            const float height = index >= 0 ? static_cast<float>(pages.pages[index].height) : 0.0f;
            if (g.player.capture(slot, id, width, height, index == active ? &state.crop : nullptr)) return true;
        }
        constexpr int WIDTH = 960, HEIGHT = 540;
        return g.player.captureImage(slot, samplePage(WIDTH, HEIGHT, second).data(), WIDTH, HEIGHT);
    };
    const bool first = capture(TransitionPlayer::Slot::FROM, from, false);
    g.captured = capture(TransitionPlayer::Slot::TO, to, true) && first;
    g.capturedKey = key;
}

void NodeGraphEditor::updateTransition(const Kdata::WorkspaceStateData& state, float deltaTime) {
    Gpu& g = *gpu;
    if (!g.live) g.live = std::make_unique<Krender::LiveTransition>();
    captureTransitionPages(state);

    const std::uint64_t structure = graph.structureHash();
    if (!g.hasStructure || structure != g.lastStructure) {
        g.hasStructure = true;
        g.lastStructure = structure;
        g.wantedLayout = Knode::TransitionCodegen::preview(graph);
        g.live->request(g.wantedLayout.source, Knode::TransitionCodegen::ENTRY);
        if (g.live->isCurrent()) g.activeLayout = g.wantedLayout;
    }
    if (g.live->update()) g.activeLayout = g.wantedLayout;

    if (transitionPlaying) {
        transitionClock += deltaTime;
        const float duration = std::max(graph.duration, 0.05f);
        if (transitionClock > duration + TRANSITION_PAUSE) transitionClock = 0.0f;
        transitionProgress = std::min(transitionClock / duration, 1.0f);
    }

    g.previewFrame = 0;
    g.runtimeError.clear();
    if (!g.captured || !g.live->ready()) return;
    Knode::MaterialCodegen::fillParameters(graph, g.activeLayout, g.hostParameters);
    if (!g.live->setParameters(g.hostParameters)) return;
    Kdata::PageTransition settings;
    settings.duration = graph.duration;
    settings.direction = transitionDirection;
    g.previewFrame = g.player.render(g.live->definition(), settings, transitionProgress, 640, 360);
    if (g.previewFrame == 0) g.runtimeError = tr("Geçiş çizilemedi.");

    // Düğüm önizlemeleri: her karede birkaçı sırayla.
    if (g.pageThumbs == 0) {
        glGenTextures(1, &g.pageThumbs);
        glBindTexture(GL_TEXTURE_2D, g.pageThumbs);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, PAGE_THUMB_WIDTH, PAGE_THUMB_HEIGHT * MAX_THUMBS, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glBindTexture(GL_TEXTURE_2D, 0);
    }
    std::vector<int> shown;
    for (const Knode::Node& node : graph.nodes()) {
        const Knode::NodeDefinition* definition = node.definition();
        if (definition == nullptr || definition->outputs.empty() || static_cast<int>(shown.size()) >= MAX_THUMBS) continue;
        if (!g.live->isCurrent() && g.activeLayout.source.find(" n" + std::to_string(node.id) + "_0;") == std::string::npos) continue;
        shown.push_back(node.id);
    }
    std::erase_if(g.pageThumbSlots, [&](const auto& slot) { return std::find(shown.begin(), shown.end(), slot.first) == shown.end(); });
    glBindTexture(GL_TEXTURE_2D, g.pageThumbs);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    for (int i = 0; i < THUMBS_PER_FRAME && i < static_cast<int>(shown.size()); ++i) {
        const int id = shown[g.nextThumb++ % shown.size()];
        int slot = 0;
        if (const auto found = g.pageThumbSlots.find(id); found != g.pageThumbSlots.end()) slot = found->second;
        else while (std::any_of(g.pageThumbSlots.begin(), g.pageThumbSlots.end(), [&](const auto& used) { return used.second == slot; })) ++slot;
        if (!g.player.renderPixels(g.live->definition(Knode::MaterialCodegen::probeId(id, 0)), settings, transitionProgress,
                                   PAGE_THUMB_WIDTH, PAGE_THUMB_HEIGHT, g.thumbBytes)) break;
        for (std::size_t p = 3; p < g.thumbBytes.size(); p += 4) g.thumbBytes[p] = 255;
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, slot * PAGE_THUMB_HEIGHT, PAGE_THUMB_WIDTH, PAGE_THUMB_HEIGHT, GL_RGBA, GL_UNSIGNED_BYTE,
                        g.thumbBytes.data());
        g.pageThumbSlots[id] = slot;
    }
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glBindTexture(GL_TEXTURE_2D, 0);
}

// ------------------------------------------------------------------ pencere
void NodeGraphEditor::render(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline, ImGuiID viewportId) {
    if (state.editors.activeEditor != Kdata::ExclusiveEditor::NODE_GRAPH) {
        isOpen = false;
        return;
    }
    if (!isOpen) {
        isOpen = true;
        if (graph.nodes().size() <= 1 && filePath.empty()) newGraph();
        if (gpu) gpu->captured = false;   // sayfalar bu arada değişmiş olabilir
        // Materyal katmanı varsa birleşimde materyalin kendisi de görünür: yalnızca arka plan alınır.
        const bool hasMaterial = std::any_of(state.layers.layers.begin(), state.layers.layers.end(), [](const Kdata::Layer& layer) {
            return layer.type == Kdata::LayerType::MATERIAL;
        });
        if (!previewImage.capture(pipeline, IMAGE_PREVIEW_SIDE, hasMaterial)) previewImage.release();
    }
    if (awaitingLayer && !state.editors.nodeGraphCtx.createLayerRequested) {
        // Yeni katman: editör ona bağlanır, sonraki değişiklikler aynı katmana gider.
        awaitingLayer = false;
        linkedLayerId = std::exchange(state.editors.nodeGraphCtx.createdLayerId, -1);
        message = std::exchange(state.editors.nodeGraphCtx.createLayerError, {});
    }
    if (!gpu) gpu = std::make_unique<Gpu>();
    if (gpu->lastWasTransition != transitionMode()) {
        gpu->lastWasTransition = transitionMode();
        gpu->hasStructure = false;
    }
    if (transitionMode()) updateTransition(state, ImGui::GetIO().DeltaTime);
    else updateMaterial(ImGui::GetIO().DeltaTime);

    const ThemePalette& palette = SircaTheme::palette();
    bool windowOpen = true;
    Kui::DialogFrame::placeEditor(viewportId, ImVec2(1320.0f, 800.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, palette.workspaceBottom);
    const std::string title = (transitionMode() ? tr("Geçiş düğümleri · ") : tr("Materyal düğümleri · ")) + graph.name + (hasUnsavedChanges(state) ? " *" : "") +
                              "###NodeGraphEditor";
    const bool visible = ImGui::Begin(title.c_str(), &windowOpen,
                                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking |
                                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();

    if (state.editors.nodeGraphCtx.editingMaterialLayerId >= 0) {
        // Katmanın grafiği düzenlenecek (Katmanlar paneli / Özellikler); kaydedilmemiş değişiklik varsa sorulur.
        pendingLayerId = state.editors.nodeGraphCtx.editingMaterialLayerId;
        state.editors.nodeGraphCtx.editingMaterialLayerId = -1;
        if (pendingLayerId != linkedLayerId) requestAction(PendingAction::LAYER, state);
    }

    if (const auto request = std::exchange(state.editors.nodeGraphCtx.request, Kdata::NodeGraphContext::Request::NONE);
        request == Kdata::NodeGraphContext::Request::TRANSITION) {
        requestedPluginId = std::exchange(state.editors.nodeGraphCtx.transitionPluginId, {});
        requestedWish = std::exchange(state.editors.nodeGraphCtx.transitionWish, std::nullopt);
        // Zaten açık olan geçişe dönülüyorsa kaldığı yerden sürer.
        if (requestedWish || !transitionMode() || requestedPluginId != transitionPluginId) requestAction(PendingAction::TRANSITION, state);
    } else if (request == Kdata::NodeGraphContext::Request::MATERIAL && transitionMode()) {
        requestAction(PendingAction::MATERIAL, state);
    }

    if (visible) {
        renderHeader(state);

        const float spacing = ImGui::GetStyle().ItemSpacing.y;
        const float statusHeight = ImGui::GetFrameHeight() + 2.0f * spacing + 8.0f;
        const float bodyHeight = std::max(100.0f, ImGui::GetContentRegionAvail().y - statusHeight - (transitionMode() ? TEMPLATE_STRIP_HEIGHT + spacing : 0.0f));

        ImGui::PushStyleColor(ImGuiCol_ChildBg, palette.dockPanelBg);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 8.0f));
        ImGui::BeginChild("NodeLibrary", ImVec2(LIBRARY_WIDTH, bodyHeight), ImGuiChildFlags_AlwaysUseWindowPadding);
        renderLibrary();
        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();

        ImGui::SameLine(0.0f, 0.0f);
        const float canvasWidth = std::max(200.0f, ImGui::GetContentRegionAvail().x - SIDE_PANEL_WIDTH);
        ImGui::BeginChild("NodeCanvas", ImVec2(canvasWidth, bodyHeight), ImGuiChildFlags_None,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        renderCanvas();
        ImGui::EndChild();

        ImGui::SameLine(0.0f, 0.0f);
        ImGui::PushStyleColor(ImGuiCol_ChildBg, palette.dockPanelBg);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 10.0f));
        ImGui::BeginChild("NodeSidePanel", ImVec2(0.0f, bodyHeight), ImGuiChildFlags_AlwaysUseWindowPadding);
        renderSidePanel();
        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();

        if (transitionMode()) renderTemplates();
        renderStatus();
        trackHistory();

        // Pencere kısayolları
        if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !ImGui::GetIO().WantTextInput) {
            if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z)) stepHistory(false);
            if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y) ||
                ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z)) stepHistory(true);
            if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S)) saveGraph(false);
            if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_S)) saveGraph(true);
            if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_O)) requestAction(PendingAction::OPEN, state);
        }
    }
    if (!windowOpen) requestAction(PendingAction::CLOSE, state);
    renderUnsavedPopup(state);
    ImGui::End();
}

void NodeGraphEditor::renderHeader(Kdata::WorkspaceStateData& state) {
    const ThemePalette& palette = SircaTheme::palette();
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(6.0f, 6.0f));
    ImGui::SetCursorPos(ImVec2(10.0f, ImGui::GetCursorPosY() + 6.0f));
    if (ToolboxUI::toolButton("##NodeNew", Icon::Add, 16.0f, false, transitionMode() ? tr("Yeni geçiş") : tr("Yeni materyal"))) requestAction(PendingAction::NEW, state);
    ImGui::SameLine();
    if (ToolboxUI::toolButton("##NodeOpen", Icon::Open, 16.0f, false, tr("Aç (Ctrl+O)"))) requestAction(PendingAction::OPEN, state);
    ImGui::SameLine();
    if (ToolboxUI::toolButton("##NodeSave", Icon::Save, 16.0f, false, tr("Kaydet (Ctrl+S)"))) saveGraph(false);
    ImGui::SameLine();
    if (ToolboxUI::toolButton("##NodeSaveAs", Icon::Oversave, 16.0f, false, tr("Farklı kaydet (Ctrl+Shift+S)"))) saveGraph(true);
    ImGui::SameLine(0.0f, 16.0f);
    ImGui::BeginDisabled(undoStack.empty());
    if (ToolboxUI::toolButton("##NodeUndo", Icon::Undo, 16.0f, false, tr("Geri al (Ctrl+Z)"))) stepHistory(false);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(redoStack.empty());
    if (ToolboxUI::toolButton("##NodeRedo", Icon::Redo, 16.0f, false, tr("Yinele (Ctrl+Y)"))) stepHistory(true);
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 16.0f);

    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    const std::string file = filePath.empty() ? std::string(linkedLayerId >= 0 ? tr("katmanda") : !transitionPluginId.empty() ? tr("geçiş listesinde") : tr("kaydedilmedi"))
                                              : FileDialogs::toUtf8(FileDialogs::fromUtf8(filePath).filename());
    ImGui::TextUnformatted(file.c_str());
    ImGui::PopStyleColor();
    ImGui::SameLine(0.0f, 16.0f);
    if (transitionMode()) {
        if (DialogFrame::accentButton(transitionPluginId.empty() ? tr("Geçiş olarak kaydet") : tr("Geçişi güncelle"), ImVec2(0.0f, 0.0f))) saveTransition();
        ImGui::SetItemTooltip(tr("Geçiş, sunumdaki geçiş listesine eklenir; eklenti olarak paylaşılabilir."));
    } else {
        renderLayerButton(state);
    }

    // Sağda derleme durumu
    const Knode::MaterialCompiler* compiler = gpu && !transitionMode() ? gpu->compiler.get() : nullptr;
    std::string status = tr("Hazırlanıyor");
    std::string detail;
    ImVec4 color = palette.textMuted;
    if (compiler != nullptr) {
        char text[64];
        switch (compiler->status()) {
            case Knode::MaterialCompiler::Status::COMPILING: status = tr("Hazırlanıyor…"); color = palette.accent; break;
            case Knode::MaterialCompiler::Status::READY:
                std::snprintf(text, sizeof(text), "%.0f ms · sm_%d", compiler->lastCompileMilliseconds(), compiler->architecture());
                detail = text;
                status = tr("Hazır");
                color = ImVec4(0.36f, 0.78f, 0.52f, 1.0f);
                break;
            case Knode::MaterialCompiler::Status::FAILED: status = tr("Hata"); color = palette.danger; break;
            default: break;
        }
    }
    if (transitionMode() && gpu && gpu->live) {
        const Krender::LiveTransition& live = *gpu->live;
        if (live.compiling()) status = tr("Hazırlanıyor…"), color = palette.accent;
        else if (!live.errorText().empty()) status = tr("Hata"), color = palette.danger, detail = live.errorText();
        else if (live.isCurrent()) status = tr("Hazır"), color = ImVec4(0.36f, 0.78f, 0.52f, 1.0f);
    }
    const float width = ImGui::CalcTextSize(status.c_str()).x;
    ImGui::SameLine(ImGui::GetWindowWidth() - width - 18.0f);
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextUnformatted(status.c_str());
    ImGui::PopStyleColor();
    if (compiler != nullptr && !compiler->log().empty()) detail += (detail.empty() ? "" : "\n") + compiler->log();
    if (!detail.empty()) ImGui::SetItemTooltip("%s", detail.c_str());
    ImGui::PopStyleVar();
    ImGui::Separator();
}

void NodeGraphEditor::renderLibrary() {
    const ThemePalette& palette = SircaTheme::palette();
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::InputTextWithHint("##LibrarySearch", tr("Düğüm ara"), librarySearch, sizeof(librarySearch));
    ImGui::Dummy(ImVec2(0.0f, 2.0f));

    for (const Knode::NodeCategory category : CATEGORIES) {
        bool headerShown = false;
        for (const Knode::NodeDefinition& definition : Knode::NodeCatalog::all()) {
            if (definition.category != category || !offered(definition, graph.context)) continue;
            if (!matches(definition.name(language()), librarySearch) && !matches(definition.id, librarySearch)) continue;
            if (!headerShown) {
                headerShown = true;
                ImGui::Dummy(ImVec2(0.0f, 4.0f));
                ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
                ImGui::TextUnformatted(Knode::NodeCatalog::categoryName(category, language()));
                ImGui::PopStyleColor();
            }
            ImGui::PushID(definition.id);
            const ImVec2 dot = ImGui::GetCursorScreenPos();
            ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(dot.x + 5.0f, dot.y + ImGui::GetTextLineHeight() * 0.5f + 2.0f), 3.0f,
                                                        categoryColor(category));
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 14.0f);
            if (ImGui::Selectable(definition.name(language()))) pendingAddType = definition.id;
            ImGui::SetItemTooltip("%s", definition.doc(language()));
            ImGui::PopID();
        }
    }
}

bool NodeGraphEditor::addNodeMenu(const char* filter, ImVec2 canvasPosition) {
    bool added = false;
    for (const Knode::NodeCategory category : CATEGORIES) {
        const bool searching = filter != nullptr && filter[0] != '\0';
        bool open = searching;
        if (!searching) open = ImGui::BeginMenu(Knode::NodeCatalog::categoryName(category, language()));
        if (!open) continue;
        for (const Knode::NodeDefinition& definition : Knode::NodeCatalog::all()) {
            if (definition.category != category || !offered(definition, graph.context)) continue;
            if (searching && !matches(definition.name(language()), filter) && !matches(definition.id, filter)) continue;
            if (ImGui::MenuItem(definition.name(language()))) {
                if (Knode::Node* node = graph.addNode(definition.id, canvasPosition.x, canvasPosition.y)) {
                    selectedNode = node->id;
                    dirty = true;
                    added = true;
                }
            }
            ImGui::SetItemTooltip("%s", definition.doc(language()));
        }
        if (!searching) ImGui::EndMenu();
    }
    return added;
}

void NodeGraphEditor::renderCanvas() {
    const ThemePalette& palette = SircaTheme::palette();
    // Yeni / açılan grafik tuvali sıfırlar (aynı karede başlıktan gelebilir).
    if (editor == nullptr) {
        ed::Config config;
        config.SettingsName = nullptr;   // düğüm konumları .kvlcm-materyal'de
        editor = ed::CreateEditor(&config);
        placedNodes.clear();
        fitCountdown = 2;
    }
    ed::SetCurrentEditor(editor);

    ed::PushStyleColor(ed::StyleColor_Bg, palette.canvasBg);
    ed::PushStyleColor(ed::StyleColor_Grid, palette.canvasGrid);
    ed::PushStyleColor(ed::StyleColor_NodeBg, palette.toolboxBg);
    ed::PushStyleColor(ed::StyleColor_NodeBorder, palette.toolboxBorder);
    ed::PushStyleColor(ed::StyleColor_HovNodeBorder, palette.borderStrong);
    ed::PushStyleColor(ed::StyleColor_SelNodeBorder, palette.accent);
    ed::PushStyleColor(ed::StyleColor_PinRect, SircaTheme::withAlpha(palette.accent, 0.35f));
    ed::PushStyleColor(ed::StyleColor_PinRectBorder, SircaTheme::withAlpha(palette.accent, 0.55f));
    ed::PushStyleVar(ed::StyleVar_NodeRounding, 8.0f);
    ed::PushStyleVar(ed::StyleVar_NodePadding, ImVec4(10.0f, 8.0f, 10.0f, 8.0f));
    ed::PushStyleVar(ed::StyleVar_LinkStrength, 120.0f);

    const ImVec2 canvasMin = ImGui::GetCursorScreenPos();
    const ImVec2 canvasSize = ImGui::GetContentRegionAvail();
    ed::Begin("MateryalTuvali", ImVec2(0.0f, 0.0f));

    // Kütüphaneden seçilen düğüm: görünümün ortasına.
    if (!pendingAddType.empty()) {
        const ImVec2 center = ed::ScreenToCanvas(ImVec2(canvasMin.x + canvasSize.x * 0.5f, canvasMin.y + canvasSize.y * 0.5f));
        // Art arda eklenenler üst üste binmesin: hafif kaydırılır.
        const float cascade = static_cast<float>(libraryAdds % 6) * 28.0f;
        if (Knode::Node* node = graph.addNode(pendingAddType, center.x - 70.0f + cascade, center.y - 40.0f + cascade)) {
            selectedNode = node->id;
            dirty = true;
            ++libraryAdds;
        }
        pendingAddType.clear();
    }

    std::vector<int> rendered;
    for (const Knode::Node& node : graph.nodes()) {
        if (placedNodes.insert(node.id).second) ed::SetNodePosition(ed::NodeId(node.id), ImVec2(node.x, node.y));
        renderNode(node);
        rendered.push_back(node.id);
    }
    for (const Knode::NodeLink& link : graph.links()) {
        const Knode::Node* from = graph.find(link.fromNode);
        const Knode::PortType type = from->definition()->outputs[link.fromPort].type;
        ed::Link(linkId(link), pinId(link.fromNode, true, link.fromPort), pinId(link.toNode, false, link.toPort),
                 ImGui::ColorConvertU32ToFloat4(typeColor(type)), 2.0f);
    }

    // Yeni bağlantı: türü ve döngüyü grafiğin bir kopyasında dene.
    if (ed::BeginCreate(palette.accent, 2.0f)) {
        ed::PinId start, end;
        if (ed::QueryNewLink(&start, &end) && start && end) {
            int startNode, endNode, startPort, endPort;
            bool startOutput, endOutput;
            decodePin(start, startNode, startOutput, startPort);
            decodePin(end, endNode, endOutput, endPort);
            if (!startOutput) {
                std::swap(startNode, endNode);
                std::swap(startPort, endPort);
                std::swap(startOutput, endOutput);
            }
            std::string error;
            Knode::NodeGraph test = graph;
            bool valid = startOutput && !endOutput;
            if (!valid) error = startOutput ? tr("İki çıkış birbirine bağlanamaz.") : tr("İki giriş birbirine bağlanamaz.");
            else valid = test.connect(startNode, startPort, endNode, endPort, &error);
            if (!valid) {
                ed::Suspend();
                ImGui::SetTooltip("%s", tr(error).c_str());
                ed::Resume();
                ed::RejectNewItem(palette.danger, 2.0f);
            } else if (ed::AcceptNewItem(ImVec4(0.36f, 0.78f, 0.52f, 1.0f), 2.5f)) {
                graph.connect(startNode, startPort, endNode, endPort);
                dirty = true;
            }
        }
        ed::EndCreate();
    }

    // Silme: çıkış düğümü silinmez.
    if (ed::BeginDelete()) {
        ed::LinkId deletedLink;
        while (ed::QueryDeletedLink(&deletedLink)) {
            if (ed::AcceptDeletedItem()) {
                int toNode, toPort;
                decodeLink(deletedLink, toNode, toPort);
                if (graph.disconnect(toNode, toPort)) dirty = true;
            }
        }
        ed::NodeId deletedNode;
        while (ed::QueryDeletedNode(&deletedNode)) {
            const Knode::Node* node = graph.find(static_cast<int>(deletedNode.Get()));
            if (node != nullptr && node->type == Knode::OUTPUT_NODE) {
                ed::RejectDeletedItem();
            } else if (ed::AcceptDeletedItem()) {
                const int id = static_cast<int>(deletedNode.Get());
                if (graph.removeNode(id)) dirty = true;
                placedNodes.erase(id);
                if (selectedNode == id) selectedNode = -1;
            }
        }
        ed::EndDelete();
    }

    // Sağ tık: düğüm ekleme menüsü (arama kutulu). Tuvalin içinde fare konumu zaten
    // tuval koordinatındadır (Suspend'den önce okunur).
    const ImVec2 mouseCanvas = ImGui::GetMousePos();
    ed::Suspend();
    if (ed::ShowBackgroundContextMenu()) {
        popupCanvasPosition = mouseCanvas;
        popupSearch[0] = '\0';
        ImGui::OpenPopup("NodeAddMenu");
    }
    if (ImGui::BeginPopup("NodeAddMenu")) {
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(200.0f);
        ImGui::InputTextWithHint("##PopupSearch", tr("Düğüm ara"), popupSearch, sizeof(popupSearch));
        ImGui::Separator();
        if (addNodeMenu(popupSearch, popupCanvasPosition)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    ed::Resume();

    // Seçim
    if (ed::HasSelectionChanged()) {
        ed::NodeId selected[1];
        selectedNode = ed::GetSelectedNodes(selected, 1) > 0 ? static_cast<int>(selected[0].Get()) : -1;
    }

    if (ImGui::IsKeyPressed(ImGuiKey_F, false) && !ImGui::GetIO().WantTextInput && ed::IsFocused()) fitCountdown = 1;
    if (fitCountdown > 0 && --fitCountdown == 0) ed::NavigateToContent(0.0f);

    ed::End();

    // Konumlar dosyaya yazılmak üzere grafiğe geri alınır (yalnızca bu karede çizilen
    // düğümler: sonradan eklenenin konumu editörde henüz yoktur).
    for (const int id : rendered) {
        const ImVec2 position = ed::GetNodePosition(ed::NodeId(id));
        if (!std::isfinite(position.x) || !std::isfinite(position.y) || std::fabs(position.x) > 1e6f || std::fabs(position.y) > 1e6f) continue;
        Knode::Node* target = graph.find(id);
        if (target == nullptr) continue;   // bu karede silindi
        if (std::fabs(target->x - position.x) > 0.5f || std::fabs(target->y - position.y) > 0.5f) {
            dirty = true;   // kullanıcı taşıdı
            target->x = position.x;
            target->y = position.y;
        }
    }

    ed::PopStyleVar(3);
    ed::PopStyleColor(8);
    ed::SetCurrentEditor(nullptr);

    // Tuvalin köşesinde yardım
    ImGui::SetCursorScreenPos(ImVec2(canvasMin.x + 10.0f, canvasMin.y + canvasSize.y - ImGui::GetTextLineHeight() - 8.0f));
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::TextUnformatted(tr("Sağ tık: düğüm ekle · Del: sil · Ctrl+Z: geri al · F: tümünü sığdır"));
    ImGui::PopStyleColor();
}

void NodeGraphEditor::renderNode(const Knode::Node& node) {
    const Knode::NodeDefinition* definition = node.definition();
    if (definition == nullptr) return;
    const ThemePalette& palette = SircaTheme::palette();
    const ed::NodeId id(node.id);

    ed::BeginNode(id);
    ImGui::PushID(node.id);

    // Başlık
    SircaTheme::pushFont(FontRole::MEDIUM);
    const bool pageOutput = transitionMode() && node.type == Knode::OUTPUT_NODE;
    ImGui::TextUnformatted(pageOutput ? tr("Geçiş çıkışı") : definition->name(language()));
    SircaTheme::popFont();
    const float headerBottom = ImGui::GetItemRectMax().y;
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    // Önizleme (ilk çıkışın değeri)
    if (transitionMode()) {
        const auto slot = gpu ? gpu->pageThumbSlots.find(node.id) : std::map<int, int>::iterator();
        if (gpu && slot != gpu->pageThumbSlots.end()) {
            const float texel = 0.5f / static_cast<float>(PAGE_THUMB_HEIGHT * MAX_THUMBS);
            const float v0 = static_cast<float>(slot->second) / MAX_THUMBS + texel;
            const float v1 = static_cast<float>(slot->second + 1) / MAX_THUMBS - texel;
            ImGui::Image(ImTextureRef(static_cast<ImTextureID>(static_cast<intptr_t>(gpu->pageThumbs))),
                         ImVec2(THUMB_DRAW * 1.25f, THUMB_DRAW * 1.25f * PAGE_THUMB_HEIGHT / PAGE_THUMB_WIDTH), ImVec2(0.0f, v1), ImVec2(1.0f, v0));
        }
    } else if (gpu && gpu->thumbTexture) {
        const auto slot = gpu->thumbSlots.find(node.id);
        if (slot != gpu->thumbSlots.end()) {
            // Yarım teksel içeriden: doğrusal süzgeç komşu yuvaya taşmaz.
            const float texel = 0.5f / static_cast<float>(THUMB_SIZE * MAX_THUMBS);
            const float v0 = static_cast<float>(slot->second) / MAX_THUMBS + texel;
            const float v1 = static_cast<float>(slot->second + 1) / MAX_THUMBS - texel;
            ImGui::Image(ImTextureRef(static_cast<ImTextureID>(static_cast<intptr_t>(gpu->thumbTexture->getTextureID()))),
                         ImVec2(THUMB_DRAW, THUMB_DRAW), ImVec2(0.0f, v0), ImVec2(1.0f, v1));
        }
    }

    // Girişler (sol) ve çıkışlar (sağ)
    ImGui::BeginGroup();
    for (std::size_t i = 0; i < definition->inputs.size(); ++i) {
        const Knode::PortDefinition& port = definition->inputs[i];
        const bool connected = graph.linkInto(node.id, static_cast<int>(i)) != nullptr;
        ed::BeginPin(pinId(node.id, false, static_cast<int>(i)), ed::PinKind::Input);
        ed::PinPivotAlignment(ImVec2(0.0f, 0.5f));
        ed::PinPivotSize(ImVec2(0.0f, 0.0f));
        drawPin(connected, port.type);
        ImGui::SameLine(0.0f, 4.0f);
        ImGui::TextUnformatted(Knode::portName(port, language()));
        if (!connected && i < node.values.size() && port.unlinked == nullptr) {
            ImGui::SameLine(0.0f, 6.0f);
            ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
            if (port.type == Knode::PortType::COLOR) {
                const Knode::NodeValue& value = node.values[i];
                ImGui::ColorButton("##Swatch", ImVec4(value.x, value.y, value.z, 1.0f), ImGuiColorEditFlags_NoTooltip,
                                   ImVec2(ImGui::GetTextLineHeight(), ImGui::GetTextLineHeight()));
            } else {
                ImGui::TextUnformatted(formatValue(port, node.values[i]).c_str());
            }
            ImGui::PopStyleColor();
        }
        ed::EndPin();
    }
    ImGui::EndGroup();

    if (!definition->outputs.empty()) {
        ImGui::SameLine(0.0f, 24.0f);
        ImGui::BeginGroup();
        for (std::size_t o = 0; o < definition->outputs.size(); ++o) {
            const Knode::PortDefinition& port = definition->outputs[o];
            bool connected = false;
            for (const Knode::NodeLink& link : graph.links()) {
                connected = connected || (link.fromNode == node.id && link.fromPort == static_cast<int>(o));
            }
            ed::BeginPin(pinId(node.id, true, static_cast<int>(o)), ed::PinKind::Output);
            ed::PinPivotAlignment(ImVec2(1.0f, 0.5f));
            ed::PinPivotSize(ImVec2(0.0f, 0.0f));
            ImGui::TextUnformatted(Knode::portName(port, language()));
            ImGui::SameLine(0.0f, 4.0f);
            drawPin(connected, port.type);
            ed::EndPin();
        }
        ImGui::EndGroup();
    }

    ImGui::PopID();
    ed::EndNode();

    // Başlık şeridi: kategori rengi
    if (ImDrawList* background = ed::GetNodeBackgroundDrawList(id)) {
        const ImVec2 position = ed::GetNodePosition(id);
        const ImVec2 size = ed::GetNodeSize(id);
        const ImU32 color = categoryColor(definition->category);
        background->AddRectFilled(position, ImVec2(position.x + size.x, headerBottom + 4.0f),
                                  (color & 0x00FFFFFF) | (static_cast<ImU32>(90) << 24), 8.0f, ImDrawFlags_RoundCornersTop);
        background->AddLine(ImVec2(position.x, headerBottom + 4.0f), ImVec2(position.x + size.x, headerBottom + 4.0f), color, 1.0f);
    }
}

void NodeGraphEditor::renderSidePanel() {
    if (transitionMode()) {
        renderTransitionPanel();
        return;
    }
    const ThemePalette& palette = SircaTheme::palette();

    // Önizleme: dama zemin üzerinde
    DialogFrame::sectionHeader(tr("Önizleme"));
    const float side = std::min(ImGui::GetContentRegionAvail().x, 300.0f);
    const ImVec2 min = ImGui::GetCursorScreenPos();
    const ImVec2 max(min.x + side, min.y + side);
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(min, max, SircaTheme::u32(palette.canvasBg), 8.0f);
    const float cell = side / 12.0f;
    for (int y = 0; y < 12; ++y) {
        for (int x = (y % 2); x < 12; x += 2) {
            drawList->AddRectFilled(ImVec2(min.x + x * cell, min.y + y * cell), ImVec2(min.x + (x + 1) * cell, min.y + (y + 1) * cell),
                                    SircaTheme::u32(palette.canvasGrid));
        }
    }
    if (previewShape == 0 && !previewImage.empty()) {
        if (gpu && gpu->imageTexture) {
            // Görsel, kareye sığacak şekilde ortalanır (doku satır 0 alt kenar: v çevrilir).
            const float aspect = static_cast<float>(previewImage.getWidth()) / static_cast<float>(previewImage.getHeight());
            const ImVec2 size(aspect >= 1.0f ? side : side * aspect, aspect >= 1.0f ? side / aspect : side);
            const ImVec2 imageMin(min.x + (side - size.x) * 0.5f, min.y + (side - size.y) * 0.5f);
            drawList->AddImage(ImTextureRef(static_cast<ImTextureID>(static_cast<intptr_t>(gpu->imageTexture->getTextureID()))), imageMin,
                               ImVec2(imageMin.x + size.x, imageMin.y + size.y), ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
        }
    } else if (gpu && gpu->previewTexture) {
        drawList->AddImageRounded(ImTextureRef(static_cast<ImTextureID>(static_cast<intptr_t>(gpu->previewTexture->getTextureID()))), min,
                                  max, ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f), IM_COL32_WHITE, 8.0f);
    }
    drawList->AddRect(min, max, SircaTheme::u32(palette.border), 8.0f);
    ImGui::Dummy(ImVec2(side, side));

    const char* const SHAPES[] = {tr("Görselim"), tr("Küre"), tr("Küp"), tr("Düzlem")};
    DialogFrame::segmented("##PreviewShape", &previewShape, SHAPES, 4, side);
    SircaWidgets::toggle("##Animate", &animate);
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(tr("Zaman akar"));
    if (!animate) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-FLT_MIN);
        ImGui::DragFloat("##Time", &time, 0.02f, 0.0f, 0.0f, tr("%.2f sn"));
    }

    Knode::Node* node = selectedNode >= 0 ? graph.find(selectedNode) : nullptr;
    if (node != nullptr) renderInspector(*node);
    else renderMaterialSettings();
}

void NodeGraphEditor::renderTransitionPanel() {
    const ThemePalette& palette = SircaTheme::palette();
    DialogFrame::sectionHeader(tr("Önizleme"));
    const float width = ImGui::GetContentRegionAvail().x;
    const ImVec2 min = ImGui::GetCursorScreenPos();
    const ImVec2 max(min.x + width, min.y + width * 9.0f / 16.0f);
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(min, max, IM_COL32(0, 0, 0, 255), 8.0f);
    if (gpu && gpu->previewFrame != 0) {
        drawList->AddImageRounded(ImTextureRef(static_cast<ImTextureID>(static_cast<intptr_t>(gpu->previewFrame))), min, max,
                                  ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f), IM_COL32_WHITE, 8.0f);
    }
    drawList->AddRect(min, max, SircaTheme::u32(palette.border), 8.0f);
    ImGui::Dummy(ImVec2(width, max.y - min.y));

    if (DialogFrame::secondaryButton(transitionPlaying ? tr("Durdur") : tr("Oynat"), ImVec2(76.0f, 0.0f))) {
        transitionPlaying = !transitionPlaying;
        transitionClock = transitionProgress >= 1.0f ? 0.0f : transitionProgress * graph.duration;
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (SircaWidgets::percentSlider("##GecisIlerleme", &transitionProgress)) transitionPlaying = false;

    DialogFrame::sectionHeader(tr("Geçiş"));
    char name[128];
    std::snprintf(name, sizeof(name), "%s", graph.name.c_str());
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::InputTextWithHint("##GecisAdi", tr("Geçişin adı"), name, sizeof(name))) {
        graph.name = name;
        dirty = true;
    }
    SircaWidgets::SliderOptions durationOptions;
    durationOptions.resetValue = 1.0f;
    if (SircaWidgets::propertySlider(tr("Süre"), "##GecisSuresi", &graph.duration, 0.2f, 5.0f, tr("%.1f sn"), durationOptions)) dirty = true;
    if (Knode::TransitionCodegen::directional(graph)) {
        const char* const labels[] = {tr("Sola"), tr("Sağa"), tr("Yukarı"), tr("Aşağı")};
        DialogFrame::segmented("##GecisYonu", &transitionDirection, labels, 4);
    }

    // Geçişi kullanan kişinin de göreceği ayarlar
    for (const Knode::ExposedInput& exposed : graph.exposed()) {
        const Knode::Node* node = graph.find(exposed.node);
        const Knode::NodeDefinition* definition = node != nullptr ? node->definition() : nullptr;
        if (definition == nullptr || graph.linkInto(exposed.node, exposed.input) != nullptr) continue;
        const Knode::PortDefinition& port = definition->inputs[exposed.input];
        if (port.type != Knode::PortType::NUMBER) continue;
        Knode::NodeValue value = node->values[exposed.input];
        float low = exposed.minimum, high = exposed.maximum;
        if (!(high > low)) low = port.minimum, high = port.maximum;
        if (!(high > low)) low = std::min(0.0f, value.x), high = std::max(1.0f, value.x * 2.0f);
        const std::string id = "##Acik" + std::to_string(exposed.node) + "_" + std::to_string(exposed.input);
        const std::string label = exposed.label.empty() ? std::string(Knode::portName(port, language())) : tr(exposed.label);
        SircaWidgets::SliderOptions options;
        options.resetValue = std::clamp(port.defaultValue.x, low, high);
        if (SircaWidgets::propertySlider(label.c_str(), id.c_str(), &value.x, low, high, high - low > 20.0f ? "%.0f" : "%.2f", options)) {
            graph.setValue(exposed.node, exposed.input, value);
            dirty = true;
        }
    }

    if (Knode::Node* node = selectedNode >= 0 ? graph.find(selectedNode) : nullptr) {
        renderInspector(*node);
        return;
    }
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::TextWrapped(tr("Bir düğüme tıklayınca ayarları burada görünür. Sayının yanındaki + onu geçişin ayarı yapar."));
    ImGui::PopStyleColor();
}

void NodeGraphEditor::renderTemplates() {
    loadTemplates();
    const ThemePalette& palette = SircaTheme::palette();
    ImGui::BeginChild("GecisSablonlari", ImVec2(0.0f, TEMPLATE_STRIP_HEIGHT), ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar);
    ImGui::SetCursorPos(ImVec2(10.0f, 8.0f));
    if (DialogFrame::accentButton(tr("Şaşırt beni"), ImVec2(0.0f, 0.0f))) {
        std::random_device random;
        Knode::NodeGraph next = Knode::TransitionGenerator::random(random());
        next.name = tr("Rastgele geçiş");
        applyTransitionGraph(std::move(next));
    }
    ImGui::SetItemTooltip(tr("Rastgele bir geçiş üretir. Beğenmezseniz yeniden basın; Ctrl+Z öncekine döner."));
    ImGui::SameLine(0.0f, 16.0f);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(palette.textMuted, "%s", tr("Hazır geçişler"));
    for (std::size_t i = 0; i < templates.size(); ++i) {
        ImGui::SameLine();
        ImGui::PushID(static_cast<int>(i));
        const std::string label = tr(templates[i].name);
        if (DialogFrame::secondaryButton(label.c_str(), ImVec2(0.0f, 0.0f))) {
            Knode::NodeGraph next;
            std::vector<std::string> errors;
            if (Knode::MaterialFile::read(templates[i].text, next, errors)) {
                next.name = label;
                applyTransitionGraph(std::move(next));
            }
        }
        ImGui::PopID();
    }
    ImGui::EndChild();
}

void NodeGraphEditor::renderInspector(Knode::Node& node) {
    const ThemePalette& palette = SircaTheme::palette();
    const Knode::NodeDefinition* definition = node.definition();
    DialogFrame::sectionHeader(definition->name(language()));
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::TextWrapped("%s", definition->doc(language()));
    ImGui::PopStyleColor();
    ImGui::Dummy(ImVec2(0.0f, 4.0f));

    if (definition->inputs.empty()) {
        ImGui::TextDisabled(tr("Ayarlanacak giriş yok."));
    }
    for (std::size_t i = 0; i < definition->inputs.size(); ++i) {
        const Knode::PortDefinition& port = definition->inputs[i];
        ImGui::PushID(static_cast<int>(i));
        ImGui::AlignTextToFramePadding();
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextUnformatted(Knode::portName(port, language()));
        ImGui::PopStyleColor();
        ImGui::SameLine(110.0f);
        const float exposeWidth = ImGui::GetFrameHeight();
        ImGui::SetNextItemWidth(-(exposeWidth + 6.0f));

        if (const Knode::NodeLink* link = graph.linkInto(node.id, static_cast<int>(i))) {
            const Knode::Node* source = graph.find(link->fromNode);
            const std::string text = std::string("← ") + source->definition()->name(language());
            ImGui::TextDisabled("%s", text.c_str());
        } else if (port.unlinked != nullptr) {
            ImGui::TextDisabled("%s", tr("kendi konumu"));
        } else {
            Knode::NodeValue value = node.values[i];
            bool changed = false;
            switch (port.type) {
                case Knode::PortType::NUMBER:
                    if (port.maximum > port.minimum) changed = SircaWidgets::slider("##Value", &value.x, port.minimum, port.maximum, "%.3f");
                    else changed = ImGui::DragFloat("##Value", &value.x, 0.01f, 0.0f, 0.0f, "%.3f");
                    break;
                case Knode::PortType::COLOR: {
                    float rgb[3] = {value.x, value.y, value.z};
                    changed = ImGui::ColorEdit3("##Value", rgb, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_PickerHueWheel);
                    value = {rgb[0], rgb[1], rgb[2]};
                    break;
                }
                default: {
                    float xyz[3] = {value.x, value.y, value.z};
                    changed = ImGui::DragFloat3("##Value", xyz, 0.01f, 0.0f, 0.0f, "%.2f");
                    value = {xyz[0], xyz[1], xyz[2]};
                    break;
                }
            }
            if (changed) {
                graph.setValue(node.id, static_cast<int>(i), value);
                dirty = true;
            }
            if (ImGui::BeginPopupContextItem("##ValueMenu")) {
                const bool exposed = graph.isExposed(node.id, static_cast<int>(i));
                if (!transitionMode() && ImGui::MenuItem(tr("Özellikler panelinde göster"), nullptr, exposed)) {
                    graph.setExposed(node.id, static_cast<int>(i), !exposed);
                    dirty = true;
                }
                if (!transitionMode()) ImGui::SetItemTooltip(tr("Değer, materyal katmanının Özellikler panelinden ayarlanabilir."));
                if (ImGui::MenuItem(tr("Varsayılana döndür"), nullptr, false, !(value == port.defaultValue))) {
                    graph.setValue(node.id, static_cast<int>(i), port.defaultValue);
                    dirty = true;
                }
                ImGui::EndPopup();
            }
            // Geçişin ayarları yalnızca sayıdır.
            if (transitionMode() && port.type != Knode::PortType::NUMBER) {
                ImGui::PopID();
                continue;
            }
            // Özellikler paneline ekle / çıkar; açıkken paneldeki adı altta yazılır.
            const bool exposed = graph.isExposed(node.id, static_cast<int>(i));
            ImGui::SameLine(0.0f, 6.0f);
            if (exposed) ImGui::PushStyleColor(ImGuiCol_Text, palette.accent);
            if (ImGui::Button(exposed ? "−##Expose" : "+##Expose", ImVec2(exposeWidth, 0.0f))) {
                graph.setExposed(node.id, static_cast<int>(i), !exposed);
                dirty = true;
            }
            if (exposed) ImGui::PopStyleColor();
            ImGui::SetItemTooltip("%s", transitionMode() ? (exposed ? tr("Geçişin ayarlarından çıkar") : tr("Geçişin ayarlarına ekle"))
                                                    : exposed ? tr("Katmanın Özellikler panelinden çıkar") : tr("Katmanın Özellikler paneline ayar olarak ekle"));
            if (const Knode::ExposedInput* info = graph.exposedInput(node.id, static_cast<int>(i))) {
                char label[64];
                std::snprintf(label, sizeof(label), "%s", info->label.c_str());
                const float minimum = info->minimum, maximum = info->maximum;
                ImGui::SetCursorPosX(110.0f);
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::InputTextWithHint("##ExposeLabel", tr("Paneldeki adı"), label, sizeof(label))) {
                    graph.describeExposed(node.id, static_cast<int>(i), label, minimum, maximum);
                    dirty = true;
                }
            }
        }
        ImGui::PopID();
    }

    if ((definition->contexts & Knode::contextBit(graph.context)) == 0) {
        ImGui::Dummy(ImVec2(0.0f, 6.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, palette.accent);
        ImGui::TextWrapped(tr("Bu girdi seçili kullanım yerinde bulunmaz; sabit bir değer verir."));
        ImGui::PopStyleColor();
    }
}

void NodeGraphEditor::renderMaterialSettings() {
    const ThemePalette& palette = SircaTheme::palette();
    DialogFrame::sectionHeader(tr("Materyal"));
    DialogFrame::fieldLabel(tr("Ad"));
    char name[128];
    std::snprintf(name, sizeof(name), "%s", graph.name.c_str());
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::InputText("##MaterialName", name, sizeof(name))) {
        graph.name = name;
        dirty = true;
    }

    DialogFrame::fieldLabel(tr("Kullanım yeri"));
    const char* const CONTEXTS[] = {tr("3D yüzey"), tr("Görsel"), tr("Arayüz")};
    int context = static_cast<int>(graph.context);
    if (DialogFrame::segmented("##MaterialContext", &context, CONTEXTS, 3)) {
        graph.context = static_cast<Knode::GraphContext>(context);
        dirty = true;
    }

    // Bağlamda anlamı olmayan girdiler
    std::vector<std::string> warnings;
    for (const Knode::Node& node : graph.nodes()) {
        const Knode::NodeDefinition* definition = node.definition();
        if (definition != nullptr && (definition->contexts & Knode::contextBit(graph.context)) == 0) {
            warnings.push_back(definition->name(language()));
        }
    }
    if (!warnings.empty()) {
        ImGui::Dummy(ImVec2(0.0f, 4.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, palette.accent);
        std::string text = tr("Bu kullanım yerinde bulunmayan girdiler (sabit değer verir): ");
        for (std::size_t i = 0; i < warnings.size(); ++i) text += (i > 0 ? ", " : "") + warnings[i];
        ImGui::TextWrapped("%s", text.c_str());
        ImGui::PopStyleColor();
    }

    ImGui::Dummy(ImVec2(0.0f, 8.0f));
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::TextWrapped(tr("Bir düğüme tıklayınca ayarları burada görünür."));
    ImGui::PopStyleColor();
}

void NodeGraphEditor::openLayerGraph(Kdata::WorkspaceStateData& state, int layerId) {
    const Kdata::Layer* layer = nullptr;
    for (const Kdata::Layer& candidate : state.layers.layers) {
        if (candidate.id == layerId && candidate.type == Kdata::LayerType::MATERIAL) layer = &candidate;
    }
    if (layer == nullptr) return;
    Knode::NodeGraph loaded;
    std::vector<std::string> errors;
    if (!Knode::MaterialFile::read(layer->material.graphText, loaded, errors)) {
        message = tr("Katmanın grafiği okunamadı: ") + (errors.empty() ? std::string(tr("bilinmeyen hata")) : errors.front());
        return;
    }
    newGraph();
    graph = std::move(loaded);
    filePath = layer->material.filePath;
    linkedLayerId = layerId;
}

// Katmandaki kopya güncellenir; katmanın değerlerinden artık panelde olmayanlar atılır.
void NodeGraphEditor::applyToLayer(Kdata::Layer& layer, const std::string& text) {
    layer.material.graphText = text;
    std::vector<Kdata::MaterialValue> kept;
    for (const Kdata::MaterialValue& value : layer.material.values) {
        const Knode::Node* node = graph.find(value.node);
        const int input = node != nullptr ? node->definition()->inputIndex(value.input) : -1;
        if (input >= 0 && graph.isExposed(value.node, input)) kept.push_back(value);
    }
    layer.material.values = std::move(kept);
}

void NodeGraphEditor::renderLayerButton(Kdata::WorkspaceStateData& state) {
    Kdata::Layer* linked = nullptr;
    if (linkedLayerId >= 0) {
        for (Kdata::Layer& layer : state.layers.layers) {
            if (layer.id == linkedLayerId && layer.type == Kdata::LayerType::MATERIAL) linked = &layer;
        }
        if (linked == nullptr) linkedLayerId = -1;   // katman silindi
    }

    if (linked != nullptr) {
        const std::string text = Knode::MaterialFile::write(graph);
        const bool differs = text != linked->material.graphText;
        SircaWidgets::toggle(tr("Canlı uygula"), &liveApply);
        ImGui::SetItemTooltip(tr("Açıkken her değişiklik \"%s\" katmanında hemen görünür."), linked->name.c_str());
        if (liveApply) {
            if (differs) applyToLayer(*linked, text);
        } else {
            ImGui::SameLine(0.0f, 12.0f);
            ImGui::BeginDisabled(!differs);
            if (ImGui::Button(tr("Katmana uygula"))) applyToLayer(*linked, text);
            ImGui::EndDisabled();
        }
        return;
    }

    ImGui::BeginDisabled(awaitingLayer);
    if (ImGui::Button(tr("Katman olarak uygula"))) {
        Kdata::NodeGraphContext& request = state.editors.nodeGraphCtx;
        request.createLayerRequested = true;
        request.createLayerGraph = Knode::MaterialFile::write(graph);
        request.createLayerPath = filePath;
        request.createLayerName = graph.name;
        awaitingLayer = true;
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip(tr("Materyali görüntüye yeni bir materyal katmanı olarak ekler. Seçim varsa maske olur."));
}

void NodeGraphEditor::renderStatus() {
    const ThemePalette& palette = SircaTheme::palette();
    ImGui::Separator();
    ImGui::SetCursorPosX(10.0f);
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::Text(tr("%d düğüm · %d bağlantı"), static_cast<int>(graph.nodes().size()), static_cast<int>(graph.links().size()));
    ImGui::PopStyleColor();

    std::string problem = message;
    const Knode::MaterialCompiler* compiler = gpu && !transitionMode() ? gpu->compiler.get() : nullptr;
    if (transitionMode() && gpu && gpu->live && !gpu->live->errorText().empty()) {
        problem = gpu->live->errorText().substr(0, gpu->live->errorText().find('\n'));
    } else if (compiler != nullptr && compiler->status() == Knode::MaterialCompiler::Status::FAILED) {
        problem = compiler->log().substr(0, compiler->log().find('\n'));
    } else if (gpu && !gpu->runtimeError.empty()) {
        problem = gpu->runtimeError;
    }
    if (!problem.empty()) {
        ImGui::SameLine(0.0f, 18.0f);
        ImGui::PushStyleColor(ImGuiCol_Text, problem == tr("Kaydedildi") || (!messageIsError && problem == message) ? palette.textMuted : palette.danger);
        ImGui::TextUnformatted(tr(problem).c_str());
        ImGui::PopStyleColor();
    }
}

void NodeGraphEditor::renderUnsavedPopup(Kdata::WorkspaceStateData& state) {
    if (!ImGui::BeginPopupModal(tr("Kaydedilmemiş değişiklikler##NodeGraph"), nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
    ImGui::Text(transitionMode() ? tr("\"%s\" geçişinde kaydedilmemiş değişiklikler var.") : tr("\"%s\" materyalinde kaydedilmemiş değişiklikler var."), graph.name.c_str());
    ImGui::Dummy(ImVec2(0.0f, 8.0f));
    const PendingAction action = pendingAction;
    if (DialogFrame::accentButton(tr("Kaydet"), ImVec2(110.0f, 0.0f))) {
        ImGui::CloseCurrentPopup();
        if (transitionMode() && filePath.empty() ? saveTransition() : saveGraph(false)) performAction(action, state);
        pendingAction = PendingAction::NONE;
    }
    ImGui::SameLine();
    if (DialogFrame::secondaryButton(tr("Kaydetme"), ImVec2(110.0f, 0.0f))) {
        ImGui::CloseCurrentPopup();
        dirty = false;
        performAction(action, state);
        pendingAction = PendingAction::NONE;
    }
    ImGui::SameLine();
    if (DialogFrame::secondaryButton(tr("Vazgeç"), ImVec2(110.0f, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        ImGui::CloseCurrentPopup();
        pendingAction = PendingAction::NONE;
    }
    ImGui::EndPopup();
}

} // namespace Kui
