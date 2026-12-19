#include "Processing/MaterialPipeline.h"

#include "Processing/LayerStack.h"
#include "Processing/SelectionPipeline.h"

#include "Codegen/MaterialCodegen.h"
#include "Depth/DepthLayerDocument.h"
#include "Io/MaterialFile.h"
#include "Mask/SelectionMask.h"
#include "Runtime/MaterialCompiler.h"

#include <cstring>
#include <iostream>
#include <vector>

namespace Kui {

namespace {

constexpr float DEGREES_TO_RADIANS = 3.14159265358979f / 180.0f;

std::uint64_t hashBytes(std::uint64_t hash, const void* data, std::size_t size) {
    const unsigned char* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::uint64_t hashText(const std::string& text) {
    return hashBytes(1469598103934665603ULL, text.data(), text.size());
}

} // namespace

struct MaterialPipeline::Entry {
    std::uint64_t textHash = 0;
    bool parsed = false;
    std::string parseError;
    Knode::NodeGraph graph;                                   // değerler uygulanmış
    std::uint64_t structure = 0;
    std::unordered_map<std::uint64_t, Knode::GeneratedMaterial> generated;
    std::unique_ptr<Knode::MaterialCompiler> compiler;

    std::vector<float> hostParameters;
    Kivilcim::Core::Cuda::CudaBuffer<float> parameters;
    std::unique_ptr<Kutil::SelectionMask> mask;
    Kivilcim::Core::Cuda::CudaBuffer<unsigned char> output;  // RGBA8 katman

    std::uint64_t signature = 0;
    std::string runtimeError;
};

MaterialPipeline::MaterialPipeline() = default;
MaterialPipeline::~MaterialPipeline() = default;

void MaterialPipeline::reset() {
    entries.clear();
}

bool MaterialPipeline::parseGraph(const Kdata::MaterialLayerSettings& settings, Knode::NodeGraph& out, std::string* error) {
    std::vector<std::string> messages;
    if (!Knode::MaterialFile::read(settings.graphText, out, messages)) {
        if (error != nullptr) *error = messages.empty() ? std::string("materyal okunamadı") : messages.front();
        return false;
    }
    // Katmanın değerleri: yalnızca dışarı açık girişlere uygulanır.
    for (const Kdata::MaterialValue& value : settings.values) {
        const Knode::Node* node = out.find(value.node);
        const int input = node != nullptr ? node->definition()->inputIndex(value.input) : -1;
        if (input >= 0 && out.isExposed(value.node, input)) out.setValue(value.node, input, {value.x, value.y, value.z});
    }
    return true;
}

const Knode::NodeGraph* MaterialPipeline::graph(int layerId) const {
    const auto it = entries.find(layerId);
    return it != entries.end() && it->second->parsed ? &it->second->graph : nullptr;
}

std::string MaterialPipeline::status(int layerId) const {
    const auto it = entries.find(layerId);
    if (it == entries.end()) return "Hazırlanıyor";
    const Entry& entry = *it->second;
    if (!entry.parsed) return "Materyal okunamadı: " + entry.parseError;
    if (!entry.compiler) return "Hazırlanıyor";
    switch (entry.compiler->status()) {
        case Knode::MaterialCompiler::Status::COMPILING: return "Derleniyor…";
        case Knode::MaterialCompiler::Status::FAILED: return "Derleme hatası: " + entry.compiler->log().substr(0, entry.compiler->log().find('\n'));
        default: break;
    }
    return entry.runtimeError;
}

void MaterialPipeline::update(const Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    std::vector<int> alive;
    for (const Kdata::Layer& layer : state.layers.layers) {
        if (layer.type != Kdata::LayerType::MATERIAL) continue;
        alive.push_back(layer.id);

        std::unique_ptr<Entry>& slot = entries[layer.id];
        if (!slot) slot = std::make_unique<Entry>();
        Entry& entry = *slot;
        const Kdata::MaterialLayerSettings& settings = layer.material;

        // Grafik: metin veya değerler değişince yeniden ayrıştırılır (ucuz).
        std::uint64_t textHash = hashText(settings.graphText);
        for (const Kdata::MaterialValue& value : settings.values) {
            textHash = hashBytes(textHash, &value.node, sizeof(value.node));
            textHash = hashBytes(textHash, value.input.data(), value.input.size());
            const float components[] = {value.x, value.y, value.z};
            textHash = hashBytes(textHash, components, sizeof(components));
        }
        if (textHash != entry.textHash) {
            entry.textHash = textHash;
            entry.parsed = parseGraph(settings, entry.graph, &entry.parseError);
            if (!entry.parsed) entry.graph = Knode::NodeGraph();
        }
        if (!entry.parsed) continue;

        if (!entry.compiler) entry.compiler = std::make_unique<Knode::MaterialCompiler>();
        const std::uint64_t structure = entry.graph.structureHash();
        if (structure != entry.structure || entry.generated.empty()) {
            entry.structure = structure;
            Knode::GeneratedMaterial material = Knode::MaterialCodegen::generate(entry.graph);
            const std::uint64_t hash = material.sourceHash;
            if (entry.generated.size() > 8) {
                // Eski kaynaklar: yalnızca etkin olan kalır (parametre düzeni ona göre).
                const std::uint64_t active = entry.compiler->activeSourceHash();
                for (auto it = entry.generated.begin(); it != entry.generated.end();) {
                    it = it->first == active ? std::next(it) : entry.generated.erase(it);
                }
            }
            entry.generated[hash] = std::move(material);
            entry.compiler->request(entry.generated[hash]);
        }
        entry.compiler->update();

        // Sonucu etkileyen her şeyin özeti: değişince birleştirme yeniden çalışır.
        std::uint64_t signature = hashBytes(textHash, &entry.structure, sizeof(entry.structure));
        const std::uint64_t active = entry.compiler->activeSourceHash();
        signature = hashBytes(signature, &active, sizeof(active));
        const float mapping[] = {settings.relief, settings.scale, settings.rotation, settings.offsetX, settings.offsetY,
                                 settings.time, settings.maskFeather};
        signature = hashBytes(signature, mapping, sizeof(mapping));
        const int projection[] = {static_cast<int>(settings.projection), settings.depthLayerId};
        signature = hashBytes(signature, projection, sizeof(projection));
        signature ^= Kutil::selectionSignature(settings.maskShapes, settings.maskFeather) * 0x9E3779B97F4A7C15ULL;
        if (settings.projection == Kdata::MaterialProjection::DEPTH) {
            if (const Kdepth::DepthLayerDocument* document = layerStack.getDepthDocument(settings.depthLayerId)) {
                const std::uint64_t revision = document->getRevision();
                signature = hashBytes(signature, &revision, sizeof(revision));
            }
        }
        if (signature != entry.signature) {
            entry.signature = signature;
            layerStack.markContentChanged();
        }
    }

    for (auto it = entries.begin(); it != entries.end();) {
        bool found = false;
        for (const int id : alive) found = found || id == it->first;
        it = found ? std::next(it) : entries.erase(it);
    }
}

const unsigned char* MaterialPipeline::render(const Kdata::Layer& layer, const float* d_composite, int width, int height,
                                              int originalWidth, const LayerStack& layerStack) {
    const auto it = entries.find(layer.id);
    if (it == entries.end() || !it->second->parsed || !it->second->compiler) return nullptr;
    Entry& entry = *it->second;
    const Knode::MaterialProgram* program = entry.compiler->program();
    const auto generated = entry.generated.find(entry.compiler->activeSourceHash());
    if (program == nullptr || generated == entry.generated.end()) return nullptr;
    const Kdata::MaterialLayerSettings& settings = layer.material;

    try {
        // Parametreler (etkin programın düzeniyle)
        Knode::MaterialCodegen::fillParameters(entry.graph, generated->second, entry.hostParameters);
        if (entry.hostParameters.empty()) entry.hostParameters.push_back(0.0f);
        if (entry.parameters.size() < entry.hostParameters.size()) entry.parameters.resizeDiscard(entry.hostParameters.size());
        entry.parameters.copyFromHost(entry.hostParameters.data(), entry.hostParameters.size());

        // Maske (boş: tamamı)
        const unsigned char* mask = nullptr;
        if (!settings.maskShapes.empty()) {
            if (!entry.mask) entry.mask = std::make_unique<Kutil::SelectionMask>();
            entry.mask->resize(width, height);
            entry.mask->update(settings.maskShapes, SelectionPipeline::featherToProxy(settings.maskFeather, width, originalWidth), true);
            mask = entry.mask->data();
        }

        // Derinlik (derinliğe sarılı izdüşüm)
        const float* depth = nullptr;
        int depthWidth = 0, depthHeight = 0;
        if (settings.projection == Kdata::MaterialProjection::DEPTH) {
            if (const Kdepth::DepthLayerDocument* document = layerStack.getDepthDocument(settings.depthLayerId)) {
                if (document->isReady()) {
                    depth = document->getDepth().data();
                    depthWidth = document->getWidth();
                    depthHeight = document->getHeight();
                }
            }
        }

        const std::size_t bytes = static_cast<std::size_t>(width) * height * 4;
        if (entry.output.size() != bytes) entry.output.resizeDiscard(bytes);

        Knode::MaterialProgram::LayerMapping mapping;
        mapping.relief = settings.relief;
        mapping.scale = settings.scale;
        mapping.rotation = settings.rotation * DEGREES_TO_RADIANS;
        mapping.offsetX = settings.offsetX;
        mapping.offsetY = settings.offsetY;
        std::string error;
        if (!program->imageLayer(d_composite, entry.output.data(), width, height, mask, depth, depthWidth, depthHeight, mapping,
                                 entry.parameters.data(), settings.time, -1, nullptr, error)) {
            entry.runtimeError = error;
            return nullptr;
        }
        entry.runtimeError.clear();
        return entry.output.data();
    } catch (const std::exception& exception) {
        entry.runtimeError = exception.what();
        std::cerr << "[MaterialPipeline] " << exception.what() << "\n";
        return nullptr;
    }
}

} // namespace Kui
