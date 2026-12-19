#include "Codegen/MaterialCodegen.h"

#include <map>

namespace Knode {

namespace {

std::string variable(int node, int output) {
    return "n" + std::to_string(node) + "_" + std::to_string(output);
}

const char* cudaType(PortType type) {
    return type == PortType::NUMBER ? "float" : "float3";
}

std::string parameterExpression(int offset, PortType type) {
    if (type == PortType::NUMBER) return "p[" + std::to_string(offset) + "]";
    return "kn_f3(p[" + std::to_string(offset) + "], p[" + std::to_string(offset + 1) + "], p[" + std::to_string(offset + 2) + "])";
}

// {i0} / {o0} yer tutucularını değiştirir.
std::string expand(const std::string& code, const std::vector<std::string>& inputs, const std::vector<std::string>& outputs) {
    std::string result;
    for (std::size_t i = 0; i < code.size(); ++i) {
        if (code[i] == '{' && i + 2 < code.size() && (code[i + 1] == 'i' || code[i + 1] == 'o')) {
            std::size_t end = code.find('}', i);
            if (end != std::string::npos) {
                const int index = std::stoi(code.substr(i + 2, end - i - 2));
                const std::vector<std::string>& list = code[i + 1] == 'i' ? inputs : outputs;
                if (index >= 0 && index < static_cast<int>(list.size())) {
                    result += list[index];
                    i = end;
                    continue;
                }
            }
        }
        result += code[i];
    }
    return result;
}

std::uint64_t hashText(const std::string& text) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const char c : text) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

} // namespace

GeneratedMaterial MaterialCodegen::generate(const NodeGraph& graph) {
    GeneratedMaterial material;
    std::string body;
    std::string probes;

    for (const int id : graph.topologicalOrder()) {
        const Node* node = graph.find(id);
        const NodeDefinition* definition = node != nullptr ? node->definition() : nullptr;
        if (definition == nullptr) continue;

        // Girişler: bağlıysa kaynağın değişkeni (gerekirse sayı → vektör), değilse parametre.
        std::vector<std::string> inputs;
        for (std::size_t i = 0; i < definition->inputs.size(); ++i) {
            const PortDefinition& port = definition->inputs[i];
            const NodeLink* link = graph.linkInto(id, static_cast<int>(i));
            const Node* source = link != nullptr ? graph.find(link->fromNode) : nullptr;
            if (source != nullptr) {
                const PortType from = source->definition()->outputs[link->fromPort].type;
                const std::string name = variable(link->fromNode, link->fromPort);
                inputs.push_back(from == PortType::NUMBER && port.type != PortType::NUMBER ? "kn_splat(" + name + ")" : name);
            } else {
                const int count = componentCount(port.type);
                material.parameters.push_back({id, static_cast<int>(i), material.parameterCount, count});
                inputs.push_back(parameterExpression(material.parameterCount, port.type));
                material.parameterCount += count;
            }
        }

        body += "    // " + std::to_string(id) + ": " + definition->english + "\n";
        if (definition->id == std::string(OUTPUT_NODE)) {
            body += "    if (probe < 0) return kn_output(" + inputs[0] + ", " + inputs[1] + ", " + inputs[2] + ");\n";
            continue;
        }
        std::vector<std::string> outputs;
        for (std::size_t o = 0; o < definition->outputs.size(); ++o) {
            outputs.push_back(variable(id, static_cast<int>(o)));
            body += std::string("    ") + cudaType(definition->outputs[o].type) + " " + outputs.back() + ";\n";
            probes += "        case " + std::to_string(probeId(id, static_cast<int>(o))) + ": return kn_probe(" + outputs.back() + ");\n";
        }
        body += "    { " + expand(definition->code, inputs, outputs) + " }\n";
    }

    std::string& source = material.source;
    source += "// Kıvılcım materyal grafiği (üretildi, elle düzenlemeyin). Ad girmez: yalnızca yapıya bağlı.\n";
    source += std::string("#include \"") + LIBRARY_HEADER + "\"\n\n";
    source += "__device__ KnodeResult knodeEvaluate(const KnodeSurface& s, const float* p, float time, int probe) {\n";
    source += "    (void)s; (void)p; (void)time;\n";
    source += body;
    source += "    switch (probe) {\n" + probes + "        default: break;\n    }\n";
    source += "    return kn_output(kn_splat(0.8f), kn_splat(0.0f), 1.0f);   // çıkış yoksa\n";
    source += "}\n\n";
    source += std::string("#include \"") + KERNELS_HEADER + "\"\n";
    material.sourceHash = hashText(source);
    return material;
}

void MaterialCodegen::fillParameters(const NodeGraph& graph, const GeneratedMaterial& material, std::vector<float>& out) {
    out.assign(static_cast<std::size_t>(material.parameterCount), 0.0f);
    for (const ParameterSlot& slot : material.parameters) {
        const Node* node = graph.find(slot.node);
        if (node == nullptr || slot.input >= static_cast<int>(node->values.size())) continue;
        const NodeValue& value = node->values[slot.input];
        out[slot.offset] = value.x;
        if (slot.count == 3) {
            out[slot.offset + 1] = value.y;
            out[slot.offset + 2] = value.z;
        }
    }
}

} // namespace Knode
