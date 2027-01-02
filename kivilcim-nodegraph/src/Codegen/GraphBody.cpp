#include "GraphBody.h"

namespace Knode {

namespace {

std::string variable(int node, int output) {
    return "n" + std::to_string(node) + "_" + std::to_string(output);
}

const char* cudaType(PortType type) {
    return type == PortType::NUMBER ? "float" : "float3";
}

std::string bufferExpression(int offset, PortType type) {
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

} // namespace

GraphBody GraphBody::generate(const NodeGraph& graph, const std::function<std::string(const Node&, int)>& constants) {
    GraphBody out;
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
            } else if (port.unlinked != nullptr) {
                inputs.push_back(port.unlinked);
            } else if (const std::string constant = constants ? constants(*node, static_cast<int>(i)) : std::string(); !constant.empty()) {
                inputs.push_back(constant);
            } else {
                const int count = componentCount(port.type);
                out.parameters.push_back({id, static_cast<int>(i), out.parameterCount, count});
                inputs.push_back(bufferExpression(out.parameterCount, port.type));
                out.parameterCount += count;
            }
        }

        out.body += "    // " + std::to_string(id) + ": " + definition->english + "\n";
        if (definition->id == std::string(OUTPUT_NODE)) {
            out.body += "    if (probe < 0) return kn_output(" + inputs[0] + ", " + inputs[1] + ", " + inputs[2] + ");\n";
            continue;
        }
        std::vector<std::string> outputs;
        for (std::size_t o = 0; o < definition->outputs.size(); ++o) {
            outputs.push_back(variable(id, static_cast<int>(o)));
            out.body += std::string("    ") + cudaType(definition->outputs[o].type) + " " + outputs.back() + ";\n";
            out.probes += "        case " + std::to_string(MaterialCodegen::probeId(id, static_cast<int>(o))) + ": return kn_probe(" + outputs.back() + ");\n";
        }
        out.body += "    { " + expand(definition->code, inputs, outputs) + " }\n";
    }
    return out;
}

std::uint64_t GraphBody::hash(const std::string& text) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const char c : text) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

} // namespace Knode
