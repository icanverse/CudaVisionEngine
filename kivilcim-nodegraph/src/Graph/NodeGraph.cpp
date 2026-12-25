#include "Graph/NodeGraph.h"

#include <algorithm>
#include <map>

namespace Knode {

namespace {

void mix(std::uint64_t& hash, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        hash ^= (value >> (i * 8)) & 0xFF;
        hash *= 1099511628211ULL;
    }
}

void mixText(std::uint64_t& hash, const std::string& text) {
    for (const char c : text) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ULL;
    }
    mix(hash, text.size());
}

} // namespace

NodeGraph::NodeGraph() {
    addNode(OUTPUT_NODE, 480.0f, 160.0f);
}

Node* NodeGraph::addNodeWithId(int id, const std::string& type, float x, float y) {
    const NodeDefinition* definition = NodeCatalog::find(type);
    if (definition == nullptr || id <= 0 || find(id) != nullptr) return nullptr;
    if (type == OUTPUT_NODE && outputNode() != nullptr) return nullptr;

    Node node;
    node.id = id;
    node.type = type;
    node.x = x;
    node.y = y;
    for (const PortDefinition& input : definition->inputs) node.values.push_back(input.defaultValue);
    nodeList.push_back(std::move(node));
    nextId = std::max(nextId, id + 1);
    return &nodeList.back();
}

Node* NodeGraph::addNode(const std::string& type, float x, float y) {
    if (type == OUTPUT_NODE) {
        if (const Node* existing = outputNode()) return find(existing->id);
    }
    return addNodeWithId(nextId, type, x, y);
}

bool NodeGraph::removeNode(int id) {
    const auto it = std::find_if(nodeList.begin(), nodeList.end(), [id](const Node& node) { return node.id == id; });
    if (it == nodeList.end() || it->type == OUTPUT_NODE) return false;
    nodeList.erase(it);
    linkList.erase(std::remove_if(linkList.begin(), linkList.end(),
                                  [id](const NodeLink& link) { return link.fromNode == id || link.toNode == id; }),
                   linkList.end());
    exposedList.erase(std::remove_if(exposedList.begin(), exposedList.end(),
                                     [id](const ExposedInput& exposed) { return exposed.node == id; }),
                      exposedList.end());
    return true;
}

bool NodeGraph::replaceOutput(int id, float x, float y) {
    Node* output = nullptr;
    for (Node& node : nodeList) if (node.type == OUTPUT_NODE) output = &node;
    if (output == nullptr || id <= 0) return false;
    if (id != output->id && find(id) != nullptr) return false;
    for (const NodeLink& link : linkList) {
        if (link.fromNode == output->id || link.toNode == output->id) return false;
    }
    output->id = id;
    output->x = x;
    output->y = y;
    nextId = std::max(nextId, id + 1);
    return true;
}

Node* NodeGraph::find(int id) {
    for (Node& node : nodeList) if (node.id == id) return &node;
    return nullptr;
}

const Node* NodeGraph::find(int id) const {
    for (const Node& node : nodeList) if (node.id == id) return &node;
    return nullptr;
}

const Node* NodeGraph::outputNode() const {
    for (const Node& node : nodeList) if (node.type == OUTPUT_NODE) return &node;
    return nullptr;
}

const NodeLink* NodeGraph::linkInto(int toNode, int toPort) const {
    for (const NodeLink& link : linkList) if (link.toNode == toNode && link.toPort == toPort) return &link;
    return nullptr;
}

bool NodeGraph::reaches(int from, int target) const {
    if (from == target) return true;
    std::vector<int> stack = {from};
    std::vector<int> visited;
    while (!stack.empty()) {
        const int current = stack.back();
        stack.pop_back();
        if (current == target) return true;
        if (std::find(visited.begin(), visited.end(), current) != visited.end()) continue;
        visited.push_back(current);
        for (const NodeLink& link : linkList) if (link.fromNode == current) stack.push_back(link.toNode);
    }
    return false;
}

bool NodeGraph::connect(int fromNode, int fromPort, int toNode, int toPort, std::string* error) {
    const auto fail = [error](const std::string& message) {
        if (error != nullptr) *error = message;
        return false;
    };
    const Node* source = find(fromNode);
    const Node* target = find(toNode);
    if (source == nullptr || target == nullptr) return fail("Düğüm bulunamadı.");
    const NodeDefinition* sourceDefinition = source->definition();
    const NodeDefinition* targetDefinition = target->definition();
    if (fromPort < 0 || fromPort >= static_cast<int>(sourceDefinition->outputs.size())) return fail("Çıkış bulunamadı.");
    if (toPort < 0 || toPort >= static_cast<int>(targetDefinition->inputs.size())) return fail("Giriş bulunamadı.");

    const PortType from = sourceDefinition->outputs[fromPort].type;
    const PortType to = targetDefinition->inputs[toPort].type;
    if (!canConnect(from, to)) {
        return fail(std::string(typeName(from, Language::TURKISH)) + " çıkışı " + typeName(to, Language::TURKISH) +
                    " girişine bağlanamaz.");
    }
    if (reaches(toNode, fromNode)) return fail("Bu bağlantı döngü oluşturur.");

    disconnect(toNode, toPort);
    linkList.push_back({fromNode, fromPort, toNode, toPort});
    return true;
}

bool NodeGraph::disconnect(int toNode, int toPort) {
    const auto it = std::find_if(linkList.begin(), linkList.end(),
                                 [&](const NodeLink& link) { return link.toNode == toNode && link.toPort == toPort; });
    if (it == linkList.end()) return false;
    linkList.erase(it);
    return true;
}

bool NodeGraph::setValue(int node, int input, const NodeValue& value) {
    Node* target = find(node);
    if (target == nullptr || input < 0 || input >= static_cast<int>(target->values.size())) return false;
    target->values[input] = value;
    return true;
}

bool NodeGraph::isExposed(int node, int input) const {
    return exposedInput(node, input) != nullptr;
}

const ExposedInput* NodeGraph::exposedInput(int node, int input) const {
    for (const ExposedInput& entry : exposedList) if (entry.node == node && entry.input == input) return &entry;
    return nullptr;
}

bool NodeGraph::describeExposed(int node, int input, const std::string& label, float minimum, float maximum) {
    for (ExposedInput& entry : exposedList) {
        if (entry.node != node || entry.input != input) continue;
        entry.label = label;
        entry.minimum = minimum;
        entry.maximum = maximum;
        return true;
    }
    return false;
}

bool NodeGraph::setExposed(int node, int input, bool exposed) {
    const Node* target = find(node);
    if (target == nullptr || input < 0 || input >= static_cast<int>(target->values.size())) return false;
    const auto it = std::find_if(exposedList.begin(), exposedList.end(), [&](const ExposedInput& entry) {
        return entry.node == node && entry.input == input;
    });
    if (exposed && it == exposedList.end()) exposedList.push_back({node, input, {}, 0.0f, 0.0f});
    else if (!exposed && it != exposedList.end()) exposedList.erase(it);
    return true;
}

std::vector<int> NodeGraph::topologicalOrder() const {
    // Kahn: giriş bağlantısı kalmayanlar sırayla çıkar; eşitlikte kimlik sırası (kararlı kod).
    std::map<int, int> incoming;
    for (const Node& node : nodeList) incoming[node.id] = 0;
    for (const NodeLink& link : linkList) ++incoming[link.toNode];

    std::vector<int> ready;
    for (const auto& [id, count] : incoming) if (count == 0) ready.push_back(id);
    std::vector<int> order;
    while (!ready.empty()) {
        std::sort(ready.begin(), ready.end(), std::greater<>());
        const int current = ready.back();
        ready.pop_back();
        order.push_back(current);
        for (const NodeLink& link : linkList) {
            if (link.fromNode == current && --incoming[link.toNode] == 0) ready.push_back(link.toNode);
        }
    }
    return order;
}

std::uint64_t NodeGraph::structureHash() const {
    std::uint64_t hash = 1469598103934665603ULL;
    std::vector<const Node*> sorted;
    for (const Node& node : nodeList) sorted.push_back(&node);
    std::sort(sorted.begin(), sorted.end(), [](const Node* a, const Node* b) { return a->id < b->id; });
    for (const Node* node : sorted) {
        mix(hash, static_cast<std::uint64_t>(node->id));
        mixText(hash, node->type);
    }
    std::vector<NodeLink> links = linkList;
    std::sort(links.begin(), links.end(), [](const NodeLink& a, const NodeLink& b) {
        return a.toNode != b.toNode ? a.toNode < b.toNode : a.toPort < b.toPort;
    });
    for (const NodeLink& link : links) {
        mix(hash, static_cast<std::uint64_t>(link.fromNode));
        mix(hash, static_cast<std::uint64_t>(link.fromPort));
        mix(hash, static_cast<std::uint64_t>(link.toNode));
        mix(hash, static_cast<std::uint64_t>(link.toPort));
    }
    return hash;
}

} // namespace Knode
