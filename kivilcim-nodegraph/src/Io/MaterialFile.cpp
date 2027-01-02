#include "Io/MaterialFile.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

namespace Knode {

namespace {

std::filesystem::path fromUtf8(const std::string& text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

std::string number(float value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.6g", value);
    return text;
}

} // namespace

const char* MaterialFile::contextId(GraphContext context) {
    switch (context) {
        case GraphContext::IMAGE:     return "gorsel";
        case GraphContext::BACKGROUND: return "arayuz";
        case GraphContext::TRANSITION: return "gecis";
        default:                      return "yuzey";
    }
}

std::string MaterialFile::write(const NodeGraph& graph) {
    std::string out = "# Kıvılcım materyal grafiği\n";
    out += "MATERIAL " + std::to_string(VERSION) + "\n";
    out += "NAME " + graph.name + "\n";
    out += std::string("CONTEXT ") + contextId(graph.context) + "\n";
    if (graph.context == GraphContext::TRANSITION) out += "DURATION " + number(graph.duration) + "\n";
    out += "\n";

    for (const Node& node : graph.nodes()) {
        out += "NODE " + std::to_string(node.id) + " " + node.type + " " + number(node.x) + " " + number(node.y) + "\n";
        const NodeDefinition* definition = node.definition();
        for (std::size_t i = 0; i < definition->inputs.size() && i < node.values.size(); ++i) {
            const PortDefinition& port = definition->inputs[i];
            if (graph.linkInto(node.id, static_cast<int>(i)) != nullptr) continue;
            if (node.values[i] == port.defaultValue) continue;
            out += "VALUE " + std::to_string(node.id) + " " + port.id + " " + number(node.values[i].x);
            if (port.type != PortType::NUMBER) out += " " + number(node.values[i].y) + " " + number(node.values[i].z);
            out += "\n";
        }
    }
    if (!graph.links().empty()) out += "\n";
    for (const NodeLink& link : graph.links()) {
        const Node* from = graph.find(link.fromNode);
        const Node* to = graph.find(link.toNode);
        out += "LINK " + std::to_string(link.fromNode) + " " + from->definition()->outputs[link.fromPort].id + " " +
               std::to_string(link.toNode) + " " + to->definition()->inputs[link.toPort].id + "\n";
    }
    if (!graph.exposed().empty()) out += "\n";
    for (const ExposedInput& exposed : graph.exposed()) {
        const Node* node = graph.find(exposed.node);
        if (node == nullptr) continue;
        out += "EXPOSE " + std::to_string(exposed.node) + " " + node->definition()->inputs[exposed.input].id;
        if (!exposed.label.empty() || exposed.maximum > exposed.minimum) {
            out += " " + number(exposed.minimum) + " " + number(exposed.maximum) + (exposed.label.empty() ? "" : " " + exposed.label);
        }
        out += "\n";
    }
    return out;
}

bool MaterialFile::read(const std::string& text, NodeGraph& graph, std::vector<std::string>& errors) {
    // Yeni grafik çıkışla başlar; dosyada çıkış varsa kimliği ve konumu ondan alınır.
    NodeGraph result;
    bool headerSeen = false;

    struct PendingNode { int lineNumber; int id; std::string type; float x; float y; };
    std::vector<PendingNode> nodes;

    struct PendingLink { int lineNumber; int from; std::string fromPort; int to; std::string toPort; };
    std::vector<PendingLink> links;
    struct PendingValue { int lineNumber; int node; std::string port; float v[3]; int count; };
    std::vector<PendingValue> values;
    struct PendingExpose { int lineNumber; int node; std::string port; std::string label; float minimum = 0.0f; float maximum = 0.0f; };
    std::vector<PendingExpose> exposes;

    std::istringstream stream(text);
    std::string line;
    int lineNumber = 0;
    while (std::getline(stream, line)) {
        ++lineNumber;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') continue;

        std::istringstream words(line.substr(first));
        std::string key;
        words >> key;
        const auto warn = [&](const std::string& message) { errors.push_back(std::to_string(lineNumber) + ". satır: " + message); };

        if (key == "MATERIAL") {
            int version = 0;
            words >> version;
            if (version != VERSION) {
                errors.push_back("Desteklenmeyen materyal sürümü: " + std::to_string(version));
                return false;
            }
            headerSeen = true;
        } else if (key == "NAME") {
            std::string name;
            std::getline(words, name);
            const std::size_t start = name.find_first_not_of(" \t");
            result.name = start == std::string::npos ? "" : name.substr(start);
        } else if (key == "CONTEXT") {
            std::string id;
            words >> id;
            if (id == "gorsel") result.context = GraphContext::IMAGE;
            else if (id == "arayuz") result.context = GraphContext::BACKGROUND;
            else if (id == "gecis") result.context = GraphContext::TRANSITION;
            else if (id == "yuzey") result.context = GraphContext::SURFACE;
            else warn("bilinmeyen bağlam '" + id + "'");
        } else if (key == "DURATION") {
            float seconds = 0.0f;
            if (words >> seconds && seconds >= 0.1f && seconds <= 10.0f) result.duration = seconds;
            else warn("süre 0.1 ile 10 saniye arasında olmalı");
        } else if (key == "NODE") {
            PendingNode node{lineNumber, 0, {}, 0.0f, 0.0f};
            if (!(words >> node.id >> node.type >> node.x >> node.y)) { warn("NODE eksik"); continue; }
            if (NodeCatalog::find(node.type) == nullptr) { warn("bilinmeyen düğüm türü '" + node.type + "'"); continue; }
            if (node.id <= 0) { warn("geçersiz düğüm kimliği"); continue; }
            nodes.push_back(node);
        } else if (key == "VALUE") {
            PendingValue value{lineNumber, 0, {}, {0, 0, 0}, 0};
            if (!(words >> value.node >> value.port)) { warn("VALUE eksik"); continue; }
            while (value.count < 3 && (words >> value.v[value.count])) ++value.count;
            if (value.count == 0) { warn("VALUE değeri yok"); continue; }
            values.push_back(value);
        } else if (key == "EXPOSE") {
            PendingExpose expose{lineNumber, 0, {}, {}};
            if (!(words >> expose.node >> expose.port)) { warn("EXPOSE eksik"); continue; }
            if (words >> expose.minimum >> expose.maximum) {   // isteğe bağlı: en az, en çok, ad
                std::getline(words, expose.label);
                const std::size_t start = expose.label.find_first_not_of(" \t");
                expose.label = start == std::string::npos ? "" : expose.label.substr(start);
            }
            exposes.push_back(expose);
        } else if (key == "LINK") {
            PendingLink link{lineNumber, 0, {}, 0, {}};
            if (!(words >> link.from >> link.fromPort >> link.to >> link.toPort)) { warn("LINK eksik"); continue; }
            links.push_back(link);
        } else {
            warn("bilinmeyen satır '" + key + "'");
        }
    }
    if (!headerSeen) {
        errors.push_back("MATERIAL satırı yok: materyal dosyası değil.");
        return false;
    }

    // Düğümler: önce çıkışın kimliği belirlenir (yeni grafiğin çıkışı dosyadakine taşınır;
    // dosyada yoksa kimlikler çakışmasın diye en büyük kimliğin üstüne).
    int outputLine = -1;
    int largestId = 0;
    for (const PendingNode& node : nodes) {
        largestId = std::max(largestId, node.id);
        if (node.type == OUTPUT_NODE) {
            if (outputLine >= 0) { errors.push_back(std::to_string(node.lineNumber) + ". satır: ikinci materyal çıkışı atlandı"); continue; }
            outputLine = node.lineNumber;
            result.replaceOutput(node.id, node.x, node.y);
        }
    }
    if (outputLine < 0) {
        const Node* output = result.outputNode();
        result.replaceOutput(largestId + 1, output->x, output->y);
    }
    for (const PendingNode& node : nodes) {
        if (node.type == OUTPUT_NODE) continue;
        if (result.addNodeWithId(node.id, node.type, node.x, node.y) == nullptr) {
            errors.push_back(std::to_string(node.lineNumber) + ". satır: tekrar eden düğüm kimliği " + std::to_string(node.id));
        }
    }

    for (const PendingValue& value : values) {
        Node* node = result.find(value.node);
        const int input = node != nullptr ? node->definition()->inputIndex(value.port) : -1;
        if (input < 0) {
            errors.push_back(std::to_string(value.lineNumber) + ". satır: '" + value.port + "' girişi bulunamadı");
            continue;
        }
        NodeValue v{value.v[0], value.count > 1 ? value.v[1] : value.v[0], value.count > 2 ? value.v[2] : value.v[0]};
        result.setValue(value.node, input, v);
    }
    for (const PendingLink& link : links) {
        const Node* from = result.find(link.from);
        const Node* to = result.find(link.to);
        const int output = from != nullptr ? from->definition()->outputIndex(link.fromPort) : -1;
        const int input = to != nullptr ? to->definition()->inputIndex(link.toPort) : -1;
        std::string error;
        if (output < 0 || input < 0) error = "bağlantı ucu bulunamadı";
        else result.connect(link.from, output, link.to, input, &error);
        if (!error.empty()) errors.push_back(std::to_string(link.lineNumber) + ". satır: " + error);
    }
    for (const PendingExpose& expose : exposes) {
        const Node* node = result.find(expose.node);
        const int input = node != nullptr ? node->definition()->inputIndex(expose.port) : -1;
        if (input < 0) {
            errors.push_back(std::to_string(expose.lineNumber) + ". satır: açılacak giriş bulunamadı");
            continue;
        }
        result.setExposed(expose.node, input, true);
        result.describeExposed(expose.node, input, expose.label, expose.minimum, expose.maximum);
    }
    graph = std::move(result);
    return true;
}

bool MaterialFile::save(const NodeGraph& graph, const std::string& pathUtf8, std::string& error) {
    std::ofstream file(fromUtf8(pathUtf8), std::ios::binary | std::ios::trunc);
    if (!file) {
        error = "dosya yazılamadı";
        return false;
    }
    const std::string text = write(graph);
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(file);
}

bool MaterialFile::load(const std::string& pathUtf8, NodeGraph& graph, std::vector<std::string>& errors) {
    std::ifstream file(fromUtf8(pathUtf8), std::ios::binary);
    if (!file) {
        errors.push_back("dosya açılamadı");
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return read(text, graph, errors);
}

} // namespace Knode
