#include "Codegen/TransitionCodegen.h"

#include "GraphBody.h"
#include "Io/MaterialFile.h"
#include "Runtime/EmbeddedSources.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace Knode {

namespace {

std::string number(float value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.9g", std::isfinite(value) ? value : 0.0f);
    return text;
}

std::string literal(float value) {
    std::string text = number(value);
    if (text.find_first_of(".e") == std::string::npos) text += ".0";
    return "(" + text + "f)";
}

std::string quoted(const std::string& text) {
    std::string result = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') result += '\\';
        result += c == '\n' || c == '\r' ? ' ' : c;
    }
    return result + "\"";
}

std::string source(const GraphBody& graph, bool preview) {
    std::string out = "// Kıvılcım geçiş grafiği (üretildi, elle düzenlemeyin).\n"
                      "#define KN_TRANSITION 1\n"
                      "// Bükülen UV kareden taşarsa sayfa kenardan aynalanır: köşelerde siyah boşluk kalmaz.\n"
                      "__device__ float knodeMirror(float x) {\n"
                      "    if (x >= 0.0f && x <= 1.0f) return x;\n"
                      "    const float m = fabsf(x) - 2.0f * floorf(fabsf(x) * 0.5f);\n"
                      "    return m > 1.0f ? 2.0f - m : m;\n"
                      "}\n"
                      "#define KN_PAGE_FROM(uv) kvFrom(t, knodeMirror((uv).x), knodeMirror((uv).y))\n"
                      "#define KN_PAGE_TO(uv) kvTo(t, knodeMirror((uv).x), knodeMirror((uv).y))\n"
                      "#define KN_PROGRESS t.progress\n"
                      "#define KN_DIRECTION kn_f3(kvDirection(t).x, kvDirection(t).y, 0.0f)\n"
                      "#define KN_ASPECT (static_cast<float>(t.width) / t.height)\n\n";
    out += EmbeddedSources::library();
    out += "\n__device__ KnodeResult knodeEvaluate(const KvTransition& t, const KnodeSurface& s, const float* p, float time, int probe) {\n"
           "    (void)t; (void)s; (void)p; (void)time;\n";
    out += graph.body;
    out += "    switch (probe) {\n" + graph.probes + "        default: break;\n    }\n"
           "    return kn_output(kn_splat(0.0f), kn_splat(0.0f), 0.0f);\n}\n\n";
    out += std::string("extern \"C\" __global__ void ") + TransitionCodegen::ENTRY + "(KvTransition t, KvParams params) {\n"
           "    int x, y; float u, v;\n"
           "    if (!kvPixel(t, x, y, u, v)) return;\n";
    out += preview ? "    const int probe = static_cast<int>(params.values[0]);\n    const float* p = params.tables;\n"
                   : "    const int probe = -1;\n    const float* p = params.values;\n";
    out += "    if (probe < 0 && (t.progress <= 0.0f || t.progress >= 1.0f)) {\n"
           "        kvStore(t, x, y, t.progress <= 0.0f ? kvFrom(t, u, v) : kvTo(t, u, v));\n"
           "        return;\n"
           "    }\n"
           "    KnodeSurface s;\n"
           "    s.uv = make_float2(u, v);\n"
           "    s.position = make_float3(u * KN_ASPECT, v, 0.0f);\n"
           "    s.normal = make_float3(0.0f, 0.0f, 1.0f);\n"
           "    s.view = make_float3(0.0f, 0.0f, 1.0f);\n"
           "    s.objectPosition = make_float3(0.5f * KN_ASPECT, 0.5f, 0.0f);\n"
           "    s.inputColor = make_float3(0.5f, 0.5f, 0.5f);\n"
           "    s.depth = 0.0f;\n"
           "    s.light = 1.0f;\n"
           "    const KnodeResult r = knodeEvaluate(t, s, p, t.seconds, probe);\n"
           "    if (r.raw) {\n"
           "        kvStore(t, x, y, r.color);\n"
           "        return;\n"
           "    }\n"
           "    float3 color = kn_add(r.color, r.emission);\n"
           "    if (r.opacity < 1.0f) color = kvMix(kvMix(kvFrom(t, u, v), kvTo(t, u, v), kvSmooth(0.0f, 1.0f, t.progress)), color, r.opacity);\n"
           "    kvStore(t, x, y, make_float3(kvClamp01(color.x), kvClamp01(color.y), kvClamp01(color.z)));\n"
           "}\n";
    return out;
}

// Ayar olabilecek açık girişler: bağlantısız sayılar.
std::vector<ExposedInput> settings(const NodeGraph& graph) {
    std::vector<ExposedInput> list;
    for (const ExposedInput& exposed : graph.exposed()) {
        const Node* node = graph.find(exposed.node);
        const NodeDefinition* definition = node != nullptr ? node->definition() : nullptr;
        if (definition == nullptr || definition->inputs[exposed.input].type != PortType::NUMBER) continue;
        if (graph.linkInto(exposed.node, exposed.input) != nullptr) continue;
        if (static_cast<int>(list.size()) < TransitionCodegen::MAX_PARAMETERS) list.push_back(exposed);
    }
    return list;
}

std::string settingKey(const PortDefinition& port, int node) {
    std::string key;
    for (const char c : std::string(port.id)) key += c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    return key + "_" + std::to_string(node);
}

} // namespace

GeneratedMaterial TransitionCodegen::preview(const NodeGraph& graph) {
    GraphBody body = GraphBody::generate(graph);
    GeneratedMaterial material;
    material.source = source(body, true);
    material.parameters = std::move(body.parameters);
    material.parameterCount = body.parameterCount;
    material.sourceHash = GraphBody::hash(material.source);
    return material;
}

bool TransitionCodegen::directional(const NodeGraph& graph) {
    return std::any_of(graph.nodes().begin(), graph.nodes().end(), [](const Node& node) { return node.type == "yon"; });
}

TransitionCodegen::Package TransitionCodegen::package(const NodeGraph& graph, const std::string& pluginId, const std::string& publisher) {
    const std::vector<ExposedInput> exposed = settings(graph);
    const GraphBody body = GraphBody::generate(graph, [&](const Node& node, int input) {
        for (std::size_t i = 0; i < exposed.size(); ++i) {
            if (exposed[i].node == node.id && exposed[i].input == input) return "p[" + std::to_string(i) + "]";
        }
        const NodeValue& value = node.values[input];
        if (node.definition()->inputs[input].type == PortType::NUMBER) return literal(value.x);
        return "kn_f3(" + literal(value.x) + ", " + literal(value.y) + ", " + literal(value.z) + ")";
    });

    const std::string name = graph.name.empty() ? "Geçiş" : graph.name;
    Package result;
    result.kernel = source(body, false);
    result.graph = MaterialFile::write(graph);
    std::string& manifest = result.manifest;
    manifest = "KVLCM_EKLENTI 1\nKIMLIK " + pluginId + "\nAD " + quoted(name) + "\n"
               "ACIKLAMA \"Düğüm editöründe hazırlanan sayfa geçişi\" \"Page transition made in the node editor\"\n"
               "SURUM 1.0.0\nMOTOR_API 1\nKADEME cekirdek\nARKA_UC cuda\n";
    if (!publisher.empty()) manifest += "YAYINCI " + quoted(publisher) + "\n";
    manifest += std::string("\nGECIS gecis ") + quoted(name) + "\n  KAYNAK " + KERNEL_FILE + "\n  GIRIS " + ENTRY + "\n  SURE " +
                number(std::clamp(graph.duration, 0.1f, 10.0f)) + "\n";
    if (directional(graph)) manifest += "  YONLU\n";
    for (const ExposedInput& setting : exposed) {
        const Node& node = *graph.find(setting.node);
        const PortDefinition& port = node.definition()->inputs[setting.input];
        const float value = node.values[setting.input].x;
        float low = setting.minimum, high = setting.maximum;
        if (!(high > low)) { low = port.minimum; high = port.maximum; }
        if (!(high > low)) { low = std::min(0.0f, value * 2.0f); high = std::max(1.0f, value * 2.0f); }
        low = std::min(low, value);
        high = std::max(high, value);
        const bool named = !setting.label.empty();
        manifest += "  PARAMETRE " + settingKey(port, node.id) + " " + quoted(named ? setting.label : port.turkish) + " " +
                    quoted(named ? setting.label : port.english) + " " + number(value) + " " + number(low) + " " + number(high) +
                    " \"" + (high - low > 20.0f ? "%.0f" : "%.2f") + "\"\n";
    }
    manifest += "SON\n";
    return result;
}

} // namespace Knode
