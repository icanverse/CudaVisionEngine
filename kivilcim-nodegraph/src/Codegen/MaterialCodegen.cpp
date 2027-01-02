#include "Codegen/MaterialCodegen.h"

#include "GraphBody.h"

namespace Knode {

GeneratedMaterial MaterialCodegen::generate(const NodeGraph& graph) {
    GeneratedMaterial material;
    GraphBody graphBody = GraphBody::generate(graph);
    material.parameters = std::move(graphBody.parameters);
    material.parameterCount = graphBody.parameterCount;

    std::string& source = material.source;
    source += "// Kıvılcım materyal grafiği (üretildi, elle düzenlemeyin). Ad girmez: yalnızca yapıya bağlı.\n";
    source += std::string("#include \"") + LIBRARY_HEADER + "\"\n\n";
    source += "__device__ KnodeResult knodeEvaluate(const KnodeSurface& s, const float* p, float time, int probe) {\n";
    source += "    (void)s; (void)p; (void)time;\n";
    source += graphBody.body;
    source += "    switch (probe) {\n" + graphBody.probes + "        default: break;\n    }\n";
    source += "    return kn_output(kn_splat(0.8f), kn_splat(0.0f), 1.0f);   // çıkış yoksa\n";
    source += "}\n\n";
    source += std::string("#include \"") + KERNELS_HEADER + "\"\n";
    material.sourceHash = GraphBody::hash(source);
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
