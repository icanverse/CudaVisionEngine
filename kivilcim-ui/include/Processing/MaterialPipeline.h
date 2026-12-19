#ifndef KIVILCIM_UI_PROCESSING_MATERIALPIPELINE_H
#define KIVILCIM_UI_PROCESSING_MATERIALPIPELINE_H

#include "Cuda/CudaBuffer.cuh"
#include "Data/WorkspaceStateData.h"
#include "Graph/NodeGraph.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

namespace Knode { class MaterialCompiler; struct GeneratedMaterial; }
namespace Kutil { class SelectionMask; }

namespace Kui {

    class LayerStack;

    // Materyal katmanlarının (LayerType::MATERIAL) sonucunu üretir.
    //
    // Her katmanın grafik kopyası (graphText) ayrıştırılır, dışarı açık değerleri
    // uygulanır ve kivilcim-nodegraph ile arka planda derlenir (katman başına bir
    // derleyici; yapı değişmedikçe yeniden derlenmez). Birleştirmede (AdjustmentPipeline)
    // katman, o ana kadarki birleşimden knodeImageLayer ile RGBA8 bir katman üretir:
    // renk = materyalin sonucu, alfa = materyalin opaklığı × maske. Sonra katmanın
    // opaklığı ve karışım moduyla piksel katmanı gibi birleştirilir.
    //
    // update() her kare çağrılır: derlemeyi ilerletir; sonucu etkileyen bir şey
    // (program hazır oldu, değer, maske, izdüşüm, derinlik) değişince içerik değişmiş
    // sayılır ve birleştirme yeniden çalışır.
    class MaterialPipeline {
    public:
        MaterialPipeline();
        ~MaterialPipeline();
        MaterialPipeline(const MaterialPipeline&) = delete;
        MaterialPipeline& operator=(const MaterialPipeline&) = delete;

        void update(const Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        void reset();

        // Birleştirme sırasında: d_composite (RGBA float, satır 0 alt kenar) girdisiyle
        // katmanın RGBA8 sonucunu üretir. Program henüz yoksa / hata: nullptr (katman atlanır).
        const unsigned char* render(const Kdata::Layer& layer, const float* d_composite, int width, int height,
                                    int originalWidth, const LayerStack& layerStack);

        // Katmanın durumu (Özellikler paneli): derleniyor / hata metni. Boş: hazır.
        [[nodiscard]] std::string status(int layerId) const;

        // Katmanın grafiği (dışarı açık değerler uygulanmış); yoksa nullptr.
        [[nodiscard]] const Knode::NodeGraph* graph(int layerId) const;

        // Grafik metnini ayrıştırır, katmanın değerlerini uygular.
        static bool parseGraph(const Kdata::MaterialLayerSettings& settings, Knode::NodeGraph& out, std::string* error = nullptr);

    private:
        struct Entry;
        std::unordered_map<int, std::unique_ptr<Entry>> entries;
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_MATERIALPIPELINE_H
