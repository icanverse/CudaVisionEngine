#ifndef KIVILCIM_NODEGRAPH_RUNTIME_MATERIALPROGRAM_H
#define KIVILCIM_NODEGRAPH_RUNTIME_MATERIALPROGRAM_H

#include <memory>
#include <string>
#include <vector>

namespace Knode {

    // Önizleme şekilleri
    enum class PreviewShape { SPHERE = 0, CUBE = 1, PLANE = 2 };

    // Derlenmiş bir materyal: CUDA modülü ve bağlam çekirdekleri (sürücü API).
    // Yükleme ve çağrılar CUDA bağlamı olan iş parçacığında yapılır (çalışma zamanı
    // API'sinin birincil bağlamı). Başlık CUDA tipi içermez: tamponlar float*
    // (RGBA = 4 float), akış void* (cudaStream_t) olarak verilir.
    class MaterialProgram {
    public:
        ~MaterialProgram();
        MaterialProgram(const MaterialProgram&) = delete;
        MaterialProgram& operator=(const MaterialProgram&) = delete;

        // CUBIN ya da PTX'ten yükler. Hata: nullptr + error.
        [[nodiscard]] static std::unique_ptr<MaterialProgram> load(const std::vector<char>& binary, std::string& error);

        // Editör önizlemesi: d_rgba width × height RGBA, üst satır önce; nesnenin
        // dışı saydam. angle: y ekseni dönüşü (radyan).
        bool preview(float* d_rgba, int width, int height, const float* d_parameters, float time, int probe,
                     PreviewShape shape, float angle, void* stream, std::string& error) const;

        // Görsel bağlamı: RGBA (0-1), satır 0 alt kenar; d_depth: fiziksel katman ya da nullptr.
        bool image(const float* d_inRgba, float* d_outRgba, int width, int height, const float* d_depth, int depthWidth,
                   int depthHeight, float relief, const float* d_parameters, float time, int probe, void* stream,
                   std::string& error) const;

        // Materyal katmanı: d_inRgba birleşim (RGBA float, satır 0 alt kenar), d_outRgba8 katman
        // (RGBA8; alfa = opaklık × maske). d_mask (bayt, 255 = içeride) ve d_depth nullptr olabilir.
        struct LayerMapping {
            float relief = 0.06f;
            float scale = 1.0f;
            float rotation = 0.0f;          // radyan
            float offsetX = 0.0f;           // görüntü genişliği / yüksekliği cinsinden
            float offsetY = 0.0f;
        };
        bool imageLayer(const float* d_inRgba, unsigned char* d_outRgba8, int width, int height, const unsigned char* d_mask,
                        const float* d_depth, int depthWidth, int depthHeight, const LayerMapping& mapping,
                        const float* d_parameters, float time, int probe, void* stream, std::string& error) const;

        // 3D bağlamı: d_surfaces KnodeSurface dizisi (KnodeLibrary.cuh), d_outRgba count × 4.
        bool surface(const void* d_surfaces, float* d_outRgba, int count, const float* d_parameters, float time, int probe,
                     void* stream, std::string& error) const;

    private:
        MaterialProgram() = default;

        void* module = nullptr;            // CUmodule
        void* previewKernel = nullptr;     // CUfunction
        void* imageKernel = nullptr;
        void* imageLayerKernel = nullptr;
        void* surfaceKernel = nullptr;
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_RUNTIME_MATERIALPROGRAM_H
