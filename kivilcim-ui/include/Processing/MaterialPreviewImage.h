#ifndef KIVILCIM_UI_PROCESSING_MATERIALPREVIEWIMAGE_H
#define KIVILCIM_UI_PROCESSING_MATERIALPREVIEWIMAGE_H

#include "Cuda/CudaBuffer.cuh"

#include <memory>
#include <string>
#include <vector>

class CudaDynamicTexture;
namespace Knode { class MaterialProgram; }

namespace Kui {

    class AdjustmentPipeline;

    // Materyalleri kullanıcının kendi görselinde önizlemek için görüntünün küçük kopyası
    // (materyal galerisi ve materyal grafiği). capture() bir kez çağrılır; render() küçük
    // kopyaya materyali uygular ve dokuya yazar (satır 0 alt kenar, düz izdüşüm).
    class MaterialPreviewImage {
    public:
        // backgroundOnly: yalnızca arka plan (var olan bir materyal katmanı değiştirilirken
        // birleşimde materyalin kendisi de bulunur).
        bool capture(const AdjustmentPipeline& pipeline, int maxSide, bool backgroundOnly);
        void release();

        bool render(const Knode::MaterialProgram& program, const std::vector<float>& parameters, float time,
                    std::unique_ptr<CudaDynamicTexture>& texture, std::string& error);

        [[nodiscard]] bool empty() const { return hostSource.empty(); }
        [[nodiscard]] int getWidth() const { return width; }
        [[nodiscard]] int getHeight() const { return height; }

    private:
        int width = 0;
        int height = 0;
        std::vector<float> hostSource;                              // RGBA
        std::vector<float> hostResult;
        std::vector<unsigned char> hostLayer;
        Kivilcim::Core::Cuda::CudaBuffer<float> source;
        Kivilcim::Core::Cuda::CudaBuffer<float> result;
        Kivilcim::Core::Cuda::CudaBuffer<float> parameterBuffer;
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> layer;     // RGBA8 materyal sonucu
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_MATERIALPREVIEWIMAGE_H
