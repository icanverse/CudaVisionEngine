#ifndef KIVILCIM_UI_PROCESSING_SHAPEPIPELINE_H
#define KIVILCIM_UI_PROCESSING_SHAPEPIPELINE_H

#include "Data/WorkspaceStateData.h"
#include "Processing/LayerStack.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace Kui {

    // Şekil katmanlarının piksel halini üretir. İçerik değişince katman CPU'da yeniden çizilip yeni bir tampona
    // yüklenir; eski tampon geçmişte kalır. Hangi tamponun hangi içerik için üretildiği hatırlanır: geri al / yinele
    // yeniden çizim yapmaz (bkz. TextPipeline).
    class ShapePipeline {
    public:
        void update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, int projectWidth);
        void reset();

    private:
        static constexpr std::size_t MAX_REMEMBERED_BUFFERS = 256;

        std::vector<unsigned char> scratch;
        std::unordered_map<const void*, std::uint64_t> renderedBuffers;   // tampon → içerik özeti

        static std::uint64_t contentHash(const Kdata::ShapeContent& content, int width, int height);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_SHAPEPIPELINE_H
