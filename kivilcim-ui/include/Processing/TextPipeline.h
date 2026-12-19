#ifndef KIVILCIM_UI_PROCESSING_TEXTPIPELINE_H
#define KIVILCIM_UI_PROCESSING_TEXTPIPELINE_H

#include "Data/WorkspaceStateData.h"
#include "Processing/LayerStack.h"
#include "Text/TextRasterizer.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace Kui {

    // Metin katmanlarının piksel halini üretir. İçerik (metin, konum, boyut,
    // renk, hizalama, biçim) değişince katman CPU'da rasterleştirilir ve yeni
    // bir tampona yüklenir (LayerStack::replacePixels); eski tampon geçmişte kalır.
    //
    // Hangi tamponun hangi içerik için üretildiği hatırlanır: geri al / yinele
    // tamponu o adımın tamponuna döndürdüğünde yeniden çizim yapılmaz (aksi halde
    // yeni tampon yeni bir geçmiş adımı sayılır ve yinele dalı silinirdi).
    class TextPipeline {
    public:
        void update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, int projectWidth);
        void reset();

    private:
        static constexpr std::size_t MAX_REMEMBERED_BUFFERS = 256;

        Kutil::TextRasterizer rasterizer;
        std::vector<unsigned char> scratch;
        std::unordered_map<const void*, std::uint64_t> renderedBuffers;   // tampon → içerik özeti

        static std::uint64_t contentHash(const Kdata::TextContent& content, int width, int height);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_TEXTPIPELINE_H
