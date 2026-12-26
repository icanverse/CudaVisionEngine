#ifndef KIVILCIM_UI_LAYERS_FONTPREVIEWS_H
#define KIVILCIM_UI_LAYERS_FONTPREVIEWS_H

#include "Text/FontCatalog.h"
#include "Text/TextRasterizer.h"
#include "imgui.h"

#include <memory>
#include <string>
#include <unordered_map>

namespace Kui {

    // Font listesinde her ailenin adı kendi yazı tipiyle. Yalnızca görünen satırlar çizilir, karede birkaç tane
    // (font dosyası okumak listeyi takmasın); hazır olana kadar ve adını yazamayan ailelerde (sembol fontları)
    // arayüz fontu kullanılır. Dokular program boyunca kalır.
    class FontPreviews {
    public:
        // Karenin çizim süresini sıfırlar; listeyi çizmeden önce çağrılır.
        void beginFrame();
        // Adı left'ten başlayarak centerY'ye ortalı çizer.
        void draw(ImDrawList* drawList, const Kutil::FontFamily& family, float left, float centerY, ImU32 color);

    private:
        static constexpr double FRAME_SECONDS = 0.006;
        static constexpr int FONTS_IN_MEMORY = 24;      // rasterleştirici okuduğu dosyaları tutar; bu kadarda bir boşalır
        static constexpr int PADDING = 3;               // kutudan taşan harfler için (piksel)

        struct Preview {
            unsigned int texture = 0;                   // 0: arayüz fontuyla
            int width = 0;
            int height = 0;
        };

        std::unordered_map<std::string, Preview> previews;
        std::unique_ptr<Kutil::TextRasterizer> rasterizer;
        int fontsLoaded = 0;
        int pixelSize = 0;
        double deadline = 0.0;

        Preview create(const Kutil::FontFamily& family);
    };

} // namespace Kui

#endif // KIVILCIM_UI_LAYERS_FONTPREVIEWS_H
