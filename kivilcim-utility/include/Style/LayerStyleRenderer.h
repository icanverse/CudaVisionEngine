#ifndef KIVILCIM_UTILITY_STYLE_LAYERSTYLERENDERER_H
#define KIVILCIM_UTILITY_STYLE_LAYERSTYLERENDERER_H

#include "Cuda/CudaBuffer.cuh"
#include "Style/LayerStyle.h"

#include <array>

namespace Kutil {

    // Katman stillerini GPU'da üretir. Görüntüler düz alfalı RGBA float, satır 0 alt kenar. Görüntünün kenarı katmanın
    // kenarı sayılmaz: çerçeveyle kesilen konunun kesik yerinde çizgi ya da gölge oluşmaz.
    // Sıra: begin → shadow (altına bindirilir) → decorate (katmanın kendisi) → light (üstüne ışık eklenir).
    class LayerStyleRenderer {
    public:
        // layer: stilsiz katman. scale: proje pikselinden tampon pikseline. tube: çizgi katmanında çizginin
        // kalınlığı (proje pikseli; 0: neonun kendi değeri).
        void begin(const float* layer, int width, int height, const LayerStyles& styles, float scale, float tube = 0.0f);
        bool shadow(float* target);                     // gölge yoksa dokunmaz, false
        void decorate(float* layer);
        void light(float* target, float opacity, bool keepAlpha);   // dış ışıma, neon ve kenar ışığı; doğrusal ışıkta eklenir

        // Ayar katmanının alanı: beyaz, alfası maske (mask nullptr: her yer).
        static void areaFromMask(const unsigned char* mask, float* rgba, int width, int height);
        // Maskeyi yumuşatır (sigma: piksel), istenirse tersine çevirir. source ve target ayrı tamponlardır.
        void softenMask(const unsigned char* source, unsigned char* target, int width, int height, float sigma, bool invert);

    private:
        using Buffer = Kivilcim::Core::Cuda::CudaBuffer<float>;

        LayerStyles styles;
        int width = 0;
        int height = 0;
        float scale = 1.0f;
        float tubeWidth = 0.0f;     // tampon pikseli

        Buffer alpha;               // stilsiz katmanın alfası
        Buffer distance;            // kenara işaretli uzaklık (dışarısı artı); yalnızca gerekince
        Buffer tube;                // neon borusunun kapsaması
        Buffer field;               // bulanık ara sonuç
        Buffer glow;                // toplanan neon ışığı
        Buffer seeds[2];
        Buffer levels[2];           // küçültülmüş görüntüler
        Buffer work;

        void blur(const Buffer& source, Buffer& result, float sigma);
        void measureDistance(float range);
        [[nodiscard]] std::size_t count() const { return static_cast<std::size_t>(width) * height; }
        static void fit(Buffer& buffer, std::size_t size);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_STYLE_LAYERSTYLERENDERER_H
