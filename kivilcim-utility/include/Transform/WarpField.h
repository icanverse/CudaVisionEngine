#ifndef KIVILCIM_UTILITY_TRANSFORM_WARPFIELD_H
#define KIVILCIM_UTILITY_TRANSFORM_WARPFIELD_H

#include "Roi/RoiPolygon.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace Kutil {

    enum class WarpBrushMode {
        PUSH = 0,       // fırçayla birlikte sürükler
        BLOAT = 1,      // merkezden dışa şişirir
        PINCH = 2,      // merkeze büzer
        TWIRL = 3,      // merkezin çevresinde döndürür (güç eksiyse ters yöne)
        RESTORE = 4     // kaymayı siler
    };

    struct WarpBrush {
        WarpBrushMode mode = WarpBrushMode::PUSH;
        float radius = 0.1f;        // görüntünün uzun kenarının oranı
        float strength = 1.0f;      // PUSH: 1'de görüntü fırçayı tam izler; ötekilerde adımın gücü
    };

    // Sıvılaştırma: her noktanın görüntüyü nereden okuyacağı (kayma), görüntüden bağımsız seyrek bir ızgarada.
    // Pikseller değişmez; alan boyuttan bağımsız olduğu için önizleme ve tam çözünürlük aynı sonucu verir.
    // Kaymalar uzun kenarın oranıdır, noktalar normalize (y aşağı), ilk satır üst kenar.
    class WarpField {
    public:
        static constexpr int LONG_SIDE = 512;

        WarpField() = default;
        WarpField(int imageWidth, int imageHeight);

        // Bir fırça adımı. move: PUSH'ta imlecin bu adımdaki hareketi (normalize). limit: noktanın ne kadar
        // etkileneceği (0-1, ör. seçim); boşsa her yer.
        void apply(const WarpBrush& brush, const RoiPoint& center, const RoiPoint& move, const std::function<float(const RoiPoint&)>& limit = {});

        // Noktanın görüntüyü okuduğu yer (normalize).
        [[nodiscard]] RoiPoint source(const RoiPoint& point) const;
        [[nodiscard]] bool isIdentity() const;

        [[nodiscard]] int getWidth() const { return width; }
        [[nodiscard]] int getHeight() const { return height; }
        [[nodiscard]] const std::vector<float>& getOffsets() const { return offsets; }   // hücre başına x, y
        // Her değişiklikte yeni sayı; farklı alanların sürümleri çakışmaz.
        [[nodiscard]] std::uint64_t getRevision() const { return revision; }

        // Proje dosyası: tek satırlık metin (boş yerler yer tutmaz).
        [[nodiscard]] std::string encode() const;
        static bool decode(const std::string& text, WarpField& out);

    private:
        int width = 0;
        int height = 0;
        float scaleX = 1.0f;        // normalize → uzun kenar oranı
        float scaleY = 1.0f;
        std::uint64_t revision = 0;
        std::vector<float> offsets;

        void sampleAt(const std::vector<float>& values, float x, float y, float& dx, float& dy) const;   // hücre uzayı
        void touch();
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TRANSFORM_WARPFIELD_H
