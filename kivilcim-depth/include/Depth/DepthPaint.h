#ifndef KIVILCIM_DEPTH_DEPTH_DEPTHPAINT_H
#define KIVILCIM_DEPTH_DEPTH_DEPTHPAINT_H

#include "Cuda/CudaBuffer.cuh"
#include "Depth/DepthMap.h"
#include "Roi/RoiPolygon.h"

#include <array>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <vector>

namespace Kdepth {

    enum class DepthBrushMode {
        RAISE,      // yaklaştırır (olduğu derinliğe ekler, biçimi korur)
        LOWER,      // uzaklaştırır
        SET,        // seçilen derinliğe götürür
        SMOOTH,     // geçişleri yumuşatır
        ERASE       // fırça düzeltmesini siler, alttaki derinlik döner
    };

    struct DepthBrush {
        DepthBrushMode mode = DepthBrushMode::RAISE;
        float radius = 40.0f;       // derinlik haritası pikseli
        float hardness = 0.4f;      // 0 yumuşak kenar .. 1 keskin kenar
        float strength = 0.5f;      // 0..1
        float depth = 0.6f;         // SET hedefi
        float edgeSnap = 0.6f;      // 0 kapalı .. 1: yalnızca imlecin altındaki renge çok benzeyen yer
    };

    // Fırça düzeltmesinin saklanan hâli: sonuç = (1 − ağırlık) · alttaki + kayma.
    // Değişmez; 64×64 karolar adımlar arasında paylaşılır (geri alma yalnızca boyanan karoları tutar).
    class DepthPaint {
    public:
        static constexpr int TILE = 64;
        struct Tile {
            std::array<std::uint16_t, TILE * TILE> weight{};
            std::array<std::uint16_t, TILE * TILE> offset{};
            bool operator==(const Tile&) const = default;
        };

        // Boş karolar nullptr'dır. previous ile aynı olan karo paylaşılır. Hiç boya yoksa nullptr döner.
        static std::shared_ptr<const DepthPaint> pack(const std::vector<float>& weight, const std::vector<float>& offset,
                                                      int width, int height, const DepthPaint* previous);
        void unpack(std::vector<float>& weight, std::vector<float>& offset) const;

        bool save(std::ostream& stream) const;
        static std::shared_ptr<const DepthPaint> load(std::istream& stream, int width, int height, bool& valid);

        [[nodiscard]] const std::vector<std::shared_ptr<const Tile>>& getTiles() const noexcept { return tiles; }

    private:
        int width = 0;
        int height = 0;
        std::vector<std::shared_ptr<const Tile>> tiles;
    };

    // Boyanın GPU tarafı: vuruşu işler ve sonucu üretir. Vuruş boyunca sonuç hep vuruşun başından hesaplanır:
    // aynı vuruşta üst üste geçmek etkiyi artırmaz, yeni vuruş artırır.
    class DepthPainter {
    public:
        void resize(int width, int height);
        // Saklanan boyayı yükler (nullptr: boya yok).
        void setPaint(const DepthPaint* paint);
        [[nodiscard]] bool hasPaint() const noexcept { return painted; }

        // out = under + boya
        void compose(const DepthMap& under, DepthMap& out) const;

        // rgb: çalışma görüntüsü (RGB float 0..1). Noktalar harita pikselindedir (satır 0 alt kenar).
        void begin(const DepthBrush& brush, const DepthMap& under, const DepthMap& current, const float* rgb);
        void stamp(const Kutil::RoiPoint& from, const Kutil::RoiPoint& to);
        void apply(const DepthMap& under, DepthMap& out);
        std::shared_ptr<const DepthPaint> end(const DepthPaint* previous);
        [[nodiscard]] bool isActive() const noexcept { return active; }

    private:
        using Buffer = Kivilcim::Core::Cuda::CudaBuffer<float>;
        Buffer weight, offset;              // güncel boya
        Buffer startWeight, startOffset;    // vuruşun başındaki
        Buffer coverage, blurred, scratch;
        DepthBrush brush;
        const float* rgb = nullptr;
        int width = 0;
        int height = 0;
        bool painted = false;
        bool active = false;

        [[nodiscard]] std::size_t count() const noexcept { return static_cast<std::size_t>(width) * height; }
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_DEPTHPAINT_H
