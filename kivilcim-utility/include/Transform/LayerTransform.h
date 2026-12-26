#ifndef KIVILCIM_UTILITY_TRANSFORM_LAYERTRANSFORM_H
#define KIVILCIM_UTILITY_TRANSFORM_LAYERTRANSFORM_H

#include "Roi/RoiPolygon.h"

#include <array>
#include <cstdint>
#include <vector>

namespace Kutil {

    // Bükme: kutunun üstüne serilmiş 4×4 denetim noktalı Bézier yüzeyi. Noktalar normalize (0-1, y aşağı), satır satır
    // yukarıdan aşağıya; etkisizken kutuyu eşit böler. Kutunun dışı yüzeyin teğetiyle uzatılır, içerik kaybolmaz.
    struct WarpMesh {
        static constexpr int SIDE = 4;

        bool active = false;
        float left = 0.0f;
        float top = 0.0f;
        float right = 1.0f;
        float bottom = 1.0f;
        std::array<RoiPoint, SIDE * SIDE> points{};

        // Kutuyu kurar ve noktaları etkisiz yerine koyar.
        void reset(float newLeft, float newTop, float newRight, float newBottom);
        [[nodiscard]] RoiPoint restPoint(int index) const;       // noktanın etkisiz yeri
        [[nodiscard]] bool isNeutral() const;
        bool operator==(const WarpMesh&) const;
    };

    // Hazır bükmeler. Numaralar menü sırasıdır, kaydedilmez (kayda noktalar yazılır).
    enum class WarpPreset { ARC = 0, ARCH, WAVE, BULGE, PINCH, FLAG, TWIST };

    // Tahribatsız katman dönüşümü: önce bükme, sonra dayanak noktası çevresinde ölçek ve döndürme, sonra kaydırma.
    // Birimler normalize (katman / tuval genişliği ve yüksekliği); döndürme derece, ekranda saat yönünde.
    struct LayerTransform {
        float posX = 0.0f;
        float posY = 0.0f;
        float scaleX = 1.0f;            // eksi değer aynalar
        float scaleY = 1.0f;
        float rotation = 0.0f;
        float pivotX = 0.5f;
        float pivotY = 0.5f;
        WarpMesh warp;

        [[nodiscard]] bool isIdentity() const;
        [[nodiscard]] bool isWarped() const { return warp.active && !warp.isNeutral(); }
        bool operator==(const LayerTransform&) const;

        // amount -1 … 1. Kutu, dönüşümün warp kutusudur (reset ile kurulmuş olmalı).
        static void applyPreset(WarpMesh& warp, WarpPreset preset, float amount, float aspect);
    };

    // Art arda uygulanan dönüşümler (önce katmanınki, sonra içinden dışa doğru gruplarınki).
    // aspect: belgenin genişlik / yükseklik oranı (döndürme piksel uzayında yapılır).
    class TransformChain {
    public:
        TransformChain() = default;
        explicit TransformChain(float aspect) : aspect(aspect > 0.0f ? aspect : 1.0f) {}

        void add(const LayerTransform& transform);          // etkisiz dönüşüm eklenmez
        [[nodiscard]] bool isIdentity() const { return steps.empty(); }
        [[nodiscard]] bool isAffine() const;

        // Katman noktası → tuval noktası ve tersi (normalize). Tersi bükmede yinelemeyle bulunur.
        [[nodiscard]] RoiPoint map(const RoiPoint& layer) const;
        [[nodiscard]] RoiPoint unmap(const RoiPoint& canvas) const;

        // Noktanın çevresinde tuval / katman büyütmesi (en büyük eksen, piksel uzayında).
        [[nodiscard]] float magnification() const;
        [[nodiscard]] std::uint64_t signature() const;

        // Çekirdeklere giden düz biçim: adım başına STEP_FLOATS (TransformMath::Step).
        [[nodiscard]] std::vector<float> packed() const;
        [[nodiscard]] int stepCount() const { return static_cast<int>(steps.size()); }
        [[nodiscard]] float getAspect() const { return aspect; }
        [[nodiscard]] const std::vector<LayerTransform>& getSteps() const { return steps; }

    private:
        float aspect = 1.0f;
        std::vector<LayerTransform> steps;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TRANSFORM_LAYERTRANSFORM_H
