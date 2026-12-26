#ifndef KIVILCIM_UTILITY_PAINT_BRUSHSTROKE_H
#define KIVILCIM_UTILITY_PAINT_BRUSHSTROKE_H

#include "Cuda/CudaBuffer.cuh"
#include "Roi/RoiPolygon.h"
#include "Roi/RoiRect.h"
#include "Transform/LayerTransform.h"

namespace Kutil {

    struct BrushSettings {
        float radius = 15.0f;       // görüntü (tampon) pikseli
        float hardness = 0.5f;      // 0 = tamamen yumuşak kenar, 1 = sert kenar
        float opacity = 1.0f;       // vuruşun en fazla örtücülüğü
        float color[3] = {1.0f, 1.0f, 1.0f};
        bool erase = false;         // silgi: renk yerine saydamlık açar
        float maskValue = 1.0f;     // maske vuruşunda yazılan değer (1 gösterir, 0 gizler)

        // Klonlama: doluysa renk bu görüntüden (RGBA8, tamponla aynı boyut) cloneX / cloneY kayık okunur (piksel, y aşağı).
        const unsigned char* cloneSource = nullptr;
        int cloneX = 0;
        int cloneY = 0;
    };

    // Tek bir fırça / silgi vuruşu (GPU).
    //
    // Vuruş, ardışık noktalar arasındaki kapsüllerin (yuvarlak uçlu çizgi)
    // kapsamasının en büyüğü olarak bir kapsama tamponunda birikir; böylece
    // fırça izleri üst üste binip koyulaşmaz ve hız ne olursa olsun boşluk
    // kalmaz. Her noktada yalnızca değişen bölge, vuruş öncesi içerikten
    // (base) yeniden birleştirilir: sonuç = base üstüne renk · kapsama ·
    // opaklık · seçim maskesi. Tamponlar RGBA8'dir; satır 0 görüntünün ALT
    // kenarıdır, noktalar görüntü pikselinde (y aşağı) verilir.
    class BrushStroke {
    public:
        BrushStroke() = default;
        BrushStroke(const BrushStroke&) = delete;
        BrushStroke& operator=(const BrushStroke&) = delete;

        // base: vuruş öncesi içerik (değişmez); target: yazılacak tampon (base'in kopyası).
        // mask: seçim maskesi (aynı boyut ve satır düzeni) ya da nullptr.
        void begin(int width, int height, const unsigned char* base, unsigned char* target,
                   const unsigned char* mask, const BrushSettings& settings);
        // Aynı vuruş tek kanallı 8 bit maskeye: hedef, settings.maskValue değerine yaklaşır.
        void beginMask(int width, int height, const unsigned char* base, unsigned char* target,
                       const unsigned char* selection, const BrushSettings& settings);
        // begin / beginMask'ten sonra: katman dönüştürülmüşse vuruş tuvalde birikir, katmanın kendi piksellerine eşlenir
        // (tamponlar katmanın, noktalar ve seçim tuvalindir). Birleştirme flush() ile yapılır.
        void setTransform(const TransformChain& chain);
        void addPoint(const RoiPoint& imagePoint);
        // Biriken noktaları dönüştürülmüş katmana işler (kare başına bir kez); dönüşüm yoksa etkisizdir.
        void flush();
        void end();
        void release();

        [[nodiscard]] bool isActive() const noexcept { return active; }
        // Vuruşun şimdiye kadar değiştirdiği bölge (görüntü pikseli, y aşağı).
        [[nodiscard]] RoiRect dirtyBounds() const noexcept { return dirty; }
        // Biriken kapsama (8 bit, satır 0 alt kenar); begin()'e kadar geçerlidir.
        [[nodiscard]] const unsigned char* coverageData() const noexcept { return coverage.data(); }

    private:
        bool active = false;
        bool singleChannel = false;
        bool hasLastPoint = false;
        int width = 0;
        int height = 0;
        const unsigned char* base = nullptr;
        unsigned char* target = nullptr;
        const unsigned char* mask = nullptr;
        BrushSettings settings;
        RoiPoint lastPoint;
        RoiRect dirty;
        TransformChain transform;
        RoiRect pending;            // flush bekleyen tuval bölgesi

        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> coverage;
        Kivilcim::Core::Cuda::CudaBuffer<float> transformSteps;

        void stampSegment(const RoiPoint& from, const RoiPoint& to);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_PAINT_BRUSHSTROKE_H
