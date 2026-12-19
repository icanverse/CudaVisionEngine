#ifndef KIVILCIM_UTILITY_TRANSFORM_CANVASTRANSFORM_H
#define KIVILCIM_UTILITY_TRANSFORM_CANVASTRANSFORM_H

#include "Roi/RoiPolygon.h"

#include <array>

namespace Kutil {

    // Görüntüde görünen bölge (görüntü pikseli, sol üst köşe, y aşağı).
    struct ViewRect {
        float x = 0.0f;
        float y = 0.0f;
        float width = 0.0f;
        float height = 0.0f;
    };

    // Tuvalin görünüm ayarları. Döndürme ve aynalama yalnızca görünümdür;
    // görüntü verisine dokunmaz.
    struct CanvasView {
        float zoom = 1.0f;                // 1 = görünen bölge tuvale sığar
        float panX = 0.0f;                // ekran pikseli
        float panY = 0.0f;
        int quarterTurns = 0;             // saat yönünün tersine 90° adım sayısı (0-3)
        bool mirrorHorizontal = false;    // ekranda sol ↔ sağ
        bool mirrorVertical = false;      // ekranda üst ↔ alt
    };

    // Ekran ↔ görüntü ↔ kaynak (tam çözünürlük) ↔ normalize koordinat dönüşümleri.
    //
    //   ekran     : işletim sistemi / ImGui ekran pikseli
    //   görüntü   : imageWidth × imageHeight piksel, sol üst köşe, y aşağı
    //   normalize : görüntünün 0-1 aralığı (seçim ve kırpma verisi bu birimde saklanır;
    //               proxy çözünürlüğünden bağımsızdır)
    //   tampon    : GPU tamponları; satır 0 görüntünün ALT kenarıdır (dikey çevrik)
    //
    // Görünen bölge (kırpma) tuvalin ortasına, kenarda boşluk bırakarak sığdırılır;
    // sonra yakınlaştırma, kaydırma, döndürme ve aynalama uygulanır.
    class CanvasTransform {
    public:
        static constexpr float FIT_MARGIN = 0.92f;

        CanvasTransform() = default;
        CanvasTransform(float canvasX, float canvasY, float canvasWidth, float canvasHeight,
                        float imageWidth, float imageHeight, const ViewRect& visible, const CanvasView& view);

        [[nodiscard]] RoiPoint imageToScreen(const RoiPoint& image) const noexcept;
        [[nodiscard]] RoiPoint screenToImage(const RoiPoint& screen) const noexcept;

        [[nodiscard]] RoiPoint imageToNormalized(const RoiPoint& image) const noexcept;
        [[nodiscard]] RoiPoint normalizedToImage(const RoiPoint& normalized) const noexcept;
        [[nodiscard]] RoiPoint screenToNormalized(const RoiPoint& screen) const noexcept;
        [[nodiscard]] RoiPoint normalizedToScreen(const RoiPoint& normalized) const noexcept;

        // Görüntü pikselinden tam çözünürlüklü kaynağa (ve tersi).
        [[nodiscard]] static RoiPoint imageToSource(const RoiPoint& image, float imageWidth, float sourceWidth) noexcept;
        [[nodiscard]] static RoiPoint sourceToImage(const RoiPoint& source, float imageWidth, float sourceWidth) noexcept;

        // Normalize y'yi tampon satırına çevirir (satır 0 alt kenar).
        [[nodiscard]] static float normalizedToBufferRow(float normalizedY, int bufferHeight) noexcept;

        // Görünen bölgenin ekrandaki dört köşesi (sol üst, sağ üst, sağ alt, sol alt; görüntü sırasıyla)
        // ve bu köşelerin dikey çevrik dokudaki UV'leri. Döndürülmüş/aynalanmış çizim için.
        [[nodiscard]] std::array<RoiPoint, 4> visibleCornersOnScreen() const noexcept;
        [[nodiscard]] std::array<RoiPoint, 4> visibleCornersUv() const noexcept;

        // Bir görüntü pikselinin ekranda kaç piksel tuttuğu.
        [[nodiscard]] float pixelScale() const noexcept { return scale; }
        [[nodiscard]] float imageWidth() const noexcept { return imageW; }
        [[nodiscard]] float imageHeight() const noexcept { return imageH; }
        [[nodiscard]] const ViewRect& visibleRect() const noexcept { return visible; }

        // Ekrandaki bir noktayı sabit tutarak yakınlaştırır; görünümün yeni kaydırmasını döndürür.
        [[nodiscard]] static CanvasView zoomAround(const CanvasView& view, float newZoom,
                                                   float screenX, float screenY,
                                                   float canvasCenterX, float canvasCenterY) noexcept;

    private:
        float imageW = 1.0f;
        float imageH = 1.0f;
        ViewRect visible;
        CanvasView view;
        float scale = 1.0f;
        float centerX = 0.0f;       // görünen bölgenin ekrandaki merkezi
        float centerY = 0.0f;

        // Görüntü uzayındaki farkı ekran uzayına döndürür / aynalar (ölçek hariç) ve tersi.
        [[nodiscard]] RoiPoint orient(float dx, float dy) const noexcept;
        [[nodiscard]] RoiPoint unorient(float dx, float dy) const noexcept;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TRANSFORM_CANVASTRANSFORM_H
