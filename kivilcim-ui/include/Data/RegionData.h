#pragma once
#include <algorithm>
#include <string>
#include <vector>

#include "Mask/SelectionShape.h"
#include "Shape/ShapeStyle.h"
#include "ToolData.h"

namespace Kdata {

    // Çalışma alanındaki aktif seçim. Şekiller normalize görüntü koordinatındadır
    // (0-1, sol üst köşe, y aşağı) ve sırayla birleştirilir (Kutil::SelectionOperation).
    // Maske GPU'da Kui::SelectionPipeline tarafından üretilir; seçim kaydedilmez,
    // ama geri al / yinele geçmişine girer.
    struct SelectionData {
        std::vector<Kutil::SelectionShape> shapes;

        // SelectionPipeline her kare doldurur; tuval kaplamayı bununla çizer (geçmişe girmez).
        unsigned int overlayTextureId = 0;

        bool hasSelection() const {
            return std::any_of(shapes.begin(), shapes.end(),
                               [](const Kutil::SelectionShape& shape) { return shape.isValid(); });
        }

        void clear() { shapes.clear(); }
    };

    // Tuvalin bu karedeki boyama girdisi (fırça / silgi). Tuval yazar, Kui::PaintPipeline
    // aynı karede tüketip temizler. Noktalar normalize görüntü koordinatındadır.
    struct CanvasStroke {
        CanvasTool tool = CanvasTool::NONE;
        bool began = false;
        bool ended = false;
        std::vector<Kutil::RoiPoint> points;
        float seconds = 0.0f;       // karenin süresi (sıvılaştırma dururken de sürer)
        bool reversed = false;      // Alt basılı (sıvılaştırma: tersi)

        void clearFrame() {
            began = false;
            ended = false;
            points.clear();
        }
    };

    // Manyetik kement oturumu. Tuval istekleri yazar (başlat / çapa / kapat / geri / vazgeç),
    // Kui::MagneticLassoPipeline yolu kenara yapıştırır ve önizlemeyi doldurur. Normalize.
    struct MagneticLassoData {
        bool active = false;
        Kutil::SelectionOperation operation = Kutil::SelectionOperation::REPLACE;
        std::vector<Kutil::RoiPoint> path;       // kesinleşmiş yol
        std::vector<std::size_t> anchors;        // path içindeki çapa indisleri
        std::vector<Kutil::RoiPoint> preview;    // son çapa → imleç (kenara yapışık)
        Kutil::RoiPoint cursor;
        bool cursorValid = false;

        bool startRequested = false;
        bool anchorRequested = false;
        bool closeRequested = false;
        bool undoRequested = false;
        bool cancelRequested = false;

        void reset() { *this = MagneticLassoData{}; }
    };

    // Sihirli değneğin tıklaması (tuval yazar, Kui::ColorSelectPipeline tüketir). Normalize.
    struct ColorSelectInput {
        bool requested = false;
        float x = 0.0f;
        float y = 0.0f;
        Kutil::SelectionOperation operation = Kutil::SelectionOperation::REPLACE;
        bool addSample = false;     // renk aralığı: örneklere yeni renk ekle
    };

    // Taşıma aracının seçili pikselleri sürükleme girdisi (tuval yazar, ClipboardPipeline tüketir).
    // offset: sürüklemenin başından beri normalize kayma.
    struct MoveInput {
        bool began = false;
        bool active = false;
        bool ended = false;
        float offsetX = 0.0f;
        float offsetY = 0.0f;
    };

    // Dönüştürme aracının durumu. Kutu: seçili katmanın saydam olmayan içeriği, katmanın kendi uzayında (normalize);
    // Kui::TransformPipeline ölçer, araç ve paneller okur.
    struct TransformEditData {
        int layerId = -1;               // kutunun ölçüldüğü katman
        bool hasBounds = false;         // false: katman boş
        float left = 0.0f;
        float top = 0.0f;
        float right = 1.0f;
        float bottom = 1.0f;
        bool warpMode = false;          // tutamaklar: ölçek-döndürme yerine bükme ağı
        bool keepAspect = true;         // köşeden ölçek oranı korur (Shift tersine çevirir)
        int warpPreset = -1;            // paneldeki hazır bükme; -1: elle
        float warpAmount = 0.5f;        // -1 … 1
        bool rasterizeRequested = false; // "Piksellere işle"
    };

    // Metin aracının düzenleme durumu. layerId >= 0 iken o metin katmanı düzenlenir;
    // pending*: LAYER_ADD_TEXT ile oluşturulacak katmanın normalize konumu.
    struct TextEditData {
        int layerId = -1;
        float pendingX = 0.0f;
        float pendingY = 0.0f;
        float pendingBoxWidth = 0.0f;   // > 0: sürüklenerek çizilen kutu metni
        std::string pendingText;        // yeni katmanın örnek metni
        bool created = false;           // katman bu istekle eklendi: metin aracı onu düzenlemeye alır
        bool isSample = false;          // düzenlenen katmanda hâlâ örnek metin var: kaydedilmez, dışa aktarılmaz
        int historyHoldFrame = -1;      // bu karede geri alma adımı alınmaz (yazma sürüyor)
    };

    // Şekil aracının durumu. layerId >= 0 iken o şekil katmanı seçilidir (tutamakları görünür).
    struct ShapeEditData {
        int layerId = -1;
        Kutil::ShapeContent pending;            // LAYER_ADD_SHAPE ile oluşturulacak şekil (tuval uzayında)
        std::vector<Kutil::RoiPoint> draft;     // çizilmekte olan vektör yolunun noktaları (tuval uzayında)
        int historyHoldFrame = -1;              // bu karede geri alma adımı alınmaz (yeni pikseller sonraki karede)
    };

    // Degrade aracının durumu.
    struct GradientEditData {
        bool newLayer = false;                  // sıradaki sürükleme seçili degradeyi değiştirmez, yeni katman açar
        int selectedStop = 0;
        bool maskRequested = false;             // maskStart → maskEnd geçişi maskeye yazılır (Kui::MaskOperations tüketir)
        Kutil::RoiPoint maskStart;              // tuval uzayı (normalize)
        Kutil::RoiPoint maskEnd;
    };

    // Renk seçici: tuval okunacak yeri yazar, Kui::ColorPicker rengi doldurur ve onaylanınca araçlara verir. Normalize.
    struct ColorPickInput {
        bool active = false;                    // imleç görüntünün üstünde
        bool commit = false;                    // basılı: renk araçlara yazılır
        float x = 0.0f;
        float y = 0.0f;
        bool valid = false;
        float color[3] = {0.0f, 0.0f, 0.0f};    // en son okunan renk (sRGB)
    };

    // Tahribatsız kırpma: görüntünün görünen ve dışa aktarılacak bölgesi
    // (normalize, sol üst köşe, y aşağı). Katmanlar, ayarlar ve seçim tüm
    // görüntü üzerinde kalır; kırpma yeniden açılıp değiştirilebilir.
    struct CropData {
        float left = 0.0f;
        float top = 0.0f;
        float right = 1.0f;
        float bottom = 1.0f;

        float width() const { return right - left; }
        float height() const { return bottom - top; }

        bool isCropped() const {
            constexpr float EPSILON = 1e-4f;
            return left > EPSILON || top > EPSILON || right < 1.0f - EPSILON || bottom < 1.0f - EPSILON;
        }

        void reset() { *this = CropData{}; }

        bool operator==(const CropData&) const = default;
    };

}
