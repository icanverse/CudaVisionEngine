#ifndef KIVILCIM_IO_IMPORT_PSDREADER_H
#define KIVILCIM_IO_IMPORT_PSDREADER_H

#include "Codec/ImageCodecs.h"

#include <cstdint>
#include <string>
#include <vector>

namespace Kio {

    // PSD / PSB dosyasının bir katmanı. Liste alttan üste sıralıdır; grup, üyelerinden sonra gelir.
    struct PsdLayer {
        // Katman stili. Uzunluklar belge pikseli; anlamı Kutil::StyleEffect'inkiyle aynıdır (eşlemeyi kullanan yapar).
        struct Effect {
            enum class Kind { SHADOW, INNER_SHADOW, GLOW, INNER_GLOW, STROKE, COLOR, BEVEL };
            Kind kind = Kind::SHADOW;
            float color[3] = {};                    // 0-1, belgenin profilinde
            float color2[3] = {};                   // BEVEL: gölge rengi
            float opacity = 1.0f;
            float size = 0.0f;
            float distance = 0.0f;
            float angle = 120.0f;                   // ışığın geldiği yön (derece)
            float amount = 0.0f;                    // yayılma 0-1, BEVEL: derinlik (1 = %100)
            int position = 0;                       // STROKE: 0 dışta, 1 içte, 2 ortada
            bool globalAngle = false;               // açı belgenin genel ışığından (okununca çözülür)
        };
        enum class Kind {
            PIXEL,
            GROUP,
            TEXT,               // pikselleri vardır
            SHAPE,              // vektör şekil; pikselleri vardır
            FILL,               // düz renk; pikselleri çözücü doldurur
            SMART_OBJECT,       // pikselleri vardır; özgün içerik smartSource'ta
            ADJUSTMENT,         // ayar katmanı ya da desen / degrade dolgusu: içeriği okunmaz
        };
        struct Mask {
            bool exists = false;
            bool enabled = true;
            int left = 0, top = 0, width = 0, height = 0;
            unsigned char outside = 0;              // kutunun dışındaki değer
            std::vector<unsigned char> values;      // satır 0 üst kenar
        };

        Kind kind = Kind::PIXEL;
        std::string name;                           // UTF-8
        int parent = -1;                            // içinde olduğu grubun listedeki sırası
        bool visible = true;
        bool clipped = false;
        bool expanded = true;                       // GROUP
        float opacity = 1.0f;
        float fillOpacity = 1.0f;                   // yalnızca içerik; stiller etkilenmez
        std::string blend = "norm";                 // dosyadaki dört harfli anahtar ("mul ", "pass" ...)
        std::vector<Effect> effects;                // açık olanlar, her türden en çok bir tane
        bool otherEffects = false;                  // karşılığı olmayan açık stil de var (degrade, desen, saten, dış kabartma)
        std::string adjustment;                     // ADJUSTMENT: dosyadaki anahtar ("curv")

        int left = 0, top = 0, width = 0, height = 0;
        std::vector<unsigned char> rgba;            // satır 0 üst kenar; kutu boşsa boş
        Mask mask;

        int smartSource = -1;                       // PsdDocument::files sırası (-1: gömülü değil)
        bool smartPlain = false;                    // bükme ve süzgeç yok: kaynak + köşeler görünümü tam verir
        double corners[8] = {};                     // belgedeki köşeler (x, y): sol üst, sağ üst, sağ alt, sol alt
    };

    struct PsdDocument {
        struct File {
            std::string id;
            std::string name;
            std::vector<unsigned char> bytes;       // gömülü özgün dosya (PNG, JPEG, PSB ...)
        };
        int width = 0;
        int height = 0;
        int bits = 8;
        double resolution = 72.0;                   // nokta / inç
        bool hasMerged = true;                      // birleşik görüntü gerçek ("en yüksek uyumluluk" kapalıyken boş beyazdır)
        bool approximateColor = false;              // CMYK: profilsiz, yaklaşık çevrildi
        std::vector<unsigned char> iccProfile;
        std::vector<PsdLayer> layers;
        std::vector<File> files;
    };

    // Photoshop belgeleri (PSD ve PSB). Renk kipi gri, RGB, CMYK (profilsiz yaklaşık çevrim) ya da Lab; 8, 16, 32 bit.
    // Katman pikselleri 8 bite iner, renkleri belgenin profilindedir. Okunan dosyaya güvenilmez: her uzunluk denetlenir.
    class PsdReader {
    public:
        [[nodiscard]] static bool isPsd(const std::vector<unsigned char>& bytes);
        // Dosyadaki birleşik görüntü (katmanların Photoshop'taki görünümü).
        static bool decodeMerged(const std::vector<unsigned char>& bytes, RawImage& image, std::string& error);
        // Katmanlar. Katmansız belgede layers boş kalır ve true döner.
        static bool decodeLayers(const std::vector<unsigned char>& bytes, PsdDocument& document, std::string& error);
    };

} // namespace Kio

#endif // KIVILCIM_IO_IMPORT_PSDREADER_H
