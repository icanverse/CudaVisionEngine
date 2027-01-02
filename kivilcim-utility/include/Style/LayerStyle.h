#ifndef KIVILCIM_UTILITY_STYLE_LAYERSTYLE_H
#define KIVILCIM_UTILITY_STYLE_LAYERSTYLE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace Kutil {

    // Değerler proje dosyasına yazılır; sırası değişmez.
    enum class StyleKind { SHADOW = 0, INNER_SHADOW = 1, GLOW = 2, INNER_GLOW = 3, STROKE = 4, COLOR = 5, BEVEL = 6, NEON = 7, RIM = 8 };
    inline constexpr int STYLE_COUNT = 9;

    enum class StrokePosition { OUTSIDE = 0, INSIDE = 1, CENTER = 2 };
    enum class NeonMode { LAYER = 0, CONTOUR = 1 };     // katmanın kendisi ışır / yalnızca kenar çizgisi

    enum class RimMode { ONE_SIDE = 0, BOTH_SIDES = 1 };   // ikinci ışık karşı yandan, color2 ile

    // Tek katman stili. Uzunluklar proje pikseli, renkler sRGB. Her tür alanların bir kısmını kullanır.
    struct StyleEffect {
        bool enabled = false;
        float color[3] = {0.0f, 0.0f, 0.0f};
        float color2[3] = {0.0f, 0.0f, 0.0f};   // kabartmanın gölgesi, kenar ışığının ikinci rengi
        float opacity = 1.0f;                   // neonda ve kenar ışığında ışık gücü (1'i aşabilir)
        float size = 0.0f;                      // yumuşaklık, kontur kalınlığı, neonda ışığın yarıçapı
        float distance = 0.0f;                  // gölgenin uzaklığı, neonda borunun kalınlığı
        float angle = 120.0f;                   // ışığın geldiği yön (derece, saat yönünün tersine; 90 yukarı)
        float amount = 0.0f;                    // yayılma, kabartmanın derinliği, neonda beyaz çekirdek, kenar ışığında sarma
        int mode = 0;                           // StrokePosition / NeonMode / RimMode

        bool operator==(const StyleEffect&) const = default;
    };

    struct LayerStyles {
        std::array<StyleEffect, STYLE_COUNT> effects = defaults();
        float fillOpacity = 1.0f;               // katmanın kendi içeriği; stiller etkilenmez

        bool operator==(const LayerStyles&) const = default;

        StyleEffect& at(StyleKind kind) { return effects[static_cast<std::size_t>(kind)]; }
        [[nodiscard]] const StyleEffect& at(StyleKind kind) const { return effects[static_cast<std::size_t>(kind)]; }
        [[nodiscard]] bool has(StyleKind kind) const { return at(kind).enabled; }
        // Görünümü değiştiren bir şey var mı?
        [[nodiscard]] bool active() const;
        [[nodiscard]] std::uint64_t signature() const;

        static std::array<StyleEffect, STYLE_COUNT> defaults();

        // Proje dosyası: varsayılandan farklı her stil bir satır. decode tanımadığı türde false döner.
        [[nodiscard]] static std::string encode(StyleKind kind, const StyleEffect& effect);
        static bool decode(const std::string& line, LayerStyles& styles);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_STYLE_LAYERSTYLE_H
