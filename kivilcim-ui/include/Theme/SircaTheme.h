#ifndef KIVILCIM_UI_THEME_SIRCATHEME_H
#define KIVILCIM_UI_THEME_SIRCATHEME_H

#include "imgui.h"
#include "Data/PreferenceData.h"

namespace Kui {

    enum class FontRole {
        BODY,       // Inter Regular - gövde metni, giriş alanları
        MEDIUM,     // Inter Medium  - değerler, buton yazıları, kart başlıkları
        TITLE,      // Inter SemiBold - panel ve bölüm başlıkları
        SMALL       // Inter Regular, küçük - ikincil etiketler, meta bilgisi
    };

    // Stil profili: iki yüzey de aynı paleti (açık/koyu) ve fontları kullanır.
    // Çalışma alanı biraz daha sıkı ölçülerle çizilir (araç çubukları kendi
    // FramePadding değerlerini ToolboxUI üzerinden ayrıca uygular).
    enum class ThemeSurface {
        WELCOME,
        WORKSPACE
    };

    // Panellerin kullandığı tüm renkler. Paneller sabit renk yazmak yerine
    // SircaTheme::palette() üzerinden bu alanları okur.
    struct ThemePalette {
        ImVec4 text;
        ImVec4 textMuted;           // ikincil etiketler
        ImVec4 textFaint;           // ipuçları, dosya türleri

        ImVec4 accent;
        ImVec4 accentHover;
        ImVec4 accentActive;
        ImVec4 onAccent;            // turuncu zemin üzerindeki yazı

        ImVec4 panelBg;             // kütüphane paneli zemini
        ImVec4 surface;             // kartlar, "devam et" kartı, ön ayar kartları
        ImVec4 surfaceHover;
        ImVec4 surfaceSelected;     // seçili ön ayar / yön

        ImVec4 border;              // 1 px ince kenar
        ImVec4 borderStrong;        // hover kenarı, renk yuvarlakları

        ImVec4 frameBg;
        ImVec4 frameBgHovered;
        ImVec4 frameBgActive;
        ImVec4 button;
        ImVec4 buttonHovered;
        ImVec4 buttonActive;
        ImVec4 popupBg;

        ImVec4 shaderScrim;         // sağ paneldeki likit shader üzerine örtü
        ImVec4 panelOutline;        // sağ panelin turuncu kenarı
        ImVec4 dropZoneBg;
        ImVec4 dropZoneBgHover;
        ImVec4 actionStrip;         // kartın üzerindeki eylem şeridi
        ImVec4 thumbnailBg;

        ImVec4 iconTint;            // panel ikonları
        ImVec4 danger;

        ImVec4 topBarTop;           // üst bar gradyanı
        ImVec4 topBarBottom;
        ImVec4 topBarIcon;
        ImVec4 topBarHover;
        ImVec4 footerText;
        ImVec4 sceneBackground;     // arka plan sahnesinin (kivilcimlar) zemin rengi

        // Çalışma alanı
        ImVec4 workspaceTop;        // çalışma alanı penceresi gradyanı
        ImVec4 workspaceBottom;
        ImVec4 toolboxBg;           // yüzen araç kutuları
        ImVec4 toolboxBorder;
        ImVec4 dockPanelBg;         // özellikler ve katmanlar paneli
        ImVec4 canvasBg;            // tuval zemini ve ızgarası
        ImVec4 canvasGrid;
        ImVec4 layerRow;            // katman satırı
        ImVec4 layerRowSelected;
    };

    class SircaTheme {
    public:
        // ImGui context'i oluşturulduktan sonra bir kez çağrılır.
        // Fontlar lib-assets/font/Inter/static altından yüklenir; dosya yoksa ImGui'nin
        // varsayılan fontu kullanılır.
        static void loadFonts();

        // Stil ölçülerini ve renkleri uygular. Aynı değerlerle tekrar çağrılırsa bir şey yapmaz.
        static void apply(Kdata::UITheme mode, ThemeSurface surface);

        static Kdata::UITheme mode();
        static const ThemePalette& palette();

        static ImFont* font(FontRole role);
        static float fontSize(FontRole role);
        static void pushFont(FontRole role);
        static void popFont();

        static ImU32 u32(const ImVec4& color);
        static ImVec4 withAlpha(const ImVec4& color, float alpha);
    };

} // namespace Kui

#endif // KIVILCIM_UI_THEME_SIRCATHEME_H
