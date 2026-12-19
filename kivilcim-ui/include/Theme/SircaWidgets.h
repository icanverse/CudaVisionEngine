#ifndef KIVILCIM_UI_THEME_SIRCAWIDGETS_H
#define KIVILCIM_UI_THEME_SIRCAWIDGETS_H

#include "imgui.h"

#include <cfloat>

namespace Kui {
namespace SircaWidgets {

    constexpr float NO_RESET = -FLT_MAX;
    constexpr float LABEL_COLUMN = 118.0f;

    struct SliderOptions {
        bool logarithmic = false;       // min > 0 olmalı
        float resetValue = NO_RESET;    // rayda çift tık bu değere döndürür
        bool wheel = false;             // fare tekerleği değeri değiştirir (kaymayan panellerde)
    };

    // Yatay kaydırıcı: ince ray + vurgu dolgusu + yuvarlak tutamak, sağda değer
    // kutusu. Genişlik ImGui::CalcItemWidth()'tir (SetNextItemWidth geçerli),
    // yükseklik GetFrameHeight(). Rayda tıkla / sürükle; değer kutusunda yatay
    // sürükleme ince ayar yapar, çift tık klavyeyle değer girişi açar. Aralık
    // sıfırı içeriyorsa dolgu sıfırdan başlar.
    bool slider(const char* id, float* value, float minValue, float maxValue, const char* format,
                const SliderOptions& options = {});
    bool sliderInt(const char* id, int* value, int minValue, int maxValue, const char* format,
                   const SliderOptions& options = {});

    // 0-1 değeri yüzde olarak düzenler.
    bool percentSlider(const char* id, float* value, const SliderOptions& options = {});

    // Solda soluk etiket (LABEL_COLUMN), sağda tam genişlik kaydırıcı.
    bool propertySlider(const char* label, const char* id, float* value, float minValue, float maxValue,
                        const char* format, const SliderOptions& options = {});

    // Ölçekli dikey kaydırıcı: üstte değer etiketi, ortada ray + dolgu + tutamak,
    // solda ölçek çizgileri, altta ad.
    constexpr float VERTICAL_SLIDER_WIDTH = 58.0f;
    bool verticalSlider(const char* label, const char* id, float* value, float minValue, float maxValue,
                        float height, const char* format, const SliderOptions& options = {});

    // Anahtar (onay kutusu yerine): kayan yuvarlak düğme + etiket; satırın tamamı tıklanır.
    bool toggle(const char* label, bool* value);

} // namespace SircaWidgets
} // namespace Kui

#endif // KIVILCIM_UI_THEME_SIRCAWIDGETS_H
