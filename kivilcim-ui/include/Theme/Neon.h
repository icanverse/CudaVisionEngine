#ifndef KIVILCIM_UI_THEME_NEON_H
#define KIVILCIM_UI_THEME_NEON_H

#include "imgui.h"

#include <vector>

namespace Kui::Neon {

    struct Style {
        float scale = 1.0f;         // 1: çizgi ~2 px, parıltısı ~9 px yana
        float power = 1.0f;         // 0-1 parlaklık
        float light = -1.0f;        // hat boyunca koşan ışığın yeri (0-1); eksi: yok
        bool closed = false;
        bool tapered = false;       // açık hattın uçları söner
        bool onLight = false;       // açık tema: çekirdek beyaz değil turuncu
    };

    // Neon çizgi: tek şerit, ortadan kenara sönen renkler (üst üste binen çizgi yok).
    void stroke(ImDrawList* drawList, const std::vector<ImVec2>& points, const Style& style);
    // Ortadan kenara sönen turuncu ışıma.
    void glow(ImDrawList* drawList, const ImVec2& center, float radius, float alpha);
    // Cam parıltısı: ince artı işareti.
    void sparkle(ImDrawList* drawList, const ImVec2& center, float radius, float alpha);

    // Yuvarlak köşeli dikdörtgenin eşit aralıklı çevresi (saat yönünde, üst kenardan).
    [[nodiscard]] std::vector<ImVec2> roundedRect(const ImVec2& min, const ImVec2& max, float rounding);

} // namespace Kui::Neon

#endif // KIVILCIM_UI_THEME_NEON_H
