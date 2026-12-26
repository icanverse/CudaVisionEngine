#include "Layers/FontPreviews.h"

#include "TextureUtility/TextureUtility.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace Kui {

namespace {

constexpr float SIZE_RATIO = 1.25f;     // arayüz yazısına göre: ince ve küçük görünen aileler de okunsun
constexpr float MIN_INK_RATIO = 0.7f;   // boyanan yükseklik bundan azsa (yazı boyutuna oranla) büyütülür
constexpr float MAX_ENLARGEMENT = 2.0f;
constexpr int MAX_WIDTH = 1024;

} // namespace

void FontPreviews::beginFrame() {
    deadline = glfwGetTime() + FRAME_SECONDS;
    // Doku ekran pikselinde üretilir; ölçek değişince yeniden.
    const int size = std::max(8, static_cast<int>(std::lround(ImGui::GetFontSize() * SIZE_RATIO * ImGui::GetWindowViewport()->FramebufferScale.x)));
    if (size == pixelSize) return;
    for (const auto& [name, preview] : previews) TextureUtility::deleteTexture(preview.texture);
    previews.clear();
    pixelSize = size;
}

FontPreviews::Preview FontPreviews::create(const Kutil::FontFamily& family) {
    if (!rasterizer || fontsLoaded >= FONTS_IN_MEMORY) {
        rasterizer = std::make_unique<Kutil::TextRasterizer>();
        fontsLoaded = 0;
    }
    ++fontsLoaded;

    Preview preview;
    Kutil::TextStyle style;
    style.fontFamily = family.name;
    style.fontSize = pixelSize;
    if (!rasterizer->covers(family.name, style)) return preview;

    // Ailelerin satır boşluğu ve harf boyu çok farklıdır: küçük kalanlar bir kez büyütülür, yazı kutuya göre değil
    // boyanan satırlara göre ortalanır.
    std::vector<unsigned char> pixels;
    int width = 0, top = 0, bottom = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        Kutil::TextLayout layout;
        if (!rasterizer->measure(family.name, 0.0f, 0.0f, 0.0f, style, MAX_WIDTH, MAX_WIDTH, 1.0f, layout)) return preview;
        width = std::clamp(static_cast<int>(std::ceil(layout.width)) + 2 * PADDING, 1, MAX_WIDTH);
        const int height = std::clamp(static_cast<int>(std::ceil(layout.height)) + 2 * PADDING, 1, 8 * pixelSize);
        if (!rasterizer->render(family.name, static_cast<float>(PADDING) / width, static_cast<float>(PADDING) / height, 0.0f, style,
                                width, height, 1.0f, pixels, layout)) return preview;
        top = height;
        bottom = 0;
        for (int row = 0; row < height; ++row) {
            for (int x = 0; x < width; ++x) {
                if (pixels[(static_cast<std::size_t>(row) * width + x) * 4 + 3] < 16) continue;
                top = std::min(top, row);
                bottom = row + 1;
                break;
            }
        }
        if (bottom <= top) return preview;   // boş çizildi
        const float ratio = MIN_INK_RATIO * static_cast<float>(pixelSize) / static_cast<float>(bottom - top);
        if (ratio <= 1.0f) break;
        style.fontSize = static_cast<int>(std::lround(pixelSize * std::min(ratio, MAX_ENLARGEMENT)));
    }
    const int height = bottom - top;
    pixels.erase(pixels.begin() + static_cast<std::ptrdiff_t>(bottom) * width * 4, pixels.end());
    pixels.erase(pixels.begin(), pixels.begin() + static_cast<std::ptrdiff_t>(top) * width * 4);
    // Saydam pikseller de beyaz: süzmede kenar kararmasın. Renk çizerken verilir.
    for (std::size_t i = 0; i < pixels.size(); i += 4) pixels[i] = pixels[i + 1] = pixels[i + 2] = 255;
    preview.texture = TextureUtility::createTextureFromPixels(pixels.data(), width, height);
    preview.width = width;
    preview.height = height;
    return preview;
}

void FontPreviews::draw(ImDrawList* drawList, const Kutil::FontFamily& family, float left, float centerY, ImU32 color) {
    auto found = previews.find(family.name);
    if (found == previews.end() && glfwGetTime() < deadline) found = previews.emplace(family.name, create(family)).first;

    if (found == previews.end() || found->second.texture == 0) {
        drawList->AddText(ImVec2(left, centerY - ImGui::GetFontSize() * 0.5f), color, family.name.c_str());
        return;
    }
    const Preview& preview = found->second;
    const float scale = ImGui::GetWindowViewport()->FramebufferScale.x;
    const auto snapped = [scale](float value) { return std::round(value * scale) / scale; };   // piksel piksele: bulanıklaşmaz
    const ImVec2 min(snapped(left - PADDING / scale), snapped(centerY - preview.height * 0.5f / scale));
    drawList->AddImage(static_cast<ImTextureID>(preview.texture), min,
                       ImVec2(min.x + preview.width / scale, min.y + preview.height / scale),
                       ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f), color);   // satır 0 alt kenar
}

} // namespace Kui
