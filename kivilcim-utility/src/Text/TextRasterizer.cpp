#include "Text/TextRasterizer.h"
#include "Text/FontCatalog.h"

// stb_truetype'ın modüle ait kopyası (ImGui ile gelen sürüm); bu çeviri biriminde statik
// derlenir, ImGui'nin imgui_draw.cpp'deki kopyasıyla çakışmaz.
#define STBTT_STATIC
#define STB_TRUETYPE_IMPLEMENTATION
#include "imstb_truetype.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <utility>

namespace Kutil {

namespace {

constexpr float ITALIC_SHEAR = 0.2f;
constexpr float SYNTHETIC_BOLD = 0.035f;     // font boyutunun oranı kadar yatay kalınlaştırma
constexpr float UNDERLINE_OFFSET = 0.10f;    // taban çizgisinin altında (font boyutu oranı)
constexpr float STRIKE_HEIGHT = 0.30f;       // taban çizgisinin üstünde (yükselme oranı)
constexpr float LINE_THICKNESS = 0.06f;
constexpr float DISTANCE_INFINITY = 1e20f;

// UTF-8 → satır satır kod noktaları (geçersiz bayt '?' olur).
std::vector<std::vector<int>> decodeLines(const std::string& text) {
    std::vector<std::vector<int>> lines(1);
    for (std::size_t i = 0; i < text.size();) {
        const unsigned char lead = static_cast<unsigned char>(text[i]);
        int codepoint = '?';
        int length = 1;
        if (lead < 0x80) {
            codepoint = lead;
        } else if ((lead >> 5) == 0x6 && i + 1 < text.size()) {
            codepoint = ((lead & 0x1F) << 6) | (text[i + 1] & 0x3F);
            length = 2;
        } else if ((lead >> 4) == 0xE && i + 2 < text.size()) {
            codepoint = ((lead & 0x0F) << 12) | ((text[i + 1] & 0x3F) << 6) | (text[i + 2] & 0x3F);
            length = 3;
        } else if ((lead >> 3) == 0x1E && i + 3 < text.size()) {
            codepoint = ((lead & 0x07) << 18) | ((text[i + 1] & 0x3F) << 12) | ((text[i + 2] & 0x3F) << 6) | (text[i + 3] & 0x3F);
            length = 4;
        }
        i += static_cast<std::size_t>(length);

        if (codepoint == '\n') lines.emplace_back();
        else if (codepoint != '\r') lines.back().push_back(codepoint);
    }
    return lines;
}

// 1B kare Öklid uzaklık dönüşümü (Felzenszwalb & Huttenlocher).
void distanceTransform1D(const float* f, float* d, int n, std::vector<int>& v, std::vector<float>& z) {
    v.resize(n);
    z.resize(n + 1);
    int k = 0;
    v[0] = 0;
    z[0] = -DISTANCE_INFINITY;
    z[1] = DISTANCE_INFINITY;
    for (int q = 1; q < n; ++q) {
        float s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0f * (q - v[k]));
        while (s <= z[k]) {
            --k;
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0f * (q - v[k]));
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = DISTANCE_INFINITY;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < q) ++k;
        const float dq = static_cast<float>(q - v[k]);
        d[q] = dq * dq + f[v[k]];
    }
}

// Kutu bulanıklığı (bir eksen), kenarda sıfır.
void boxBlurAxis(const std::vector<float>& input, std::vector<float>& output, int width, int height,
                 int radius, bool horizontal) {
    const int length = horizontal ? width : height;
    const int lines = horizontal ? height : width;
    const float norm = 1.0f / static_cast<float>(2 * radius + 1);
    for (int line = 0; line < lines; ++line) {
        const auto at = [&](int i) -> float {
            if (i < 0 || i >= length) return 0.0f;
            return horizontal ? input[static_cast<std::size_t>(line) * width + i]
                              : input[static_cast<std::size_t>(i) * width + line];
        };
        float sum = 0.0f;
        for (int i = -radius; i <= radius; ++i) sum += at(i);
        for (int i = 0; i < length; ++i) {
            const std::size_t index = horizontal ? static_cast<std::size_t>(line) * width + i
                                                 : static_cast<std::size_t>(i) * width + line;
            output[index] = sum * norm;
            sum += at(i + radius + 1) - at(i - radius);
        }
    }
}

// Paragrafları kutu genişliğine sözcük sözcük sarar; sığmayan uzun sözcük harften bölünür.
// measure(satır): satırın piksel genişliği.
template <typename Measure>
std::vector<std::vector<int>> wrapLines(const std::vector<std::vector<int>>& paragraphs, float maxWidth,
                                        const Measure& measure) {
    std::vector<std::vector<int>> lines;
    const auto trimmed = [](std::vector<int> line) {
        while (!line.empty() && line.back() == ' ') line.pop_back();
        return line;
    };

    for (const std::vector<int>& paragraph : paragraphs) {
        std::vector<int> line;
        std::size_t i = 0;
        while (i < paragraph.size()) {
            std::size_t wordEnd = i;
            while (wordEnd < paragraph.size() && paragraph[wordEnd] != ' ') ++wordEnd;
            std::size_t spaceEnd = wordEnd;
            while (spaceEnd < paragraph.size() && paragraph[spaceEnd] == ' ') ++spaceEnd;

            std::vector<int> candidate = line;
            candidate.insert(candidate.end(), paragraph.begin() + i, paragraph.begin() + wordEnd);
            if (measure(trimmed(candidate)) <= maxWidth || wordEnd == i) {
                line.insert(line.end(), paragraph.begin() + i, paragraph.begin() + spaceEnd);
                i = spaceEnd;
            } else if (!trimmed(line).empty()) {
                lines.push_back(trimmed(line));     // sözcük alt satıra geçer
                line.clear();
            } else {
                // Tek başına sığmayan sözcük: sığdığı kadar harf
                std::size_t end = i + 1;
                while (end < wordEnd) {
                    const std::vector<int> part(paragraph.begin() + i, paragraph.begin() + end + 1);
                    if (measure(part) > maxWidth) break;
                    ++end;
                }
                lines.emplace_back(paragraph.begin() + i, paragraph.begin() + end);
                i = end;
            }
        }
        lines.push_back(trimmed(line));
    }
    return lines;
}

struct Rgba {
    float r, g, b, a;
};

Rgba toRgba(const float color[4]) {
    return {std::clamp(color[0], 0.0f, 1.0f), std::clamp(color[1], 0.0f, 1.0f),
            std::clamp(color[2], 0.0f, 1.0f), std::clamp(color[3], 0.0f, 1.0f)};
}

} // namespace

struct TextRasterizer::Impl {
    struct Font {
        std::vector<unsigned char> data;
        stbtt_fontinfo info{};
        bool ready = false;
    };

    std::map<std::pair<std::filesystem::path, int>, Font> fonts;
    std::vector<unsigned char> glyph;
    std::vector<float> fill;        // bölge: dolgu kapsaması (0-1)
    std::vector<float> outline;     // bölge: kontur kapsaması
    std::vector<float> shadow;      // bölge: gölge kapsaması
    std::vector<float> scratch;
    std::vector<int> envelope;
    std::vector<float> boundaries;

    const Font* load(const FontFace& face) {
        if (!face.exists()) return nullptr;
        const auto key = std::make_pair(face.path, face.collectionIndex);
        auto it = fonts.find(key);
        if (it == fonts.end()) {
            Font font;
            std::ifstream file(face.path, std::ios::binary);
            if (file) font.data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
            if (!font.data.empty()) {
                const int offset = stbtt_GetFontOffsetForIndex(font.data.data(), face.collectionIndex);
                font.ready = offset >= 0 && stbtt_InitFont(&font.info, font.data.data(), offset) != 0;
            }
            if (!font.ready) {
                // u8string: path::string() Windows'ta kod sayfasına sığmayan adda istisna atar.
                const std::u8string name = face.path.u8string();
                std::cerr << "[TextRasterizer] Font okunamadi: " << std::string(name.begin(), name.end()) << "\n";
            }
            it = fonts.emplace(key, std::move(font)).first;
        }
        return it->second.ready ? &it->second : nullptr;
    }
};

TextRasterizer::TextRasterizer() : impl(std::make_unique<Impl>()) {}
TextRasterizer::~TextRasterizer() = default;

bool TextRasterizer::render(const std::string& text, float x, float y, float boxWidth, const TextStyle& style,
                            int width, int height, float projectToBuffer,
                            std::vector<unsigned char>& rgba, TextLayout& layout) {
    rgba.assign(static_cast<std::size_t>(width) * height * 4, 0);
    if (width <= 0 || height <= 0) return false;

    // Yüz seçimi: gerçek yüz tercih edilir, yoksa eğme / kalınlaştırma ile üretilir.
    const FontFamily& family = FontCatalog::find(style.fontFamily);
    const Impl::Font* font = nullptr;
    bool syntheticItalic = false;
    bool syntheticBold = false;
    if (style.isBold && style.isItalic) font = impl->load(family.boldItalic);
    else if (style.isItalic) font = impl->load(family.italic);
    else if (style.isBold) font = impl->load(family.bold);
    if (font == nullptr && style.isBold) {
        font = impl->load(family.bold);
        syntheticItalic = style.isItalic && font != nullptr;
    }
    if (font == nullptr) {
        font = impl->load(family.regular);
        syntheticItalic = style.isItalic;
        syntheticBold = style.isBold;
    }
    if (font == nullptr && &family != &FontCatalog::find("")) {
        font = impl->load(FontCatalog::find("").regular);   // aile dosyası okunamadı: Inter
    }
    if (font == nullptr) return false;

    const stbtt_fontinfo& info = font->info;
    const float pixelHeight = std::max(1.0f, style.fontSize * projectToBuffer);
    const float scale = stbtt_ScaleForPixelHeight(&info, pixelHeight);

    int ascent = 0, descent = 0, lineGap = 0;
    stbtt_GetFontVMetrics(&info, &ascent, &descent, &lineGap);
    const float naturalLineHeight = (ascent - descent + lineGap) * scale;
    const float lineHeight = naturalLineHeight * std::max(0.1f, style.lineSpacing);
    const float shear = syntheticItalic ? ITALIC_SHEAR : 0.0f;
    const float letterGap = style.letterSpacing * pixelHeight;
    const int boldSpread = syntheticBold ? std::max(1, static_cast<int>(std::lround(pixelHeight * SYNTHETIC_BOLD))) : 0;

    // Satır genişliği (ilerleme + aralık düzeltmesi + harf aralığı + kalınlaştırma)
    const auto measure = [&](const std::vector<int>& line) {
        float lineWidth = 0.0f;
        for (std::size_t i = 0; i < line.size(); ++i) {
            int advance = 0, bearing = 0;
            stbtt_GetCodepointHMetrics(&info, line[i], &advance, &bearing);
            lineWidth += advance * scale;
            if (i + 1 < line.size()) {
                lineWidth += stbtt_GetCodepointKernAdvance(&info, line[i], line[i + 1]) * scale + letterGap;
            }
        }
        return lineWidth + boldSpread;
    };

    // Kutu metninde satırlar kutu genişliğine sarılır; x kutunun sol kenarıdır.
    const bool boxed = boxWidth > 0.0f;
    const float boxPixels = boxWidth * width;
    std::vector<std::vector<int>> lines = decodeLines(text);
    if (boxed) lines = wrapLines(lines, boxPixels, measure);

    std::vector<float> lineWidths;
    lineWidths.reserve(lines.size());
    for (const std::vector<int>& line : lines) lineWidths.push_back(measure(line));

    const float anchorX = x * width;
    const float top = y * height;

    // Metin kutusu (tuvalde seçme kutusu)
    float minX = 1e30f;
    float maxX = -1e30f;
    std::vector<float> lineStarts(lines.size());
    for (std::size_t i = 0; i < lines.size(); ++i) {
        float penX = anchorX;
        const float free = boxed ? boxPixels - lineWidths[i] : -lineWidths[i];
        if (style.alignment == TextAlignment::CENTER) penX += boxed ? free * 0.5f : -lineWidths[i] * 0.5f;
        else if (style.alignment == TextAlignment::RIGHT) penX += free;
        lineStarts[i] = penX;
        minX = std::min(minX, penX);
        maxX = std::max(maxX, penX + lineWidths[i] + shear * ascent * scale);
    }
    const float textHeight = lineHeight * static_cast<float>(lines.size() - 1) + naturalLineHeight;

    if (boxed) {
        minX = anchorX;
        maxX = anchorX + boxPixels;
    } else if (maxX - minX < pixelHeight * 0.5f) {
        // Boş metinde de tıklanabilir / görünür bir kutu kalır.
        float left = anchorX;
        if (style.alignment == TextAlignment::CENTER) left -= pixelHeight * 0.3f;
        else if (style.alignment == TextAlignment::RIGHT) left -= pixelHeight * 0.6f;
        minX = left;
        maxX = left + pixelHeight * 0.6f;
    }
    layout = {minX, top, maxX - minX, textHeight};

    // Çizim bölgesi: metin kutusu + kontur + gölge payı (tampona kırpılır)
    const float outlineRadius = style.hasOutline ? std::max(0.0f, style.outlineWidth * projectToBuffer) : 0.0f;
    const float shadowX = style.shadowOffsetX * projectToBuffer;
    const float shadowY = style.shadowOffsetY * projectToBuffer;
    const int blurRadius = style.hasShadow ? std::max(0, static_cast<int>(std::lround(style.shadowBlur * projectToBuffer * 0.5f))) : 0;
    float margin = outlineRadius + 2.0f + pixelHeight * 0.3f;   // taşan glifler (j, g, aksanlar) için pay
    if (style.hasShadow) margin += std::max(std::fabs(shadowX), std::fabs(shadowY)) + 3.0f * blurRadius;

    const int regionLeft = std::max(0, static_cast<int>(std::floor(minX - margin)));
    const int regionTop = std::max(0, static_cast<int>(std::floor(top - margin)));
    const int regionRight = std::min(width, static_cast<int>(std::ceil(maxX + margin)));
    const int regionBottom = std::min(height, static_cast<int>(std::ceil(top + textHeight + margin)));
    const int regionWidth = regionRight - regionLeft;
    const int regionHeight = regionBottom - regionTop;
    if (regionWidth <= 0 || regionHeight <= 0) return true;   // tamamen tampon dışında

    const std::size_t regionCount = static_cast<std::size_t>(regionWidth) * regionHeight;
    std::vector<float>& fill = impl->fill;
    fill.assign(regionCount, 0.0f);

    const auto plot = [&](int px, int py, float coverage) {
        px -= regionLeft;
        py -= regionTop;
        if (px < 0 || py < 0 || px >= regionWidth || py >= regionHeight) return;
        float& value = fill[static_cast<std::size_t>(py) * regionWidth + px];
        value = std::max(value, coverage);
    };
    const auto fillRect = [&](float x0, float y0, float x1, float y1) {
        const int ix0 = static_cast<int>(std::floor(x0));
        const int ix1 = static_cast<int>(std::ceil(x1));
        const int iy0 = static_cast<int>(std::floor(y0));
        const int iy1 = static_cast<int>(std::ceil(y1));
        for (int y = iy0; y < iy1; ++y) {
            const float coverY = std::clamp(std::min(y1, y + 1.0f) - std::max(y0, static_cast<float>(y)), 0.0f, 1.0f);
            for (int x = ix0; x < ix1; ++x) {
                const float coverX = std::clamp(std::min(x1, x + 1.0f) - std::max(x0, static_cast<float>(x)), 0.0f, 1.0f);
                plot(x, y, coverX * coverY);
            }
        }
    };

    // ---------------------------------------------------------------- dolgu
    const float decorationThickness = std::max(1.0f, pixelHeight * LINE_THICKNESS);
    for (std::size_t lineIndex = 0; lineIndex < lines.size(); ++lineIndex) {
        const std::vector<int>& line = lines[lineIndex];
        float penX = lineStarts[lineIndex];
        const float baselineY = top + ascent * scale + lineIndex * lineHeight;
        const int baseline = static_cast<int>(std::lround(baselineY));

        for (std::size_t i = 0; i < line.size(); ++i) {
            const int codepoint = line[i];
            const int penPixel = static_cast<int>(std::floor(penX));
            const float shift = penX - penPixel;

            int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
            stbtt_GetCodepointBitmapBoxSubpixel(&info, codepoint, scale, scale, shift, 0.0f, &x0, &y0, &x1, &y1);
            const int glyphWidth = x1 - x0;
            const int glyphHeight = y1 - y0;

            if (glyphWidth > 0 && glyphHeight > 0) {
                impl->glyph.assign(static_cast<std::size_t>(glyphWidth) * glyphHeight, 0);
                stbtt_MakeCodepointBitmapSubpixel(&info, impl->glyph.data(), glyphWidth, glyphHeight, glyphWidth,
                                                  scale, scale, shift, 0.0f, codepoint);

                for (int gy = 0; gy < glyphHeight; ++gy) {
                    const int py = baseline + y0 + gy;
                    // İtalik: taban çizgisinin üstü sağa kayar.
                    const int slant = static_cast<int>(std::lround(-(y0 + gy) * shear));
                    for (int gx = 0; gx < glyphWidth; ++gx) {
                        const unsigned char coverage = impl->glyph[static_cast<std::size_t>(gy) * glyphWidth + gx];
                        if (coverage == 0) continue;
                        const int px = penPixel + x0 + gx + slant;
                        for (int spread = 0; spread <= boldSpread; ++spread) plot(px + spread, py, coverage / 255.0f);
                    }
                }
            }

            int advance = 0, bearing = 0;
            stbtt_GetCodepointHMetrics(&info, codepoint, &advance, &bearing);
            penX += advance * scale;
            if (i + 1 < line.size()) penX += stbtt_GetCodepointKernAdvance(&info, codepoint, line[i + 1]) * scale + letterGap;
        }

        if (!line.empty()) {
            const float lineLeft = lineStarts[lineIndex];
            const float lineRight = lineLeft + lineWidths[lineIndex];
            if (style.isUnderline) {
                const float y = baselineY + pixelHeight * UNDERLINE_OFFSET;
                fillRect(lineLeft, y, lineRight, y + decorationThickness);
            }
            if (style.isStrikethrough) {
                const float y = baselineY - ascent * scale * STRIKE_HEIGHT - decorationThickness * 0.5f;
                fillRect(lineLeft, y, lineRight + shear * ascent * scale * STRIKE_HEIGHT, y + decorationThickness);
            }
        }
    }

    // ---------------------------------------------------------------- dış çizgi
    std::vector<float>& outline = impl->outline;
    outline.clear();
    if (outlineRadius > 0.0f) {
        // Glif içinden uzaklık (yarı kapsama eşiği), kenar ±0.5 piksel yumuşatılır.
        std::vector<float>& distance = impl->scratch;
        distance.resize(regionCount);
        for (std::size_t i = 0; i < regionCount; ++i) distance[i] = fill[i] >= 0.5f ? 0.0f : DISTANCE_INFINITY;

        std::vector<float> column(std::max(regionWidth, regionHeight));
        std::vector<float> result(column.size());
        for (int x = 0; x < regionWidth; ++x) {
            for (int y = 0; y < regionHeight; ++y) column[y] = distance[static_cast<std::size_t>(y) * regionWidth + x];
            distanceTransform1D(column.data(), result.data(), regionHeight, impl->envelope, impl->boundaries);
            for (int y = 0; y < regionHeight; ++y) distance[static_cast<std::size_t>(y) * regionWidth + x] = result[y];
        }
        for (int y = 0; y < regionHeight; ++y) {
            float* row = &distance[static_cast<std::size_t>(y) * regionWidth];
            std::copy(row, row + regionWidth, column.begin());
            distanceTransform1D(column.data(), row, regionWidth, impl->envelope, impl->boundaries);
        }

        outline.resize(regionCount);
        for (std::size_t i = 0; i < regionCount; ++i) {
            const float d = std::sqrt(distance[i]);
            outline[i] = std::max(fill[i], std::clamp(outlineRadius + 0.5f - d, 0.0f, 1.0f));
        }
    }

    // ---------------------------------------------------------------- gölge
    std::vector<float>& shadow = impl->shadow;
    shadow.clear();
    if (style.hasShadow) {
        const std::vector<float>& silhouette = outline.empty() ? fill : outline;
        shadow.assign(regionCount, 0.0f);
        const int offsetX = static_cast<int>(std::lround(shadowX));
        const int offsetY = static_cast<int>(std::lround(shadowY));
        for (int y = 0; y < regionHeight; ++y) {
            const int sy = y - offsetY;
            if (sy < 0 || sy >= regionHeight) continue;
            for (int x = 0; x < regionWidth; ++x) {
                const int sx = x - offsetX;
                if (sx < 0 || sx >= regionWidth) continue;
                shadow[static_cast<std::size_t>(y) * regionWidth + x] = silhouette[static_cast<std::size_t>(sy) * regionWidth + sx];
            }
        }
        if (blurRadius > 0) {
            // Üç kutu geçişi Gauss'a yaklaşır.
            std::vector<float>& temp = impl->scratch;
            temp.resize(regionCount);
            for (int pass = 0; pass < 3; ++pass) {
                boxBlurAxis(shadow, temp, regionWidth, regionHeight, blurRadius, true);
                boxBlurAxis(temp, shadow, regionWidth, regionHeight, blurRadius, false);
            }
        }
    }

    // ---------------------------------------------------------------- birleştirme
    // Alttan üste: gölge → kontur → dolgu ("üstüne" karışımı, düz alfa çıktı).
    const Rgba fillColor = toRgba(style.color);
    const Rgba outlineColor = toRgba(style.outlineColor);
    const Rgba shadowColor = toRgba(style.shadowColor);

    for (int y = 0; y < regionHeight; ++y) {
        const int py = regionTop + y;
        const std::size_t outRow = static_cast<std::size_t>(height - 1 - py) * width;
        for (int x = 0; x < regionWidth; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * regionWidth + x;
            float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;   // ön çarpımlı
            const auto over = [&](const Rgba& color, float coverage) {
                const float alpha = color.a * coverage;
                if (alpha <= 0.0f) return;
                r = color.r * alpha + r * (1.0f - alpha);
                g = color.g * alpha + g * (1.0f - alpha);
                b = color.b * alpha + b * (1.0f - alpha);
                a = alpha + a * (1.0f - alpha);
            };
            if (!shadow.empty()) over(shadowColor, shadow[i]);
            if (!outline.empty()) over(outlineColor, outline[i]);
            over(fillColor, fill[i]);
            if (a <= 0.0f) continue;

            unsigned char* pixel = &rgba[(outRow + regionLeft + x) * 4];
            pixel[0] = static_cast<unsigned char>(std::clamp(r / a, 0.0f, 1.0f) * 255.0f + 0.5f);
            pixel[1] = static_cast<unsigned char>(std::clamp(g / a, 0.0f, 1.0f) * 255.0f + 0.5f);
            pixel[2] = static_cast<unsigned char>(std::clamp(b / a, 0.0f, 1.0f) * 255.0f + 0.5f);
            pixel[3] = static_cast<unsigned char>(std::clamp(a, 0.0f, 1.0f) * 255.0f + 0.5f);
        }
    }
    return true;
}

} // namespace Kutil
