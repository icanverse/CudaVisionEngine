#include "Presentation/PresentationTemplate.h"

#include "Platform/Locale.h"
#include "Plugin/ContentRegistry.h"
#include "Plugin/KvlcmText.h"
#include "Theme/SircaTheme.h"

#include "imgui.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>

namespace Kui {

namespace {

constexpr const char* HEADER = "KVLCM_SUNUM_SABLONU";
constexpr int MAX_PAGES = 64;
constexpr int MAX_SIDE = 8192;

bool readFile(const std::filesystem::path& file, std::string& text) {
    std::ifstream stream(file, std::ios::binary);
    if (!stream) return false;
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    text = buffer.str();
    return true;
}

bool parseColor(const std::string& value, float* rgba, int minCount) {
    std::vector<std::string> parts;
    std::string current;
    for (const char c : value) {
        if (c == ',') {
            parts.push_back(current);
            current.clear();
        } else {
            current += c;
        }
    }
    parts.push_back(current);
    if (static_cast<int>(parts.size()) < minCount || parts.size() > 4) return false;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        float number = 0.0f;
        if (!Kplugin::parseNumber(parts[i], number)) return false;
        rgba[i] = std::clamp(number, 0.0f, 1.0f);
    }
    return true;
}

std::string at(int line, const std::string& message) {
    return std::to_string(line) + ". satır: " + message;
}

struct Cache {
    std::vector<PresentationTemplate> templates;
    std::size_t contentSignature = static_cast<std::size_t>(-1);
};

Cache& cache() {
    static Cache instance;
    return instance;
}

} // namespace

bool PresentationTemplates::parse(const std::filesystem::path& file, PresentationTemplate& out, std::string& error) {
    std::string text;
    if (!readFile(file, text)) {
        error = "dosya okunamadı";
        return false;
    }
    std::vector<Kplugin::KvlcmLine> lines;
    if (!Kplugin::parseKvlcmLines(text, lines, error)) return false;
    if (lines.empty() || lines[0].tokens.size() < 2 || lines[0].tokens[0] != HEADER || lines[0].tokens[1] != "1") {
        error = "ilk satır 'KVLCM_SUNUM_SABLONU 1' olmalı";
        return false;
    }

    out = PresentationTemplate{};
    TemplatePage* page = nullptr;
    const std::filesystem::path folder = file.parent_path();
    for (std::size_t i = 1; i < lines.size(); ++i) {
        const Kplugin::KvlcmLine& line = lines[i];
        const std::vector<std::string>& words = line.tokens;
        const std::string& keyword = words[0];

        if (page == nullptr) {
            if (keyword == "AD" && words.size() >= 2) {
                out.nameTr = words[1];
                if (words.size() >= 3) out.nameEn = words[2];
            } else if (keyword == "ACIKLAMA" && words.size() >= 2) {
                out.descriptionTr = words[1];
                if (words.size() >= 3) out.descriptionEn = words[2];
            } else if (keyword == "BOYUT" && words.size() >= 3) {
                if (!Kplugin::parseInteger(words[1], out.width) || !Kplugin::parseInteger(words[2], out.height) ||
                    out.width < 16 || out.height < 16 || out.width > MAX_SIDE || out.height > MAX_SIDE) {
                    error = at(line.number, "BOYUT 16-8192 piksel arasında iki tam sayı olmalı");
                    return false;
                }
            } else if (keyword == "SAYFA") {
                if (static_cast<int>(out.pages.size()) >= MAX_PAGES) {
                    error = at(line.number, "en çok " + std::to_string(MAX_PAGES) + " sayfa");
                    return false;
                }
                out.pages.emplace_back();
                page = &out.pages.back();
                page->name = words.size() >= 2 ? words[1] : std::string(Kcore::tr("Sayfa ")) + std::to_string(out.pages.size());
            } else {
                error = at(line.number, "bilinmeyen komut '" + keyword + "'");
                return false;
            }
            continue;
        }

        if (keyword == "SON") {
            page = nullptr;
        } else if (keyword == "ZEMIN" && words.size() >= 4) {
            for (int c = 0; c < 3; ++c) {
                float value = 0.0f;
                if (!Kplugin::parseNumber(words[1 + c], value)) {
                    error = at(line.number, "ZEMIN üç sayı (0-1) bekler");
                    return false;
                }
                page->background[c] = std::clamp(value, 0.0f, 1.0f);
            }
        } else if (keyword == "GORSEL" && words.size() >= 2) {
            const std::filesystem::path relative = std::filesystem::u8path(words[1]);
            if (relative.is_absolute() || relative.has_root_name() || words[1].find("..") != std::string::npos) {
                error = at(line.number, "GORSEL yolu şablonun yanında ve göreli olmalı");
                return false;
            }
            page->image = folder / relative;
            std::error_code code;
            if (!std::filesystem::is_regular_file(page->image, code)) {
                error = at(line.number, "görsel bulunamadı: " + words[1]);
                return false;
            }
        } else if (keyword == "METIN" && words.size() >= 5) {
            TemplateText item;
            item.text = words[1];
            // "\n" satır sonudur.
            for (std::size_t at = item.text.find("\\n"); at != std::string::npos; at = item.text.find("\\n", at + 1)) {
                item.text.replace(at, 2, "\n");
            }
            int size = 0;
            if (!Kplugin::parseNumber(words[2], item.x) || !Kplugin::parseNumber(words[3], item.y) ||
                !Kplugin::parseInteger(words[4], size) || size < 4 || size > 2000) {
                error = at(line.number, "METIN \"metin\" x y boyut bekler");
                return false;
            }
            item.style.fontSize = size;
            item.style.alignment = Kutil::TextAlignment::CENTER;
            for (std::size_t w = 5; w < words.size(); ++w) {
                std::string key, value;
                if (!Kplugin::splitKeyValue(words[w], key, value)) {
                    if (words[w] == "kalin") item.style.isBold = true;
                    else if (words[w] == "italik") item.style.isItalic = true;
                    else if (words[w] == "alti_cizili") item.style.isUnderline = true;
                    else {
                        error = at(line.number, "bilinmeyen seçenek '" + words[w] + "'");
                        return false;
                    }
                    continue;
                }
                bool ok = true;
                if (key == "renk") ok = parseColor(value, item.style.color, 3);
                else if (key == "hiza") {
                    if (value == "sol") item.style.alignment = Kutil::TextAlignment::LEFT;
                    else if (value == "orta") item.style.alignment = Kutil::TextAlignment::CENTER;
                    else if (value == "sag") item.style.alignment = Kutil::TextAlignment::RIGHT;
                    else ok = false;
                } else if (key == "genislik") ok = Kplugin::parseNumber(value, item.boxWidth);
                else if (key == "aralik") ok = Kplugin::parseNumber(value, item.style.lineSpacing);
                else if (key == "yazi_tipi") item.style.fontFamily = value;
                else ok = false;
                if (!ok) {
                    error = at(line.number, "geçersiz seçenek '" + words[w] + "'");
                    return false;
                }
            }
            item.x = std::clamp(item.x, 0.0f, 1.0f);
            item.y = std::clamp(item.y, 0.0f, 1.0f);
            item.boxWidth = std::clamp(item.boxWidth, 0.0f, 1.0f);
            // Kutu metninde de x hizaya göre çapadır; katman kutunun sol kenarını bekler.
            if (item.boxWidth > 0.0f) {
                if (item.style.alignment == Kutil::TextAlignment::CENTER) item.x -= item.boxWidth * 0.5f;
                else if (item.style.alignment == Kutil::TextAlignment::RIGHT) item.x -= item.boxWidth;
                item.x = std::clamp(item.x, 0.0f, 1.0f - item.boxWidth);
            }
            page->texts.push_back(std::move(item));
        } else {
            error = at(line.number, "bilinmeyen sayfa komutu '" + keyword + "'");
            return false;
        }
    }
    if (page != nullptr) {
        error = "son SAYFA bloğu SON ile kapanmamış";
        return false;
    }
    if (out.nameTr.empty()) {
        error = "AD satırı yok";
        return false;
    }
    if (out.pages.empty()) {
        error = "en az bir SAYFA gerekli";
        return false;
    }
    return true;
}

const std::vector<PresentationTemplate>& PresentationTemplates::available() {
    Cache& state = cache();
    const std::vector<Kplugin::ContentItem> items =
        Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::PRESENTATION_TEMPLATE);
    std::size_t signature = items.size();
    for (const Kplugin::ContentItem& item : items) signature = signature * 31 + std::hash<std::string>{}(item.id);
    if (signature == state.contentSignature) return state.templates;

    state.contentSignature = signature;
    state.templates.clear();
    for (const Kplugin::ContentItem& item : items) {
        PresentationTemplate entry;
        std::string error;
        if (!parse(item.file, entry, error)) {
            std::cerr << "[Sunum] Sablon okunamadi: " << item.id << " (" << error << ")\n";
            continue;
        }
        entry.id = item.id;
        entry.pluginId = item.pluginId;
        if (!item.nameTr.empty()) entry.nameTr = item.nameTr;
        if (!item.nameEn.empty()) entry.nameEn = item.nameEn;
        state.templates.push_back(std::move(entry));
    }
    return state.templates;
}

const PresentationTemplate* PresentationTemplates::find(const std::string& id) {
    for (const PresentationTemplate& entry : available()) {
        if (entry.id == id) return &entry;
    }
    return nullptr;
}

void PresentationTemplates::drawMiniature(ImDrawList* drawList, const PresentationTemplate& source, const TemplatePage& page,
                                          const ImVec2& min, const ImVec2& max) {
    const ImU32 background = ImGui::ColorConvertFloat4ToU32(
        ImVec4(page.background[0], page.background[1], page.background[2], 1.0f));
    drawList->AddRectFilled(min, max, background, 4.0f);
    const float width = max.x - min.x;
    const float height = max.y - min.y;
    const float scale = width / static_cast<float>(std::max(1, source.width));

    drawList->PushClipRect(min, max, true);
    ImFont* font = ImGui::GetFont();
    for (const TemplateText& text : page.texts) {
        const std::string content = Kcore::tr(text.text);
        const float size = std::max(4.0f, static_cast<float>(text.style.fontSize) * scale);
        const ImU32 color = ImGui::ColorConvertFloat4ToU32(
            ImVec4(text.style.color[0], text.style.color[1], text.style.color[2], text.style.color[3]));
        const float wrap = text.boxWidth > 0.0f ? text.boxWidth * width : 0.0f;
        const ImVec2 extent = font->CalcTextSizeA(size, FLT_MAX, wrap, content.c_str());
        float x = min.x + text.x * width;
        if (text.boxWidth <= 0.0f) {
            if (text.style.alignment == Kutil::TextAlignment::CENTER) x -= extent.x * 0.5f;
            else if (text.style.alignment == Kutil::TextAlignment::RIGHT) x -= extent.x;
        }
        drawList->AddText(font, size, ImVec2(x, min.y + text.y * height), color, content.c_str(), nullptr, wrap);
    }
    drawList->PopClipRect();
    if (!page.image.empty()) {
        // Görsel zemin küçük çizimde gösterilmez: köşede küçük işaret.
        const ImVec2 corner(max.x - 14.0f, min.y + 4.0f);
        drawList->AddRectFilled(corner, ImVec2(corner.x + 10.0f, corner.y + 8.0f), IM_COL32(255, 255, 255, 150), 1.5f);
    }
}

} // namespace Kui
