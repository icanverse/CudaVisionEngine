#include "Processing/LightEffectPackage.h"

#include "Plugin/KvlcmText.h"
#include "Render/AdjustmentRegistry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace Kui {

namespace {

constexpr std::array<std::pair<const char*, Kutil::StyleKind>, 9> STYLES = {{
    {"golge", Kutil::StyleKind::SHADOW}, {"ic_golge", Kutil::StyleKind::INNER_SHADOW}, {"isima", Kutil::StyleKind::GLOW},
    {"ic_isima", Kutil::StyleKind::INNER_GLOW}, {"kontur", Kutil::StyleKind::STROKE}, {"renk_kaplama", Kutil::StyleKind::COLOR},
    {"kabartma", Kutil::StyleKind::BEVEL}, {"neon", Kutil::StyleKind::NEON}, {"kenar_isigi", Kutil::StyleKind::RIM}}};
constexpr std::array<std::pair<const char*, LightEffectPackage::Area>, 4> AREAS = {{
    {"tum", LightEffectPackage::Area::ALL}, {"ozne", LightEffectPackage::Area::SUBJECT},
    {"disari", LightEffectPackage::Area::OUTSIDE}, {"cizgi", LightEffectPackage::Area::LINE}}};
constexpr std::array STYLE_KEYS = {"renk", "renk2", "guc", "boy", "uzaklik", "aci", "miktar", "bicim"};

bool parseColor(const std::string& text, float (&color)[3]) {
    if (text.size() != 7 || text[0] != '#' || text.find_first_not_of("0123456789abcdefABCDEF", 1) != std::string::npos) return false;
    for (int c = 0; c < 3; ++c) color[c] = static_cast<float>(std::stoi(text.substr(1 + c * 2, 2), nullptr, 16)) / 255.0f;
    return true;
}

std::string colorText(const float (&color)[3]) {
    char text[8];
    const auto byte = [&](int c) { return static_cast<int>(std::lround(std::clamp(color[c], 0.0f, 1.0f) * 255.0f)); };
    std::snprintf(text, sizeof(text), "#%02x%02x%02x", byte(0), byte(1), byte(2));
    return text;
}

// "a", "b*guc", "a+b*guc"
bool parseAmount(const std::string& text, LightEffectPackage::Value& value) {
    constexpr const char* POWER = "*guc";
    value = {};
    if (Kplugin::parseNumber(text, value.base)) return true;
    value.base = 0.0f;      // okunamayan metnin baştaki sayısı yazılmış olabilir
    if (text.size() <= 4 || text.compare(text.size() - 4, 4, POWER) != 0) return false;
    const std::string body = text.substr(0, text.size() - 4);
    const std::size_t plus = body.find('+', 1);
    if (plus == std::string::npos) return Kplugin::parseNumber(body, value.factor);
    return Kplugin::parseNumber(body.substr(0, plus), value.base) && Kplugin::parseNumber(body.substr(plus + 1), value.factor);
}

bool parseSettings(const std::vector<std::string>& tokens, std::size_t from, LightEffectPackage::Settings& out, std::string& error) {
    for (std::size_t i = from; i < tokens.size(); ++i) {
        std::string key, text;
        if (!Kplugin::splitKeyValue(tokens[i], key, text)) {
            error = "değerler anahtar=değer biçiminde olmalı: " + tokens[i];
            return false;
        }
        LightEffectPackage::Value value;
        if (text == "renk1") value.color = 1;
        else if (text == "renk2") value.color = 2;
        else if (!parseAmount(text, value)) value.text = text;
        out.emplace_back(key, value);
    }
    return true;
}

} // namespace

bool LightEffectPackage::needsSubject() const {
    return std::any_of(members.begin(), members.end(), [](const Member& member) { return member.area != Area::ALL; });
}

bool LightEffectPackage::load(const std::filesystem::path& file, LightEffectPackage& out, std::string& error) {
    std::ifstream stream(file, std::ios::binary);
    if (!stream) {
        error = "ışık efekti dosyası açılamadı";
        return false;
    }
    std::ostringstream text;
    text << stream.rdbuf();
    return parse(text.str(), out, error);
}

bool LightEffectPackage::parse(const std::string& text, LightEffectPackage& out, std::string& error) {
    out = {};
    std::vector<Kplugin::KvlcmLine> lines;
    if (!Kplugin::parseKvlcmLines(text, lines, error)) return false;
    if (lines.empty() || lines.front().tokens != std::vector<std::string>{"KVLCM_ISIK", "1"}) {
        error = "ilk satır 'KVLCM_ISIK 1' olmalı";
        return false;
    }
    for (std::size_t i = 1; i < lines.size(); ++i) {
        const std::vector<std::string>& tokens = lines[i].tokens;
        const std::string where = std::to_string(lines[i].number) + ". satır: ";
        const auto fail = [&](const std::string& message) {
            error = where + message;
            return false;
        };
        const std::string& word = tokens.front();
        if (word == "RENK" && (tokens.size() == 2 || tokens.size() == 3)) {
            out.secondColor = tokens.size() == 3;
            if (!parseColor(tokens[1], out.color) || (out.secondColor && !parseColor(tokens[2], out.color2))) return fail("renk #rrggbb olmalı");
        } else if (word == "KATMAN" && tokens.size() >= 4) {
            const auto area = std::find_if(AREAS.begin(), AREAS.end(), [&](const auto& known) { return tokens[1] == known.first; });
            if (area == AREAS.end()) return fail("bilinmeyen alan '" + tokens[1] + "' (tum, ozne, disari, cizgi)");
            Member member;
            member.area = area->second;
            member.nameTr = tokens[2];
            member.nameEn = tokens[3];
            Settings settings;
            if (!parseSettings(tokens, 4, settings, error)) return fail(error);
            for (const auto& [key, value] : settings) {
                if (key != "yumusaklik" || !value.text.empty()) return fail("KATMAN satırında yalnızca yumusaklik=sayı olur");
                member.softness = std::clamp(value.base, 0.0f, 0.2f);
            }
            out.members.push_back(std::move(member));
        } else if (word == "AYAR" && tokens.size() >= 2 && !out.members.empty()) {
            Settings settings;
            if (!parseSettings(tokens, 2, settings, error)) return fail(error);
            if (const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(tokens[1])) {
                for (const auto& [key, value] : settings) {
                    if (definition->parameterIndex(key) < 0) return fail(tokens[1] + " ayarında '" + key + "' parametresi yok");
                }
            }
            out.members.back().adjustments.emplace_back(tokens[1], std::move(settings));
        } else if (word == "STIL" && tokens.size() >= 2 && !out.members.empty()) {
            const auto style = std::find_if(STYLES.begin(), STYLES.end(), [&](const auto& known) { return tokens[1] == known.first; });
            if (style == STYLES.end()) return fail("bilinmeyen stil '" + tokens[1] + "'");
            if (out.members.back().area == Area::ALL) return fail("stilin kenarı için alan gerekir (ozne, disari, cizgi)");
            Settings settings;
            if (!parseSettings(tokens, 2, settings, error)) return fail(error);
            for (const auto& [key, value] : settings) {
                if (std::find(STYLE_KEYS.begin(), STYLE_KEYS.end(), key) == STYLE_KEYS.end()) return fail("stilde '" + key + "' anahtarı yok");
                const bool colored = key == "renk" || key == "renk2";
                float parsed[3];
                if (colored ? value.color == 0 && !parseColor(value.text, parsed) : value.color != 0 || !value.text.empty()) return fail("'" + key + "' değeri okunamadı");
            }
            out.members.back().styles.emplace_back(style->second, std::move(settings));
        } else {
            return fail("beklenmeyen satır '" + word + "' (RENK, KATMAN, AYAR, STIL)");
        }
    }
    if (out.members.empty()) {
        error = "ışık efektinde KATMAN satırı yok";
        return false;
    }
    return true;
}

void LightEffectPackage::apply(const Member& member, const Kdata::LightEffectTag& tag, float projectWidth, Kdata::Layer& layer) {
    const auto number = [&](const Value& value) { return value.base + value.factor * tag.power; };
    // Kullanıcının katmanda yaptığı seçimler (gizleme, maske) kalır: aynı ayar yerinde güncellenir.
    for (std::size_t i = 0; i < member.adjustments.size(); ++i) {
        const auto& [id, settings] = member.adjustments[i];
        const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(id);
        if (definition == nullptr) continue;
        auto target = std::find_if(layer.adjustments.begin(), layer.adjustments.end(), [&](const Kdata::LayerAdjustment& adjustment) { return adjustment.kind == id; });
        if (target == layer.adjustments.end()) {
            layer.adjustments.push_back({});
            target = layer.adjustments.end() - 1;
            target->kind = id;
        }
        for (const auto& [key, value] : settings) {
            const Krender::ParameterDefinition& parameter = definition->parameters[static_cast<std::size_t>(definition->parameterIndex(key))];
            if (parameter.isText()) target->setText(key, value.color == 1 ? colorText(tag.color) : value.color == 2 ? colorText(tag.color2) : value.text);
            else target->setValue(key, std::clamp(number(value), parameter.minimum, parameter.maximum));
        }
    }
    for (const auto& [kind, settings] : member.styles) {
        Kutil::StyleEffect& effect = layer.styles.at(kind);
        effect.enabled = true;
        for (const auto& [key, value] : settings) {
            if (key == "renk" || key == "renk2") {
                float fixed[3] = {};
                parseColor(value.text, fixed);
                const float (&source)[3] = value.color == 1 ? tag.color : value.color == 2 ? tag.color2 : fixed;
                std::copy(std::begin(source), std::end(source), key == "renk" ? effect.color : effect.color2);
            } else if (key == "guc") effect.opacity = std::clamp(number(value), 0.0f, 3.0f);
            else if (key == "boy") effect.size = number(value) * projectWidth;
            else if (key == "uzaklik") effect.distance = number(value) * projectWidth;
            else if (key == "aci") effect.angle = number(value);
            else if (key == "miktar") effect.amount = number(value);
            else if (key == "bicim") effect.mode = static_cast<int>(number(value));
        }
    }
}

} // namespace Kui
