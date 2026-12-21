#include "Render/AdjustmentPreset.h"

#include "Plugin/KvlcmText.h"
#include "Render/AdjustmentRegistry.h"

#include <fstream>
#include <sstream>

namespace Krender {

bool AdjustmentPreset::load(const std::filesystem::path& file, AdjustmentPreset& out, std::string& error) {
    std::ifstream stream(file, std::ios::binary);
    if (!stream) {
        error = "ön ayar dosyası açılamadı";
        return false;
    }
    std::ostringstream text;
    text << stream.rdbuf();
    return parse(text.str(), out, error);
}

bool AdjustmentPreset::parse(const std::string& text, AdjustmentPreset& out, std::string& error) {
    out = AdjustmentPreset{};
    std::vector<Kplugin::KvlcmLine> lines;
    if (!Kplugin::parseKvlcmLines(text, lines, error)) return false;
    if (lines.empty() || lines.front().tokens.size() != 2 || lines.front().tokens[0] != "KVLCM_ONAYAR" ||
        lines.front().tokens[1] != "1") {
        error = "ilk satır 'KVLCM_ONAYAR 1' olmalı";
        return false;
    }

    for (std::size_t i = 1; i < lines.size(); ++i) {
        const Kplugin::KvlcmLine& line = lines[i];
        const std::string where = std::to_string(line.number) + ". satır: ";
        const std::string& word = line.tokens.front();
        if (word == "AD" && (line.tokens.size() == 2 || line.tokens.size() == 3)) {
            out.nameTr = line.tokens[1];
            if (line.tokens.size() == 3) out.nameEn = line.tokens[2];
        } else if (word == "AYAR" && line.tokens.size() >= 2) {
            PresetAdjustment adjustment;
            adjustment.id = line.tokens[1];
            const AdjustmentDefinition* definition = AdjustmentRegistry::find(adjustment.id);
            for (std::size_t t = 2; t < line.tokens.size(); ++t) {
                std::string key;
                std::string value;
                float number = 0.0f;
                if (!Kplugin::splitKeyValue(line.tokens[t], key, value) || !Kplugin::parseNumber(value, number)) {
                    error = where + "değerler anahtar=sayı biçiminde olmalı: " + line.tokens[t];
                    return false;
                }
                if (definition != nullptr && definition->parameterIndex(key) < 0) {
                    error = where + adjustment.id + " ayarında '" + key + "' parametresi yok";
                    return false;
                }
                adjustment.values.emplace_back(key, number);
            }
            out.adjustments.push_back(std::move(adjustment));
        } else {
            error = where + "beklenmeyen satır '" + word + "' (AD, AYAR)";
            return false;
        }
    }
    if (out.adjustments.empty()) {
        error = "ön ayarda AYAR satırı yok";
        return false;
    }
    return true;
}

} // namespace Krender
