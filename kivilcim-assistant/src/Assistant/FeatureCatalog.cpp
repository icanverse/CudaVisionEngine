#include "Assistant/FeatureCatalog.h"

#include "Plugin/ContentRegistry.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

namespace Kassist {

namespace {

constexpr std::size_t MINIMUM_PLUGIN_EXAMPLES = 8;      // özellik başına; azı iyi ayrılmaz
constexpr std::size_t MAXIMUM_PLUGIN_EXAMPLES = 100;
constexpr std::size_t MAXIMUM_PLUGIN_FEATURES = 16;     // dosya başına

// Satırın sözcükleri; tırnak içi tek parçadır.
std::vector<std::string> fields(const std::string& line) {
    std::vector<std::string> result;
    std::size_t i = 0;
    while (i < line.size()) {
        if (std::isspace(static_cast<unsigned char>(line[i])) != 0) {
            ++i;
            continue;
        }
        const bool quoted = line[i] == '"';
        const std::size_t begin = quoted ? i + 1 : i;
        std::size_t end = begin;
        while (end < line.size() && (quoted ? line[end] != '"' : std::isspace(static_cast<unsigned char>(line[end])) == 0)) ++end;
        result.push_back(line.substr(begin, end - begin));
        i = quoted ? end + 1 : end;
    }
    return result;
}

void addPatterns(const std::vector<std::string>& line, std::size_t from, WordPatterns& target) {
    for (std::size_t i = from; i < line.size(); ++i) {
        std::istringstream stream(line[i]);
        std::vector<std::string> words;
        for (std::string word; stream >> word;) words.push_back(word);
        if (!words.empty()) target.patterns.push_back(std::move(words));
    }
}

bool matchesWord(const std::string& pattern, const std::string& word) {
    if (pattern.back() != '*') return word == pattern;
    return word.starts_with(std::string_view(pattern).substr(0, pattern.size() - 1));
}

} // namespace

bool WordPatterns::matches(const std::vector<std::string>& words) const {
    for (const std::vector<std::string>& pattern : patterns) {
        for (std::size_t start = 0; start + pattern.size() <= words.size(); ++start) {
            std::size_t i = 0;
            while (i < pattern.size() && matchesWord(pattern[i], words[start + i])) ++i;
            if (i == pattern.size()) return true;
        }
    }
    return false;
}

std::string Feature::option(const std::vector<std::string>& words) const {
    for (const auto& [name, patterns] : options) {
        if (patterns.matches(words)) return name;
    }
    return "";
}

bool FeatureCatalog::load(const std::filesystem::path& file, std::string& error) {
    list.clear();
    examples.clear();
    paintWords.clear();
    shared.clear();
    colors.clear();
    if (read(file, "", error)) return true;
    list.clear();
    return false;
}

bool FeatureCatalog::loadPlugin(const std::filesystem::path& file, const std::string& pluginId, std::string& error) {
    const std::size_t features = list.size();
    const std::size_t sentences = examples.size();
    if (read(file, pluginId, error)) return true;
    list.resize(features);
    examples.resize(sentences);
    return false;
}

void FeatureCatalog::loadPlugins() {
    for (const Kplugin::ContentItem& item : Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::ASSISTANT)) {
        std::string error;
        if (!loadPlugin(item.file, item.pluginId, error)) std::cerr << "[Kus] " << item.id << ": " << error << "\n";
    }
}

bool FeatureCatalog::read(const std::filesystem::path& file, const std::string& pluginId, std::string& error) {
    const bool plugin = !pluginId.empty();
    const std::size_t before = list.size();
    std::ifstream stream(file);
    if (!stream) {
        error = "özellik kataloğu açılamadı";
        return false;
    }
    std::string line;
    int number = 0;
    std::size_t sentences = 0;
    bool header = false;
    enum class Block { NONE, FEATURE, OUT_OF_SCOPE } block = Block::NONE;
    const auto fail = [&](const std::string& message) {
        error = "özellik kataloğu, satır " + std::to_string(number) + ": " + message;
        return false;
    };
    while (std::getline(stream, line)) {
        ++number;
        if (number == 1 && line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);
        const std::vector<std::string> words = fields(line);
        if (words.empty() || words[0].starts_with("#")) continue;
        const std::string& key = words[0];
        if (!header) {
            if (words.size() != 2 || key != "KVLCM_KUS" || words[1] != "1") return fail("KVLCM_KUS 1 bekleniyordu");
            header = true;
        } else if (block == Block::NONE) {
            if (plugin && key != "OZELLIK") return fail("eklentide yalnızca OZELLIK blokları olur: '" + key + "'");
            if (key == "BOYA" && words.size() > 3) {
                paintWords.emplace_back(Paint{words[1], static_cast<float>(std::atof(words[2].c_str()))}, WordPatterns{});
                addPatterns(words, 3, paintWords.back().second);
            } else if (key == "SOZCUK" && words.size() > 2) addPatterns(words, 2, shared[words[1]]);
            else if (key == "RENK" && words.size() > 2) {
                colors.emplace_back(words[1], WordPatterns{});
                addPatterns(words, 2, colors.back().second);
            } else if (key == "OZELLIK" && words.size() == 4) {
                const std::string id = plugin ? pluginId + "/" + words[1] : words[1];
                if (find(id) != nullptr) return fail("özellik iki kez: " + words[1]);
                if (plugin && list.size() - before >= MAXIMUM_PLUGIN_FEATURES) return fail("çok fazla özellik");
                Feature feature;
                feature.id = id;
                feature.nameTr = words[2];
                feature.nameEn = words[3];
                list.push_back(std::move(feature));
                block = Block::FEATURE;
            } else if (key == "KAPSAM_DISI") block = Block::OUT_OF_SCOPE;
            else return fail("beklenmeyen satır '" + key + "'");
        } else if (key == "SON") {
            if (block == Block::FEATURE && list.back().action.empty()) return fail("EYLEM eksik: " + list.back().id);
            if (plugin && sentences < MINIMUM_PLUGIN_EXAMPLES) {
                return fail("en az " + std::to_string(MINIMUM_PLUGIN_EXAMPLES) + " örnek gerekir: " + list.back().id);
            }
            sentences = 0;
            block = Block::NONE;
        } else if (key == "ORNEK") {
            // Kendi örneklerimiz model dosyasındadır (tools/kus_model_uret.py), eklentininkiler burada toplanır.
            const bool collected = plugin || (block == Block::FEATURE && list.back().learned);
            for (std::size_t i = 1; collected && i < words.size(); ++i) {
                if (++sentences > MAXIMUM_PLUGIN_EXAMPLES && plugin) return fail("çok fazla örnek: " + list.back().id);
                examples.emplace_back(list.back().id, lower(words[i]));
            }
        } else if (block == Block::FEATURE) {
            Feature& feature = list.back();
            if (key == "EYLEM" && words.size() > 1) {
                feature.action = words[1];
                if (plugin && ((words[1] != "ayar" && words[1] != "onayar") || words.size() < 3)) return fail("EYLEM ayar ya da onayar olmalı");
                for (std::size_t i = 2; i < words.size(); ++i) {
                    // Eklentinin kendi ayarı kısa adıyla yazılabilir: "parlama" → "com.ornek.film/parlama"
                    const bool local = plugin && i == 2 && words[i].find_first_of("./") == std::string::npos;
                    feature.action += " " + (local ? pluginId + "/" + words[i] : words[i]);
                }
            } else if (key == "YON" && words.size() == 2) feature.fixedDirection = words[1].starts_with("-") ? -1 : 1;
            else if (key == "OGREN" && !plugin) feature.learned = true;
            else if (key == "DUZELT") feature.corrective = true;
            else if (key == "ARTIR") addPatterns(words, 1, feature.increase);
            else if (key == "AZALT") addPatterns(words, 1, feature.decrease);
            else if (key == "COK") addPatterns(words, 1, feature.plentiful);
            else if (key == "AZ") addPatterns(words, 1, feature.scarce);
            else if (key == "TERIM") addPatterns(words, 1, feature.terms);
            else if (key == "SECENEK" && words.size() > 2) {
                feature.options.emplace_back(words[1], WordPatterns{});
                addPatterns(words, 2, feature.options.back().second);
            }
            else return fail("beklenmeyen satır '" + key + "'");
        } else {
            return fail("beklenmeyen satır '" + key + "'");
        }
    }
    if (!header || list.size() == before) return fail("boş katalog");
    if (block != Block::NONE) return fail("SON eksik");
    return true;
}

const Feature* FeatureCatalog::find(const std::string& id) const {
    const auto found = std::find_if(list.begin(), list.end(), [&](const Feature& feature) { return feature.id == id; });
    return found == list.end() ? nullptr : &*found;
}

const WordPatterns& FeatureCatalog::words(const std::string& name) const {
    static const WordPatterns empty;
    const auto found = shared.find(name);
    return found == shared.end() ? empty : found->second;
}

std::string FeatureCatalog::color(const std::vector<std::string>& words) const {
    // Önce asıl renk adı: "yeşil çimen" ve "gökyüzü daha mavi" tek renge iner; sıra dosyadaki sıradır.
    for (const auto& [name, patterns] : colors) {
        if (patterns.matches(words)) return name;
    }
    return "";
}

std::vector<FeatureCatalog::Paint> FeatureCatalog::paints(const std::vector<std::string>& words) const {
    std::vector<Paint> result;
    for (const std::string& word : words) {
        for (const auto& [paint, patterns] : paintWords) {
            if (!patterns.matches({word})) continue;
            if (result.empty() || result.back().code != paint.code) result.push_back(paint);
            break;
        }
    }
    return result;
}

std::string FeatureCatalog::lower(std::string_view text) {
    static constexpr std::string_view TURKISH[] = {"ç", "ğ", "ı", "ö", "ş", "ü", "Ç", "Ğ", "İ", "Ö", "Ş", "Ü"};
    const bool turkish = std::any_of(std::begin(TURKISH), std::end(TURKISH), [&](std::string_view letter) {
        return text.find(letter) != std::string_view::npos;
    });
    std::string result;
    result.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        const auto next = i + 1 < text.size() ? static_cast<unsigned char>(text[i + 1]) : 0;
        if (c == 'I') result += turkish ? "ı" : "i";
        else if (c < 0x80) result += static_cast<char>(std::tolower(c));
        else if (c == 0xC3 && next >= 0x80 && next <= 0x9E && next != 0x97) {   // À-Þ
            result += static_cast<char>(c);
            result += static_cast<char>(next + 0x20);
            ++i;
        } else if (c == 0xC4 && next == 0xB0) {   // İ
            result += 'i';
            ++i;
        } else if ((c == 0xC4 && next == 0x9E) || (c == 0xC5 && next == 0x9E)) {   // Ğ, Ş
            result += static_cast<char>(c);
            result += static_cast<char>(next + 1);
            ++i;
        } else if (c == 0xCC && next == 0x87) {   // ayrık yazılmış İ'nin noktası
            ++i;
        } else {
            result += static_cast<char>(c);
        }
    }
    return result;
}

std::vector<std::string> FeatureCatalog::split(std::string_view lowerText) {
    std::vector<std::string> result;
    std::string word;
    const auto flush = [&] {
        if (!word.empty()) result.push_back(std::move(word));
        word.clear();
    };
    for (std::size_t i = 0; i < lowerText.size(); ++i) {
        const auto c = static_cast<unsigned char>(lowerText[i]);
        if (lowerText.substr(i).starts_with("\xE2\x80\x99")) i += 2;   // ’ : "mavi’yi" → "maviyi"
        else if (c == '\'') continue;
        else if (c >= 0x80 || std::isalnum(c) != 0 || (c == '&' && !word.empty())) word += static_cast<char>(c);
        else flush();
    }
    flush();
    return result;
}

} // namespace Kassist
