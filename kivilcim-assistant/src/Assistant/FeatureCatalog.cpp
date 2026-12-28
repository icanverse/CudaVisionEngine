#include "Assistant/FeatureCatalog.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

namespace Kassist {

namespace {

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

bool FeatureCatalog::load(const std::filesystem::path& file, std::string& error) {
    list.clear();
    shared.clear();
    colors.clear();
    std::ifstream stream(file);
    if (!stream) {
        error = "özellik kataloğu açılamadı";
        return false;
    }
    std::string line;
    int number = 0;
    bool header = false;
    enum class Block { NONE, FEATURE, OUT_OF_SCOPE } block = Block::NONE;
    const auto fail = [&](const std::string& message) {
        error = "özellik kataloğu, satır " + std::to_string(number) + ": " + message;
        list.clear();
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
            if (key == "SOZCUK" && words.size() > 2) addPatterns(words, 2, shared[words[1]]);
            else if (key == "RENK" && words.size() > 2) {
                colors.emplace_back(words[1], WordPatterns{});
                addPatterns(words, 2, colors.back().second);
            } else if (key == "OZELLIK" && words.size() == 4) {
                if (find(words[1]) != nullptr) return fail("özellik iki kez: " + words[1]);
                Feature feature;
                feature.id = words[1];
                feature.nameTr = words[2];
                feature.nameEn = words[3];
                list.push_back(std::move(feature));
                block = Block::FEATURE;
            } else if (key == "KAPSAM_DISI") block = Block::OUT_OF_SCOPE;
            else return fail("beklenmeyen satır '" + key + "'");
        } else if (key == "SON") {
            if (block == Block::FEATURE && list.back().action.empty()) return fail("EYLEM eksik: " + list.back().id);
            block = Block::NONE;
        } else if (key == "ORNEK") {
            // örnekler model dosyasındadır (tools/kus_model_uret.py)
        } else if (block == Block::FEATURE) {
            Feature& feature = list.back();
            if (key == "EYLEM" && words.size() > 1) {
                feature.action = words[1];
                for (std::size_t i = 2; i < words.size(); ++i) feature.action += " " + words[i];
            } else if (key == "YON" && words.size() == 2) feature.fixedDirection = words[1].starts_with("-") ? -1 : 1;
            else if (key == "DUZELT") feature.corrective = true;
            else if (key == "ARTIR") addPatterns(words, 1, feature.increase);
            else if (key == "AZALT") addPatterns(words, 1, feature.decrease);
            else if (key == "COK") addPatterns(words, 1, feature.plentiful);
            else if (key == "AZ") addPatterns(words, 1, feature.scarce);
            else if (key == "TERIM") addPatterns(words, 1, feature.terms);
            else return fail("beklenmeyen satır '" + key + "'");
        } else {
            return fail("beklenmeyen satır '" + key + "'");
        }
    }
    if (!header || list.empty()) return fail("boş katalog");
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
