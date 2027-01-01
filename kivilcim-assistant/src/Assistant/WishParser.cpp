#include "Assistant/WishParser.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>

namespace Kassist {

namespace {

constexpr float TERM_BONUS = 0.6f;       // terim geçince özelliğin olasılığına eklenir
constexpr float TWO_COLORS_BONUS = 0.3f; // cümlede iki renk adı: renk değiştirme
constexpr std::size_t CANDIDATES = 3;
constexpr const char* AUTOMATIC = "otomatik";

bool digit(char c) { return c >= '0' && c <= '9'; }

// "%20", "20%", "yüzde 20", "20 percent"
float percentIn(const std::string& text, const std::vector<std::string>& words) {
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '%') continue;
        std::size_t after = i + 1;
        while (after < text.size() && text[after] == ' ') ++after;
        if (after < text.size() && digit(text[after])) return static_cast<float>(std::atof(text.c_str() + after));
        std::size_t before = i;
        while (before > 0 && (digit(text[before - 1]) || text[before - 1] == '.')) --before;
        if (before < i) return static_cast<float>(std::atof(text.c_str() + before));
    }
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (words[i] == "yüzde" && i + 1 < words.size() && digit(words[i + 1][0])) return static_cast<float>(std::atof(words[i + 1].c_str()));
        if (words[i] == "percent" && i > 0 && digit(words[i - 1][0])) return static_cast<float>(std::atof(words[i - 1].c_str()));
    }
    return 0.0f;
}

// Oranlar modelin bildiği sözler değildir; miktar kuralları onları ayrıca okur.
std::string withoutPercent(const std::string& text) {
    std::string result;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const bool number = digit(text[i]);
        if (text[i] != '%' && !number) {
            result += text[i];
            continue;
        }
        std::size_t end = i;
        while (end < text.size() && (digit(text[end]) || text[end] == '%' || ((text[end] == '.' || text[end] == ',') && end + 1 < text.size() && digit(text[end + 1])))) ++end;
        const std::string piece = text.substr(i, end - i);
        if (piece.find('%') == std::string::npos) result += piece;   // "80'ler"
        i = end - 1;
    }
    for (const std::string_view word : {"yüzde ", " percent"}) {
        if (const std::size_t at = result.find(word); at != std::string::npos) result.erase(at, word.size());
    }
    return result;
}

} // namespace

// "Gölgeleri aç ışıkları kıs": bağlaçsız iki istek, ilk eylemden sonra bölünür.
std::size_t WishParser::secondWish(const std::vector<std::string>& words) const {
    const auto hasTerm = [&](std::size_t from, std::size_t to) {
        const std::vector<std::string> range(words.begin() + static_cast<std::ptrdiff_t>(from), words.begin() + static_cast<std::ptrdiff_t>(to));
        return std::any_of(catalog.features().begin(), catalog.features().end(), [&](const Feature& feature) { return feature.terms.matches(range); });
    };
    const auto isVerb = [&](std::size_t i) {
        const std::vector<std::string> word{words[i]};
        return catalog.words("ARTIR").matches(word) || catalog.words("AZALT").matches(word) ||
               std::any_of(catalog.features().begin(), catalog.features().end(), [&](const Feature& feature) {
                   return feature.increase.matches(word) || feature.decrease.matches(word);
               });
    };
    for (std::size_t i = 1; i + 2 < words.size(); ++i) {
        if (!isVerb(i) || !hasTerm(0, i) || !hasTerm(i + 1, words.size())) continue;
        for (std::size_t j = i + 2; j < words.size(); ++j) {
            if (isVerb(j)) return i + 1;
        }
    }
    return 0;
}

// Noktalama ve bağlaçlardan böler: "çok karanlık, renkleri de canlandır" iki istektir.
std::vector<std::string> WishParser::parts(const std::string& lowerText) const {
    std::vector<std::string> sentences(1);
    for (std::size_t i = 0; i < lowerText.size(); ++i) {
        const char c = lowerText[i];
        const bool lastOfWord = i + 1 == lowerText.size() || lowerText[i + 1] == ' ' || lowerText[i + 1] == '\n';
        if (c == ',' || c == ';' || c == '\n' || c == '!' || c == '?' || (c == '.' && lastOfWord)) {
            if (c == ',' && !lastOfWord) sentences.back() += c;   // "1,5"
            else sentences.emplace_back();
        } else {
            sentences.back() += c;
        }
    }
    std::vector<std::string> result;
    const auto push = [&](std::string part) {
        const auto first = part.find_first_not_of(' ');
        if (first == std::string::npos) return;
        part = part.substr(first, part.find_last_not_of(' ') - first + 1);
        result.push_back(std::move(part));
    };
    for (const std::string& sentence : sentences) {
        std::vector<std::string> words;
        std::string word;
        for (const char c : sentence + " ") {
            if (c != ' ') word += c;
            else if (!word.empty()) {
                words.push_back(std::move(word));
                word.clear();
            }
        }
        // "black and white" içindeki bağlaç bölmez; cümlenin geri kalanı yine bölünür.
        const auto togetherAt = [&](std::size_t from) {
            std::size_t length = 0;
            for (const std::vector<std::string>& pattern : catalog.words("BIRLIKTE").patterns) {
                if (from + pattern.size() > words.size()) continue;
                std::string piece;
                for (std::size_t i = from; i < from + pattern.size(); ++i) piece += words[i] + " ";
                if (WordPatterns{{pattern}}.matches(FeatureCatalog::split(piece))) length = std::max(length, pattern.size());
            }
            return length;
        };
        std::string part;
        for (std::size_t i = 0; i < words.size(); ++i) {
            if (const std::size_t together = togetherAt(i); together > 0) {
                for (std::size_t end = i + together; i < end; ++i) part += words[i] + " ";
                --i;
                continue;
            }
            std::size_t skip = 0;
            for (const std::vector<std::string>& pattern : catalog.words("AYIR").patterns) {
                if (i + pattern.size() <= words.size() && std::equal(pattern.begin(), pattern.end(), words.begin() + static_cast<std::ptrdiff_t>(i))) {
                    skip = std::max(skip, pattern.size());
                }
            }
            if (skip > 0) {
                push(std::move(part));
                part.clear();
                i += skip - 1;
            } else {
                part += words[i] + " ";
            }
        }
        push(std::move(part));
    }
    for (std::size_t i = 0; i < result.size(); ++i) {
        const std::size_t second = secondWish(FeatureCatalog::split(result[i]));
        if (second == 0) continue;
        // Sözcük sırası ham metinde de aynıdır (yalnızca noktalama atılmıştır).
        std::size_t position = 0;
        for (std::size_t word = 0; word < second && position != std::string::npos; ++word) {
            position = result[i].find(' ', result[i].find_first_not_of(' ', position));
        }
        if (position == std::string::npos) continue;
        const std::string rest = result[i].substr(result[i].find_first_not_of(' ', position));
        result[i].resize(position);
        result.insert(result.begin() + static_cast<std::ptrdiff_t>(i) + 1, rest);
    }
    return result;
}

int WishParser::direction(const Feature& feature, const std::vector<std::string>& words) const {
    if (feature.fixedDirection != 0) return feature.fixedDirection;
    if (feature.increase.matches(words) && !catalog.words("AZALT").matches(words)) return 1;
    if (feature.decrease.matches(words)) return -1;
    const bool reversed = catalog.words("TERS").matches(words);     // "daha az parlak"
    const int adjective = feature.plentiful.matches(words) ? 1 : feature.scarce.matches(words) ? -1 : 0;
    if (adjective != 0 && reversed) return -adjective;
    if (feature.corrective && adjective != 0) return adjective;     // yeşil fazlaysa yeşili azalt (+1)
    if (catalog.words("AZALT").matches(words)) return -1;
    // "Sarıyı artır" değil "sarı olmuş": genel artırma sözü sıfatla birlikteyse sıfat belirler.
    if (adjective == 0) return catalog.words("ARTIR").matches(words) || feature.corrective ? 1 : 0;
    const bool complaint = catalog.words("YAKINMA").matches(words) || catalog.words("KESIN_YAKINMA").matches(words);
    const bool wish = catalog.words("ISTEK").matches(words);
    if (wish && !catalog.words("KESIN_YAKINMA").matches(words)) return adjective;
    return complaint || !wish ? -adjective : adjective;
}

Wish WishParser::understand(const std::string& part) const {
    Wish wish;
    wish.text = part;
    const std::vector<std::string> words = FeatureCatalog::split(part);
    if (words.empty()) return wish;

    std::vector<LanguageModel::Score> scores = model.classify(withoutPercent(part));
    std::vector<std::string> terms;
    for (const Feature& feature : catalog.features()) {
        if (feature.terms.matches(words)) terms.push_back(feature.id);
    }
    for (LanguageModel::Score& score : scores) {
        if (std::find(terms.begin(), terms.end(), score.feature) != terms.end()) {
            score.probability += TERM_BONUS / static_cast<float>(terms.size());
        }
    }
    // İki ayrı renk adı ("beyazı mor yap") renk değiştirmeyi güçlendirir; "siyah beyaz" gibi terimler önceliklidir.
    if (terms.empty() && catalog.paints(words).size() >= 2) {
        for (LanguageModel::Score& score : scores) {
            const Feature* feature = catalog.find(score.feature);
            if (feature != nullptr && feature->action == "renk_degistir") score.probability += TWO_COLORS_BONUS;
        }
    }
    std::stable_sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) { return a.probability > b.probability; });
    if (scores.empty()) return wish;

    wish.feature = scores.front().feature;
    wish.confidence = scores.front().probability;
    wish.question = wish.confidence >= CERTAIN ? Wish::Question::NONE : Wish::Question::FEATURE;
    for (const LanguageModel::Score& score : scores) {
        const Feature* feature = catalog.find(score.feature);
        if (feature != nullptr && wish.candidates.size() < CANDIDATES) wish.candidates.push_back({feature->id, direction(*feature, words)});
    }
    if (catalog.find(wish.feature) != nullptr) wish.direction = wish.candidates.front().direction;
    wish.strength = catalog.words("BIRAZ").matches(words) ? 0.5f : catalog.words("COKCA").matches(words) ? 1.6f : 1.0f;
    wish.percent = percentIn(part, words);
    wish.color = catalog.color(words);
    return wish;
}

Wish::Question WishParser::missing(const Wish& wish) const {
    const Feature* feature = catalog.find(wish.feature);
    if (feature == nullptr) return Wish::Question::NONE;   // kapsam dışı: soracak bir şey yok
    if (feature->action == "renk" && wish.color.empty()) return Wish::Question::COLOR;
    const bool directed = feature->action == "olcum" || feature->action == "renk";
    return directed && wish.direction == 0 ? Wish::Question::DIRECTION : Wish::Question::NONE;
}

void WishParser::choose(Wish& wish, const Wish::Candidate& candidate) const {
    wish.feature = candidate.feature;
    wish.direction = candidate.direction;
    wish.question = missing(wish);
}

std::vector<Wish> WishParser::parse(std::string_view text) const {
    std::vector<Wish> wishes;
    for (const std::string& part : parts(FeatureCatalog::lower(text))) wishes.push_back(understand(part));
    // "Kontrastı ve doygunluğu artır": eylem sondadır, öncekiler onu paylaşır.
    for (std::size_t i = wishes.size(); i-- > 1;) {
        Wish& previous = wishes[i - 1];
        if (previous.certain() && previous.direction == 0 && wishes[i].direction != 0 && FeatureCatalog::split(previous.text).size() <= 2) {
            previous.direction = wishes[i].direction;
            previous.strength = wishes[i].strength;
            if (previous.percent == 0.0f) previous.percent = wishes[i].percent;
        }
    }
    // "Arka fon flu olsun ama kişi net kalsın": aynı isteğin ikinci anlatımı ayrı bir istek değildir.
    for (std::size_t i = 1; i < wishes.size();) {
        const Feature* feature = catalog.find(wishes[i].feature);
        const bool repeated = feature != nullptr && feature->action != "renk_degistir" &&
                              std::any_of(wishes.begin(), wishes.begin() + static_cast<std::ptrdiff_t>(i), [&](const Wish& earlier) {
                                  return earlier.certain() && earlier.feature == wishes[i].feature && earlier.color == wishes[i].color &&
                                         earlier.direction == wishes[i].direction;
                              });
        if (repeated) wishes.erase(wishes.begin() + static_cast<std::ptrdiff_t>(i));
        else ++i;
    }
    for (Wish& wish : wishes) {
        if (wish.certain()) wish.question = missing(wish);
    }
    // "Mavi bir ton var, düzelt": sondaki kısa "düzelt" ayrı bir istek değildir.
    if (wishes.size() > 1) {
        const bool specific = std::any_of(wishes.begin(), wishes.end(), [](const Wish& wish) { return wish.feature != AUTOMATIC && wish.feature != "-"; });
        if (specific) {
            std::erase_if(wishes, [](const Wish& wish) { return wish.feature == AUTOMATIC && FeatureCatalog::split(wish.text).size() <= 2; });
        }
    }
    return wishes;
}

} // namespace Kassist
