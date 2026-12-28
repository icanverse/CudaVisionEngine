#include "Platform/Locale.h"

#include "Platform/Resources.h"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace Kcore {

namespace {

constexpr std::size_t MAX_CACHED_MESSAGES = 512;
constexpr int MAX_DEPTH = 4;   // iç içe iletiler ("Açılamadı: <neden>")

struct Pattern {
    std::vector<std::string> pieces;   // {} arasındaki sabit parçalar (baş ve son boş olabilir)
    std::vector<bool> quoted;          // '{}' ve "{}": kullanıcının yazdığı ad, çevrilmez
    std::string translation;
    std::size_t fixedLength = 0;
};

struct Table {
    std::string language = "tr_TR";
    std::unordered_map<std::string_view, const std::string*> exact;
    std::vector<std::unique_ptr<std::string>> storage;
    std::vector<Pattern> patterns;   // en çok sabit harfi olan önce

    // "Aç##kimlik" ve kalıp sonuçları
    mutable std::shared_mutex mutex;
    mutable std::unordered_map<std::string, std::unique_ptr<std::string>> labels;
    mutable std::unordered_map<std::string, std::string> messages;

    [[nodiscard]] const std::string* find(std::string_view text) const {
        const auto found = exact.find(text);
        return found == exact.end() ? nullptr : found->second;
    }
};

// Yüklenen tablolar silinmez: daha önce verilen const char* dönüşleri geçerli kalır. Dil başına bir tablo.
std::mutex tablesMutex;

std::vector<std::unique_ptr<Table>>& tables() {
    static std::vector<std::unique_ptr<Table>> loaded;
    return loaded;
}

const Table& turkish() {
    static const Table table;
    return table;
}

std::atomic<const Table*> active{nullptr};   // null: Türkçe

bool readQuoted(const std::string& line, std::size_t& position, std::string& out) {
    out.clear();
    position = line.find('"', position);
    if (position == std::string::npos) return false;
    for (++position; position < line.size(); ++position) {
        const char c = line[position];
        if (c == '"') {
            ++position;
            return true;
        }
        if (c == '\\' && position + 1 < line.size()) {
            const char next = line[++position];
            out += next == 'n' ? '\n' : next == 't' ? '\t' : next;
        } else {
            out += c;
        }
    }
    return false;
}

std::vector<std::string> splitPattern(const std::string& text) {
    std::vector<std::string> pieces;
    std::size_t start = 0;
    for (std::size_t at = text.find("{}"); at != std::string::npos; at = text.find("{}", start)) {
        pieces.push_back(text.substr(start, at - start));
        start = at + 2;
    }
    pieces.push_back(text.substr(start));
    return pieces;
}

std::unique_ptr<Table> readTable(const std::string& code) {
    std::ifstream file(Resources::path("dil/" + code + ".kvlcm-dil"), std::ios::binary);
    if (!file) return nullptr;

    auto table = std::make_unique<Table>();
    table->language = code;
    std::string line, key, value;
    for (int number = 1; std::getline(file, line); ++number) {
        const std::size_t first = line.find_first_not_of(" \t\r\xEF\xBB\xBF");
        if (first == std::string::npos || line[first] == '#') continue;
        std::size_t position = first;
        const bool keyRead = line[first] == '"' && readQuoted(line, position, key);
        const std::size_t equals = keyRead ? line.find_first_not_of(" \t", position) : std::string::npos;
        if (equals == std::string::npos || line[equals] != '=' || !readQuoted(line, position = equals, value)) {
            std::cerr << "[Dil] " << code << " satir " << number << " okunamadi" << std::endl;
            continue;
        }
        if (key.find("{}") != std::string::npos) {
            Pattern pattern;
            pattern.pieces = splitPattern(key);
            pattern.translation = value;
            for (std::size_t i = 0; i + 1 < pattern.pieces.size(); ++i) {
                const std::string& before = pattern.pieces[i];
                const std::string& after = pattern.pieces[i + 1];
                pattern.quoted.push_back(!before.empty() && !after.empty() && before.back() == after.front() &&
                                         (before.back() == '\'' || before.back() == '"'));
            }
            for (const std::string& piece : pattern.pieces) pattern.fixedLength += piece.size();
            table->patterns.push_back(std::move(pattern));
            continue;
        }
        const std::string* storedKey = table->storage.emplace_back(std::make_unique<std::string>(key)).get();
        table->exact[*storedKey] = table->storage.emplace_back(std::make_unique<std::string>(value)).get();
    }
    std::stable_sort(table->patterns.begin(), table->patterns.end(),
                     [](const Pattern& a, const Pattern& b) { return a.fixedLength > b.fixedLength; });
    return table;
}

bool matches(const Pattern& pattern, const std::string& text, std::vector<std::string>& captures) {
    captures.clear();
    const std::string& head = pattern.pieces.front();
    const std::string& tail = pattern.pieces.back();
    if (text.size() < pattern.fixedLength || text.compare(0, head.size(), head) != 0 ||
        text.compare(text.size() - tail.size(), tail.size(), tail) != 0) {
        return false;
    }
    std::size_t position = head.size();
    const std::size_t end = text.size() - tail.size();
    for (std::size_t i = 1; i + 1 < pattern.pieces.size(); ++i) {
        const std::size_t at = text.find(pattern.pieces[i], position);
        if (at == std::string::npos || at + pattern.pieces[i].size() > end) return false;
        captures.push_back(text.substr(position, at - position));
        position = at + pattern.pieces[i].size();
    }
    captures.push_back(text.substr(position, end - position));
    return true;
}

std::string translateMessage(const Table& table, const std::string& text, int depth);

std::string fill(const Table& table, const Pattern& pattern, const std::vector<std::string>& captures, int depth) {
    const std::string& form = pattern.translation;
    std::string result;
    std::size_t next = 0;
    for (std::size_t i = 0; i < form.size(); ++i) {
        if (form[i] == '{') {
            const std::size_t close = form.find('}', i);
            const bool numbered = close == i + 2 && form[i + 1] >= '0' && form[i + 1] <= '9';
            if (close == i + 1 || numbered) {
                const std::size_t index = numbered ? static_cast<std::size_t>(form[i + 1] - '0') : next++;
                if (index < captures.size()) {
                    result += pattern.quoted[index] ? captures[index] : translateMessage(table, captures[index], depth + 1);
                }
                i = close;
                continue;
            }
        }
        result += form[i];
    }
    return result;
}

std::string translateMessage(const Table& table, const std::string& text, int depth) {
    if (text.empty()) return text;
    if (const std::string* found = table.find(text)) return *found;
    if (depth >= MAX_DEPTH) return text;

    // Çok satırlı rapor: satır satır.
    if (const std::size_t newline = text.find('\n'); newline != std::string::npos) {
        return translateMessage(table, text.substr(0, newline), depth) + "\n" +
               translateMessage(table, text.substr(newline + 1), depth);
    }
    std::vector<std::string> captures;
    // "3. satır: <ileti>": önce satır öneki ayrılır, yoksa iletinin kalıbı öneki kendi adı sanır.
    if (text.front() >= '0' && text.front() <= '9') {
        static const std::string LINE_PREFIX = ". satır: ";
        const std::size_t digits = text.find_first_not_of("0123456789");
        if (digits != std::string::npos && text.compare(digits, LINE_PREFIX.size(), LINE_PREFIX) == 0) {
            for (const Pattern& pattern : table.patterns) {
                if (pattern.pieces.size() == 3 && pattern.pieces[1] == LINE_PREFIX && pattern.pieces[0].empty() &&
                    pattern.pieces[2].empty() && matches(pattern, text, captures)) {
                    return fill(table, pattern, captures, depth);
                }
            }
        }
    }
    for (const Pattern& pattern : table.patterns) {
        if (matches(pattern, text, captures)) return fill(table, pattern, captures, depth);
    }
    return text;
}

} // namespace

bool Locale::setLanguage(const std::string& code) {
    if (language() == code) return true;
    if (code == turkish().language) {
        active.store(nullptr);
        return true;
    }
    const std::lock_guard lock(tablesMutex);
    for (const std::unique_ptr<Table>& table : tables()) {
        if (table->language == code) {
            active.store(table.get());
            return true;
        }
    }
    std::unique_ptr<Table> table = readTable(code);
    if (table == nullptr) {
        std::cerr << "[Dil] Ceviri dosyasi yok: " << code << std::endl;
        return false;
    }
    active.store(table.get());
    tables().push_back(std::move(table));
    return true;
}

const std::string& Locale::language() {
    const Table* table = active.load();
    return table != nullptr ? table->language : turkish().language;
}

bool Locale::english() {
    return active.load() != nullptr;
}

std::string Locale::systemLanguage() {
#ifdef _WIN32
    return PRIMARYLANGID(GetUserDefaultUILanguage()) == LANG_TURKISH ? "tr_TR" : "en_US";
#else
    return "tr_TR";
#endif
}

const char* tr(const char* text) {
    const Table* table = active.load();
    if (table == nullptr || text == nullptr || *text == '\0') return text;
    const std::string_view view(text);
    if (const std::string* found = table->find(view)) return found->c_str();

    const std::size_t hashes = view.find("##");
    if (hashes == std::string_view::npos || hashes == 0) return text;
    const std::string* visible = table->find(view.substr(0, hashes));
    if (visible == nullptr) return text;

    const std::string key(view);
    {
        const std::shared_lock lock(table->mutex);
        if (const auto found = table->labels.find(key); found != table->labels.end()) return found->second->c_str();
    }
    const std::unique_lock lock(table->mutex);
    std::unique_ptr<std::string>& label = table->labels[key];
    if (label == nullptr) label = std::make_unique<std::string>(*visible + key.substr(hashes));
    return label->c_str();
}

std::string tr(const std::string& text) {
    const Table* table = active.load();
    if (table == nullptr || text.empty()) return text;
    if (const std::string* found = table->find(text)) return *found;
    {
        const std::shared_lock lock(table->mutex);
        if (const auto found = table->messages.find(text); found != table->messages.end()) return found->second;
    }
    std::string result = translateMessage(*table, text, 0);
    const std::unique_lock lock(table->mutex);
    if (table->messages.size() >= MAX_CACHED_MESSAGES) table->messages.clear();
    table->messages.emplace(text, result);
    return result;
}

} // namespace Kcore
