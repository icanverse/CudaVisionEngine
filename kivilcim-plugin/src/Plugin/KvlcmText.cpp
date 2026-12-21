#include "Plugin/KvlcmText.h"

#include <charconv>
#include <cmath>
#include <system_error>

namespace Kplugin {

bool parseKvlcmLines(std::string_view text, std::vector<KvlcmLine>& out, std::string& error) {
    out.clear();
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF && static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.remove_prefix(3);
    }

    int number = 0;
    std::size_t position = 0;
    while (position <= text.size()) {
        std::size_t end = text.find('\n', position);
        if (end == std::string_view::npos) end = text.size();
        std::string_view line = text.substr(position, end - position);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        ++number;

        KvlcmLine parsed;
        parsed.number = number;
        std::size_t i = 0;
        while (i < line.size()) {
            const char c = line[i];
            if (c == ' ' || c == '\t') {
                ++i;
                continue;
            }
            if (c == '#') break;

            std::string word;
            if (c == '"') {
                ++i;
                bool closed = false;
                while (i < line.size()) {
                    const char d = line[i++];
                    if (d == '\\' && i < line.size() && (line[i] == '"' || line[i] == '\\')) {
                        word += line[i++];
                    } else if (d == '"') {
                        closed = true;
                        break;
                    } else {
                        word += d;
                    }
                }
                if (!closed) {
                    error = std::to_string(number) + ". satır: kapanmamış tırnak";
                    return false;
                }
            } else {
                while (i < line.size() && line[i] != ' ' && line[i] != '\t') word += line[i++];
            }
            parsed.tokens.push_back(std::move(word));
        }
        if (!parsed.tokens.empty()) out.push_back(std::move(parsed));

        if (end == text.size()) break;
        position = end + 1;
    }
    return true;
}

std::string quoteKvlcm(std::string_view word) {
    const bool needsQuotes = word.empty() || word.find_first_of(" \t\"#\\") != std::string_view::npos;
    if (!needsQuotes) return std::string(word);
    std::string out = "\"";
    for (const char c : word) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    out += '"';
    return out;
}

bool splitKeyValue(const std::string& token, std::string& key, std::string& value) {
    const std::size_t equals = token.find('=');
    if (equals == std::string::npos || equals == 0) return false;
    key = token.substr(0, equals);
    value = token.substr(equals + 1);
    return true;
}

bool parseNumber(const std::string& text, float& value) {
    if (text.empty()) return false;
    const char* begin = text.data();
    const char* end = begin + text.size();
    if (*begin == '+') ++begin;
    const auto result = std::from_chars(begin, end, value);
    return result.ec == std::errc() && result.ptr == end && std::isfinite(value);
}

bool parseInteger(const std::string& text, int& value) {
    if (text.empty()) return false;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    return result.ec == std::errc() && result.ptr == text.data() + text.size();
}

} // namespace Kplugin
