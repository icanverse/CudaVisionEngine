#include "Script/Lexer.h"

#include <algorithm>
#include <cstdlib>

namespace Kscript {

bool Lexer::isIdentifierStart(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c >= 0x80;
}

bool Lexer::isIdentifierPart(unsigned char c) {
    return isIdentifierStart(c) || (c >= '0' && c <= '9');
}

Lexer::BlockText Lexer::readBlockText(std::string_view source, std::size_t begin) {
    BlockText block;
    if (source.substr(begin, BLOCK_QUOTE.size()) != BLOCK_QUOTE) return block;
    block.found = true;
    std::size_t i = begin + BLOCK_QUOTE.size();
    std::string raw;
    while (i < source.size()) {
        if (source.substr(i, BLOCK_QUOTE.size()) == BLOCK_QUOTE) {
            block.closed = true;
            i += BLOCK_QUOTE.size();
            break;
        }
        if (source[i] == '\\' && i + 1 < source.size() && (source[i + 1] == '"' || source[i + 1] == '\\')) ++i;
        if (source[i] != '\r') raw += source[i];
        ++i;
    }
    block.end = i;

    // Açılıştan hemen sonraki satır sonu metne girmez.
    if (!raw.empty() && raw.front() == '\n') raw.erase(0, 1);
    else if (raw.find('\n') == std::string::npos) {
        block.text = std::move(raw);
        return block;
    }

    // Kapanış kendi satırındaysa önceki satır sonu ve kapanışın girintisi kadar boşluk da girmez.
    const std::size_t lastBreak = raw.rfind('\n');
    const std::size_t tailStart = lastBreak == std::string::npos ? 0 : lastBreak + 1;
    const std::string margin = raw.substr(tailStart);
    if (!block.closed || margin.find_first_not_of(" \t") != std::string::npos) {
        block.text = std::move(raw);
        return block;
    }
    raw.resize(lastBreak == std::string::npos ? 0 : lastBreak);
    std::size_t start = 0;
    while (start <= raw.size()) {
        std::size_t next = raw.find('\n', start);
        if (next == std::string::npos) next = raw.size();
        std::size_t skip = 0;
        while (skip < margin.size() && start + skip < next && raw[start + skip] == margin[skip]) ++skip;
        block.text.append(raw, start + skip, next - start - skip);
        if (next < raw.size()) block.text += '\n';
        start = next + 1;
    }
    return block;
}

std::vector<Token> Lexer::tokenize(std::string_view source) {
    std::vector<Token> tokens;
    int line = 0;
    std::size_t lineStart = 0;
    std::size_t i = 0;

    const auto push = [&](TokenType type, std::size_t start, std::size_t end) -> Token& {
        Token token;
        token.type = type;
        token.text = std::string(source.substr(start, end - start));
        token.range = {line, static_cast<int>(start - lineStart), static_cast<int>(end - start)};
        tokens.push_back(std::move(token));
        return tokens.back();
    };

    while (i < source.size()) {
        const unsigned char c = static_cast<unsigned char>(source[i]);

        if (c == '\n') {
            push(TokenType::SEPARATOR, i, i + 1);
            ++i;
            ++line;
            lineStart = i;
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\r') {
            ++i;
            continue;
        }
        if (c == '#') {
            std::size_t end = i;
            while (end < source.size() && source[end] != '\n') ++end;
            push(TokenType::COMMENT, i, end);
            i = end;
            continue;
        }
        if (const BlockText block = readBlockText(source, i); block.found) {
            const std::size_t firstBreak = std::min(source.find('\n', i), block.end);
            Token& token = push(TokenType::STRING, i, firstBreak);   // konum: metnin ilk satırı
            token.text = block.text;
            token.unterminated = !block.closed;
            token.block = true;
            for (; i < block.end; ++i) {
                if (source[i] != '\n') continue;
                ++line;
                lineStart = i + 1;
            }
            continue;
        }
        if (c == '"') {
            // Metin: yalnızca \" ve \\ kaçışları; ters bölü yollarda olduğu gibi kalır.
            std::size_t end = i + 1;
            std::string value;
            bool closed = false;
            while (end < source.size() && source[end] != '\n') {
                if (source[end] == '\\' && end + 1 < source.size() && (source[end + 1] == '"' || source[end + 1] == '\\')) {
                    value += source[end + 1];
                    end += 2;
                    continue;
                }
                if (source[end] == '"') {
                    closed = true;
                    ++end;
                    break;
                }
                value += source[end++];
            }
            Token& token = push(TokenType::STRING, i, end);
            token.text = value;
            token.unterminated = !closed;
            i = end;
            continue;
        }
        if ((c >= '0' && c <= '9') || (c == '.' && i + 1 < source.size() && source[i + 1] >= '0' && source[i + 1] <= '9')) {
            std::size_t end = i;
            bool dot = false;
            while (end < source.size()) {
                const char d = source[end];
                if (d >= '0' && d <= '9') ++end;
                else if (d == '.' && !dot && end + 1 < source.size() && source[end + 1] >= '0' && source[end + 1] <= '9') { dot = true; ++end; }
                else break;
            }
            Token& token = push(TokenType::NUMBER, i, end);
            token.number = std::strtod(token.text.c_str(), nullptr);
            i = end;
            continue;
        }
        if (isIdentifierStart(c)) {
            std::size_t end = i + 1;
            while (end < source.size() && isIdentifierPart(static_cast<unsigned char>(source[end]))) ++end;
            push(TokenType::IDENTIFIER, i, end);
            i = end;
            continue;
        }

        // İki karakterli karşılaştırmalar: == != <= >=
        if (i + 1 < source.size() && source[i + 1] == '=' && (c == '=' || c == '!' || c == '<' || c == '>')) {
            const TokenType pair = c == '=' ? TokenType::EQUAL : c == '!' ? TokenType::NOT_EQUAL
                                 : c == '<' ? TokenType::LESS_EQUAL : TokenType::GREATER_EQUAL;
            push(pair, i, i + 2);
            i += 2;
            continue;
        }

        TokenType type = TokenType::INVALID;
        switch (c) {
            case '=': type = TokenType::ASSIGN; break;
            case '+': type = TokenType::PLUS; break;
            case '*': type = TokenType::STAR; break;
            case '/': type = TokenType::SLASH; break;
            case '%': type = TokenType::PERCENT; break;
            case '<': type = TokenType::LESS; break;
            case '>': type = TokenType::GREATER; break;
            case '.': type = TokenType::DOT; break;
            case ',': type = TokenType::COMMA; break;
            case ':': type = TokenType::COLON; break;
            case '-': type = TokenType::MINUS; break;
            case '(': type = TokenType::LEFT_PAREN; break;
            case ')': type = TokenType::RIGHT_PAREN; break;
            case '{': type = TokenType::LEFT_BRACE; break;
            case '}': type = TokenType::RIGHT_BRACE; break;
            case ';': type = TokenType::SEPARATOR; break;
            default: break;
        }
        push(type, i, i + 1);
        ++i;
    }

    Token end;
    end.type = TokenType::END;
    end.range = {line, static_cast<int>(source.size() - lineStart), 0};
    tokens.push_back(end);
    return tokens;
}

} // namespace Kscript
