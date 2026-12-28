#ifndef KIVILCIM_SCRIPT_SCRIPT_LEXER_H
#define KIVILCIM_SCRIPT_SCRIPT_LEXER_H

#include "Script/ScriptTypes.h"

#include <string>
#include <string_view>
#include <vector>

namespace Kscript {

    enum class TokenType {
        IDENTIFIER, NUMBER, STRING, COMMENT,
        ASSIGN, DOT, COMMA, COLON, MINUS, LEFT_PAREN, RIGHT_PAREN, LEFT_BRACE, RIGHT_BRACE,
        PLUS, STAR, SLASH, PERCENT,                                   // + * / %
        EQUAL, NOT_EQUAL, LESS, LESS_EQUAL, GREATER, GREATER_EQUAL,   // == != < <= > >=
        SEPARATOR,      // satır sonu veya ';'
        END, INVALID
    };

    struct Token {
        TokenType type = TokenType::END;
        std::string text;       // tanımlayıcı / sayı metni; metin için tırnaksız içerik
        double number = 0.0;
        SourceRange range;
        bool unterminated = false;   // kapanmayan metin
        bool block = false;          // üç tırnaklı metin
    };

    // Kaynağı sözcüklere ayırır. Yorumlar (#) COMMENT olarak döner (renklendirme
    // içindir; ayrıştırıcı atlar). Tanımlayıcılar ASCII harf / rakam / '_' ve
    // UTF-8 baytlarından oluşur (Türkçe değişken adları geçerlidir).
    class Lexer {
    public:
        // Üç tırnaklı (çok satırlı) metin. Kaçışlar tek tırnaklıyla aynıdır: yalnızca \" ve \\.
        //   - Açılıştan hemen sonraki satır sonu metne girmez.
        //   - Kapanış kendi satırındaysa önceki satır sonu ve her satırın başından kapanışın girintisi atılır.
        static constexpr std::string_view BLOCK_QUOTE = "\"\"\"";
        struct BlockText {
            bool found = false;      // begin'de üç tırnak var mı
            bool closed = false;
            std::size_t end = 0;     // kapanıştan sonraki bayt
            std::string text;
        };
        [[nodiscard]] static BlockText readBlockText(std::string_view source, std::size_t begin);

        [[nodiscard]] static std::vector<Token> tokenize(std::string_view source);
        [[nodiscard]] static bool isIdentifierStart(unsigned char c);
        [[nodiscard]] static bool isIdentifierPart(unsigned char c);
    };

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_LEXER_H
