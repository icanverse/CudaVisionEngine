#ifndef KIVILCIM_SCRIPT_SCRIPT_PARSER_H
#define KIVILCIM_SCRIPT_SCRIPT_PARSER_H

#include "Script/Ast.h"
#include "Script/Lexer.h"

#include <string_view>
#include <vector>

namespace Kscript {

    // Sözdizimi:
    //   program   := deyim*                       (deyimler satır sonu veya ';' ile ayrılır)
    //   deyim     := ad '=' ifade
    //              | ('her' | 'for') ad ':' ifade '{' deyim* '}'
    //              | ifade
    //   ifade     := '-' ifade | birincil ('.' ad '(' argümanlar? ')')*
    //   birincil  := sayı | "metin" | ad | ad '(' argümanlar? ')' | '(' ifade ')'
    // Zincir alt satırdan '.' ile devam edebilir. Hata olursa satırın sonuna
    // atlanır ve ayrıştırma sürer (editör tüm hataları birden gösterir).
    class Parser {
    public:
        [[nodiscard]] static Program parse(std::string_view source, std::vector<Diagnostic>& diagnostics);
    };

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_PARSER_H
