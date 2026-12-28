#ifndef KIVILCIM_SCRIPT_SCRIPT_AST_H
#define KIVILCIM_SCRIPT_SCRIPT_AST_H

#include "Script/ScriptTypes.h"

#include <memory>
#include <string>
#include <vector>

namespace Kscript {

    struct Command;
    struct Statement;

    struct Expression {
        enum class Kind { NUMBER, STRING, VARIABLE, CALL, METHOD, NEGATE, BINARY, NOT };

        // BINARY işleci (sol: target, sağ: arguments[0])
        enum class Operator { ADD, SUBTRACT, MULTIPLY, DIVIDE, REMAINDER, EQUAL, NOT_EQUAL, LESS, LESS_EQUAL,
                              GREATER, GREATER_EQUAL, AND, OR };

        Kind kind = Kind::NUMBER;
        double number = 0.0;
        std::string text;                                  // metin değeri / değişken veya komut adı
        Operator op = Operator::ADD;                       // BINARY
        std::unique_ptr<Expression> target;                // METHOD: nesne; NEGATE / NOT: işlenen; BINARY: sol
        std::vector<std::unique_ptr<Expression>> arguments;
        SourceRange range;                                 // ifadenin başı
        SourceRange nameRange;                             // CALL / METHOD: komut adının konumu
        const Command* command = nullptr;                  // Analyzer çözer
        const Statement* procedure = nullptr;              // CALL: kullanıcı işlemi (Analyzer çözer)
    };

    struct Statement {
        enum class Kind { ASSIGN, LOOP, EXPRESSION, PROCEDURE, IF, EVENT };

        Kind kind = Kind::EXPRESSION;
        std::string name;                                  // ASSIGN: değişken; LOOP: döngü değişkeni; PROCEDURE: ad;
                                                           // EVENT: olayın Türkçe (asıl) adı
        SourceRange nameRange;
        ValueType declaredType = ValueType::NONE;          // ASSIGN: "resim foto = …" (NONE: türsüz)
        std::vector<std::string> parameters;               // PROCEDURE
        std::vector<SourceRange> parameterRanges;
        std::unique_ptr<Expression> value;                 // ASSIGN değeri / LOOP kaynağı / ifade / IF koşulu
        std::vector<std::unique_ptr<Statement>> body;      // LOOP / PROCEDURE / EVENT / IF (koşul doğruysa)
        std::vector<std::unique_ptr<Statement>> elseBody;  // IF: degilse kolu (degilse eger: tek bir IF)
        SourceRange range;
        int lastLine = 0;                                  // ASSIGN / EXPRESSION: bittiği satır (zincir ve üç tırnaklı metin sürebilir)
    };

    struct Program {
        std::vector<std::unique_ptr<Statement>> statements;
    };

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_AST_H
