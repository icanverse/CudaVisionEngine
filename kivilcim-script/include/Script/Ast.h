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
        enum class Kind { NUMBER, STRING, VARIABLE, CALL, METHOD, NEGATE };

        Kind kind = Kind::NUMBER;
        double number = 0.0;
        std::string text;                                  // metin değeri / değişken veya komut adı
        std::unique_ptr<Expression> target;                // METHOD: nesne; NEGATE: işlenen
        std::vector<std::unique_ptr<Expression>> arguments;
        SourceRange range;                                 // ifadenin başı
        SourceRange nameRange;                             // CALL / METHOD: komut adının konumu
        const Command* command = nullptr;                  // Analyzer çözer
        const Statement* procedure = nullptr;              // CALL: kullanıcı işlemi (Analyzer çözer)
    };

    struct Statement {
        enum class Kind { ASSIGN, LOOP, EXPRESSION, PROCEDURE };

        Kind kind = Kind::EXPRESSION;
        std::string name;                                  // ASSIGN: değişken; LOOP: döngü değişkeni; PROCEDURE: ad
        SourceRange nameRange;
        ValueType declaredType = ValueType::NONE;          // ASSIGN: "resim foto = …" (NONE: türsüz)
        std::vector<std::string> parameters;               // PROCEDURE
        std::vector<SourceRange> parameterRanges;
        std::unique_ptr<Expression> value;                 // ASSIGN değeri / LOOP kaynağı / ifade
        std::vector<std::unique_ptr<Statement>> body;      // LOOP / PROCEDURE
        SourceRange range;
    };

    struct Program {
        std::vector<std::unique_ptr<Statement>> statements;
    };

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_AST_H
