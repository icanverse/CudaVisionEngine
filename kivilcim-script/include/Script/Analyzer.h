#ifndef KIVILCIM_SCRIPT_SCRIPT_ANALYZER_H
#define KIVILCIM_SCRIPT_SCRIPT_ANALYZER_H

#include "Script/Ast.h"
#include "Script/ScriptTypes.h"

#include <string>
#include <string_view>
#include <vector>

namespace Kscript {

    struct Symbol {
        enum class Kind { VARIABLE, LOOP_VARIABLE, PARAMETER, PROCEDURE };

        std::string name;
        ValueType type = ValueType::ANY;
        Kind kind = Kind::VARIABLE;
        SourceRange definition;
        SourceRange scope;                     // PARAMETER / gövde değişkeni: geçerli olduğu blok (satır aralığı); length = satır sayısı
        std::string detail;                    // işlem: "duzenle(r, m)"
    };

    // Ayrıştırma + anlam denetimi sonucu (editör her değişiklikte üretir).
    struct Analysis {
        Program program;
        std::vector<Diagnostic> diagnostics;   // satıra göre sıralı
        std::vector<Symbol> symbols;           // tanım sırasıyla

        [[nodiscard]] bool hasErrors() const;
        // line satırında görünen değişkenin türü (yoksa ANY).
        [[nodiscard]] ValueType typeOf(const std::string& name, int line) const;
    };

    // Komutları çözer (iki dilde, hedef türüne göre), tanımsız değişkenleri,
    // bildirilen türü, argüman sayısını ve türlerini, yöntem hedefini, işlem
    // çağrılarını denetler; bilinmeyen adlara en yakın komutu önerir.
    class Analyzer {
    public:
        [[nodiscard]] static Analysis analyze(std::string_view source, Language language);
    };

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_ANALYZER_H
