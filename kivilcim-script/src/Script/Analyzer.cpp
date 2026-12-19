#include "Script/Analyzer.h"
#include "Script/CommandRegistry.h"
#include "Script/Parser.h"

#include <algorithm>
#include <map>

namespace Kscript {

namespace {

bool endsWith(const std::string& text, const char* suffix) {
    const std::string tail(suffix);
    if (text.size() < tail.size()) return false;
    std::string end = text.substr(text.size() - tail.size());
    for (char& c : end) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return end == tail;
}

int lastLine(const Statement& statement) {
    int line = statement.range.line;
    for (const auto& inner : statement.body) line = std::max(line, lastLine(*inner) + 1);
    return line;
}

class Checker {
public:
    Checker(Analysis& result, Language scriptLanguage) : analysis(result), language(scriptLanguage) {}

    void run() {
        // İşlemler önce toplanır: tanımdan önce de çağrılabilir.
        for (auto& statement : analysis.program.statements) {
            if (statement->kind != Statement::Kind::PROCEDURE) continue;
            if (procedures.count(statement->name) > 0) {
                report(statement->nameRange, "'" + statement->name + "' işlemi zaten tanımlı.");
                continue;
            }
            if (CommandRegistry::findAny(statement->name) != nullptr || typeFromKeyword(statement->name) != ValueType::NONE) {
                report(statement->nameRange, "'" + statement->name + "' bir komut / tür adı; işleme başka ad verin.");
            }
            procedures[statement->name] = statement.get();
            std::string detail = statement->name + "(";
            for (std::size_t i = 0; i < statement->parameters.size(); ++i) detail += (i ? ", " : "") + statement->parameters[i];
            analysis.symbols.push_back({statement->name, ValueType::NONE, Symbol::Kind::PROCEDURE, statement->nameRange, {}, detail + ")"});
        }
        for (auto& statement : analysis.program.statements) checkStatement(*statement);
    }

private:
    Analysis& analysis;
    Language language;
    std::map<std::string, ValueType> globals;
    std::vector<std::map<std::string, ValueType>> locals;     // işlem gövdeleri
    std::map<std::string, const Statement*> procedures;
    const Statement* currentProcedure = nullptr;

    void report(const SourceRange& range, std::string message, Severity severity = Severity::FAILURE) {
        analysis.diagnostics.push_back({severity, range, std::move(message)});
    }

    std::map<std::string, ValueType>& scope() { return locals.empty() ? globals : locals.back(); }

    const ValueType* lookup(const std::string& name) const {
        if (!locals.empty()) {
            const auto it = locals.back().find(name);
            if (it != locals.back().end()) return &it->second;
        }
        const auto it = globals.find(name);
        return it == globals.end() ? nullptr : &it->second;
    }

    void define(const std::string& name, ValueType type, const SourceRange& range, Symbol::Kind kind, const SourceRange& blockScope = {}) {
        if (CommandRegistry::findAny(name) != nullptr) {
            report(range, "'" + name + "' bir komut adı; değişken adı olarak kafa karıştırır.", Severity::WARNING);
        }
        if (procedures.count(name) > 0) report(range, "'" + name + "' bir işlem adı.");
        scope()[name] = type;
        analysis.symbols.push_back({name, type, kind, range, blockScope, {}});
    }

    void checkStatement(Statement& statement) {
        switch (statement.kind) {
            case Statement::Kind::ASSIGN: {
                ValueType type = checkExpression(*statement.value, statement.declaredType);
                if (type == ValueType::NONE) report(statement.value->range, "Bu ifade değer döndürmüyor; atanamaz.");
                if (statement.declaredType != ValueType::NONE) {
                    if (!assignable(type, statement.declaredType)) {
                        report(statement.value->range, std::string(typeName(statement.declaredType)) + " bekleniyor, " +
                                                           typeName(type) + " verildi.");
                    }
                    type = statement.declaredType;
                }
                define(statement.name, type, statement.nameRange, Symbol::Kind::VARIABLE, currentScopeRange());
                break;
            }
            case Statement::Kind::LOOP: {
                const ValueType source = checkExpression(*statement.value);
                if (source != ValueType::STRING && source != ValueType::ANY) {
                    report(statement.value->range, std::string("Döngü kaynağı klasör yolu (yazı) olmalı; ") +
                                                       typeName(source) + " verildi.");
                }
                SourceRange body = statement.range;
                body.length = lastLine(statement) - statement.range.line + 1;
                define(statement.name, ValueType::IMAGE, statement.nameRange, Symbol::Kind::LOOP_VARIABLE, body);
                for (auto& inner : statement.body) checkStatement(*inner);
                break;
            }
            case Statement::Kind::PROCEDURE: {
                if (currentProcedure != nullptr) break;
                currentProcedure = &statement;
                locals.emplace_back();
                SourceRange body = statement.range;
                body.length = lastLine(statement) - statement.range.line + 1;
                for (std::size_t i = 0; i < statement.parameters.size(); ++i) {
                    define(statement.parameters[i], ValueType::ANY, statement.parameterRanges[i], Symbol::Kind::PARAMETER, body);
                }
                for (auto& inner : statement.body) checkStatement(*inner);
                locals.pop_back();
                currentProcedure = nullptr;
                break;
            }
            case Statement::Kind::EXPRESSION: {
                checkExpression(*statement.value);
                const Expression& expression = *statement.value;
                const bool isCall = expression.kind == Expression::Kind::CALL || expression.kind == Expression::Kind::METHOD;
                if (!isCall) {
                    report(expression.range, "Bu satır bir şey yapmıyor (komut çağrısı veya atama bekleniyor).", Severity::WARNING);
                } else if (expression.command != nullptr && !expression.command->mutates && expression.command->returns != ValueType::NONE &&
                           expression.kind == Expression::Kind::METHOD) {
                    report(expression.nameRange, std::string("'") + expression.text +
                                                     "' hedefi değiştirmez, yeni değer döndürür; sonucu bir değişkene atayın.",
                           Severity::WARNING);
                }
                break;
            }
        }
    }

    SourceRange currentScopeRange() const {
        if (currentProcedure == nullptr) return {};
        SourceRange body = currentProcedure->range;
        body.length = lastLine(*currentProcedure) - currentProcedure->range.line + 1;
        return body;
    }

    void unknownMethod(const Expression& expression, ValueType target) {
        std::string message = "'" + expression.text + "' " + typeName(target) + " üzerinde çağrılamaz.";
        if (const Command* close = CommandRegistry::closest(expression.text, CommandKind::METHOD, target, language)) {
            message = "Bilinmeyen komut '" + expression.text + "'. Şunu mu demek istediniz: " + close->name(language) + "?";
        } else if (const Command* other = CommandRegistry::findMethod(expression.text, ValueType::ANY)) {
            message += std::string(" Bu yöntem ") + typeName(other->target) + " içindir.";
        } else if (const Command* function = CommandRegistry::findFunction(expression.text)) {
            message = "'" + expression.text + "' bir işlev; nesne olmadan çağrılır: " + function->name(language) + "(…)";
        } else {
            message = "Bilinmeyen komut '" + expression.text + "'.";
        }
        report(expression.nameRange, message);
    }

    // Argüman türlerini denetler ve parametrelere bağlar.
    void checkArguments(Expression& expression, const Command& command) {
        std::vector<ValueType> types;
        for (auto& argument : expression.arguments) types.push_back(checkExpression(*argument));

        std::vector<int> parameterOf;
        std::string error;
        if (!CommandRegistry::bind(command, types, parameterOf, error, language)) {
            report(expression.nameRange, error);
            return;
        }
        int variadicCount = 0;
        for (std::size_t i = 0; i < types.size(); ++i) {
            const Parameter& parameter = command.parameters[parameterOf[i]];
            if (parameter.variadic) ++variadicCount;
            if (!assignable(types[i], parameter.type)) {
                const char* parameterName = language == Language::ENGLISH ? parameter.english : parameter.turkish;
                report(expression.arguments[i]->range, std::string("'") + parameterName + "' için " + typeName(parameter.type) +
                                                           " bekleniyor, " + typeName(types[i]) + " verildi.");
            }
        }
        // Nokta listeleri: çift sayıda ve yeterli nokta
        int minimumPoints = 0;
        if (command.id == CommandId::MASK_FREEFORM || command.id == CommandId::DEPTH_REGION) minimumPoints = 3;
        if (command.id == CommandId::DEPTH_CONTOUR) minimumPoints = 2;
        if (minimumPoints > 0 && (variadicCount % 2 != 0 || variadicCount < minimumPoints * 2)) {
            report(expression.nameRange, std::string("'") + expression.text + "' en az " + std::to_string(minimumPoints) +
                                             " nokta (x, y çiftleri) ister; " + std::to_string(variadicCount) + " sayı verildi.");
        }
    }

    ValueType checkExpression(Expression& expression, ValueType expected = ValueType::NONE) {
        switch (expression.kind) {
            case Expression::Kind::NUMBER: return ValueType::NUMBER;
            case Expression::Kind::STRING: return ValueType::STRING;
            case Expression::Kind::NEGATE: {
                const ValueType type = checkExpression(*expression.target);
                if (type != ValueType::NUMBER && type != ValueType::ANY) report(expression.range, "'-' yalnızca sayılara uygulanır.");
                return ValueType::NUMBER;
            }
            case Expression::Kind::VARIABLE: {
                if (const ValueType* type = lookup(expression.text)) return *type;
                if (procedures.count(expression.text) > 0) {
                    report(expression.range, "'" + expression.text + "' bir işlem; parantezle çağrılır: " + expression.text + "(…)");
                } else if (CommandRegistry::findAny(expression.text) != nullptr) {
                    report(expression.range, "'" + expression.text + "' bir komut; parantezle çağrılır: " + expression.text + "(…)");
                } else {
                    report(expression.range, "Tanımsız değişken '" + expression.text + "'.");
                }
                return ValueType::ANY;
            }
            case Expression::Kind::CALL: {
                // Kullanıcı işlemi
                const auto procedure = procedures.find(expression.text);
                if (procedure != procedures.end()) {
                    expression.procedure = procedure->second;
                    for (auto& argument : expression.arguments) checkExpression(*argument);
                    const std::size_t wanted = procedure->second->parameters.size();
                    if (expression.arguments.size() != wanted) {
                        report(expression.nameRange, "'" + expression.text + "' " + std::to_string(wanted) + " argüman alır, " +
                                                         std::to_string(expression.arguments.size()) + " verildi.");
                    }
                    if (currentProcedure != nullptr && procedure->second == currentProcedure) {
                        report(expression.nameRange, "İşlem kendini çağıramaz.");
                    }
                    return ValueType::NONE;
                }
                const Command* command = CommandRegistry::findFunction(expression.text);
                if (command == nullptr) {
                    std::string message = "Bilinmeyen komut '" + expression.text + "'.";
                    if (const Command* close = CommandRegistry::closest(expression.text, CommandKind::FUNCTION, ValueType::ANY, language)) {
                        message += std::string(" Şunu mu demek istediniz: ") + close->name(language) + "?";
                    } else if (const Command* method = CommandRegistry::findMethod(expression.text, ValueType::ANY)) {
                        message += std::string(" Bu bir yöntem; ") + typeName(method->target) + " üzerinde çağrılır: x." +
                                   method->name(language) + "(…)";
                    }
                    report(expression.nameRange, message);
                    for (auto& argument : expression.arguments) checkExpression(*argument);
                    return ValueType::ANY;
                }
                expression.command = command;
                checkArguments(expression, *command);
                if (command->id == CommandId::READ) {
                    // .kdepth fiziksel katmandır; yol değişmez değilse tür çalışırken belli olur.
                    const Expression& path = *expression.arguments.front();
                    if (path.kind == Expression::Kind::STRING) return endsWith(path.text, ".kdepth") ? ValueType::DEPTH : ValueType::IMAGE;
                    return expected == ValueType::DEPTH ? ValueType::DEPTH : ValueType::ANY;
                }
                return command->returns;
            }
            case Expression::Kind::METHOD: {
                const ValueType target = checkExpression(*expression.target);
                const Command* command = CommandRegistry::findMethod(expression.text, target);
                if (command == nullptr) {
                    unknownMethod(expression, target);
                    for (auto& argument : expression.arguments) checkExpression(*argument);
                    return ValueType::ANY;
                }
                expression.command = command;
                checkArguments(expression, *command);

                // ortam / golge yalnızca yak zincirinde
                if (command->id == CommandId::AMBIENT || command->id == CommandId::SHADOW_STRENGTH) {
                    const Expression& previous = *expression.target;
                    const bool afterIlluminate = previous.kind == Expression::Kind::METHOD && previous.command != nullptr &&
                                                 (previous.command->id == CommandId::ILLUMINATE || previous.command->id == CommandId::AMBIENT ||
                                                  previous.command->id == CommandId::SHADOW_STRENGTH);
                    if (!afterIlluminate) {
                        report(expression.nameRange, std::string("'") + expression.text + "' yalnızca yak(…) zincirinde kullanılır: foto.yak(d, i1)." +
                                                         expression.text + "(…)");
                    }
                }
                // Hedef bilinmiyorsa (işlem parametresi) dönüş de belirsizdir.
                if (target == ValueType::ANY && command->mutates) return ValueType::ANY;
                return command->returns;
            }
        }
        return ValueType::ANY;
    }
};

} // namespace

bool Analysis::hasErrors() const {
    return std::any_of(diagnostics.begin(), diagnostics.end(),
                       [](const Diagnostic& diagnostic) { return diagnostic.severity == Severity::FAILURE; });
}

ValueType Analysis::typeOf(const std::string& name, int line) const {
    ValueType found = ValueType::ANY;
    bool any = false;
    for (const Symbol& symbol : symbols) {
        if (symbol.name != name || symbol.kind == Symbol::Kind::PROCEDURE) continue;
        if (symbol.definition.line > line) continue;
        if (symbol.scope.length > 0 && (line < symbol.scope.line || line >= symbol.scope.line + symbol.scope.length)) continue;
        found = symbol.type;
        any = true;
    }
    return any ? found : ValueType::ANY;
}

Analysis Analyzer::analyze(std::string_view source, Language language) {
    Analysis analysis;
    analysis.program = Parser::parse(source, analysis.diagnostics);
    Checker(analysis, language).run();
    std::stable_sort(analysis.diagnostics.begin(), analysis.diagnostics.end(), [](const Diagnostic& a, const Diagnostic& b) {
        return a.range.line != b.range.line ? a.range.line < b.range.line : a.range.column < b.range.column;
    });
    return analysis;
}

} // namespace Kscript
