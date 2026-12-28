#include "Script/Parser.h"
#include "Script/CommandRegistry.h"

#include <utility>

namespace Kscript {

namespace {

class ParserState {
public:
    ParserState(std::vector<Token> source, std::vector<Diagnostic>& output) : diagnostics(output) {
        for (Token& token : source) {
            if (token.type != TokenType::COMMENT) tokens.push_back(std::move(token));
        }
    }

    Program parseProgram() {
        Program program;
        while (true) {
            skipSeparators();
            if (peek().type == TokenType::END) break;
            if (peek().type == TokenType::RIGHT_BRACE) {
                error(peek().range, "Eşleşmeyen '}'.");
                advance();
                continue;
            }
            if (auto statement = parseStatement()) program.statements.push_back(std::move(statement));
        }
        return program;
    }

private:
    std::vector<Token> tokens;
    std::size_t position = 0;
    std::vector<Diagnostic>& diagnostics;

    const Token& peek(std::size_t offset = 0) const {
        const std::size_t index = std::min(position + offset, tokens.size() - 1);
        return tokens[index];
    }
    const Token& advance() {
        const Token& token = tokens[position];
        if (position + 1 < tokens.size()) ++position;
        return token;
    }
    bool match(TokenType type) {
        if (peek().type != type) return false;
        advance();
        return true;
    }
    void error(const SourceRange& range, std::string message) {
        diagnostics.push_back({Severity::FAILURE, range, std::move(message)});
    }
    void skipSeparators() {
        while (peek().type == TokenType::SEPARATOR) advance();
    }
    void skipNewlines() {
        while (peek().type == TokenType::SEPARATOR && peek().text == "\n") advance();
    }
    // Hatadan sonra deyimin sonuna atlar.
    void synchronize() {
        while (peek().type != TokenType::SEPARATOR && peek().type != TokenType::RIGHT_BRACE &&
               peek().type != TokenType::END) {
            advance();
        }
    }

    std::unique_ptr<Statement> parseStatement() {
        const Token& first = peek();

        if (first.type == TokenType::IDENTIFIER && Keywords::isLoop(first.text)) return parseLoop();

        if (first.type == TokenType::IDENTIFIER && Keywords::isProcedure(first.text) &&
            peek(1).type == TokenType::IDENTIFIER) {
            return parseProcedure();
        }
        if (first.type == TokenType::IDENTIFIER && Keywords::isEvent(first.text) && peek(1).type == TokenType::IDENTIFIER) {
            return parseProcedure(true);
        }
        if (first.type == TokenType::IDENTIFIER && Keywords::isIf(first.text)) return parseIf();
        if (first.type == TokenType::IDENTIFIER && Keywords::isElse(first.text)) {
            error(first.range, "'" + first.text + "' yalnızca bir eger { … } bloğunun ardından gelir.");
            advance();
            synchronize();
            return nullptr;
        }

        // Türlü bildirim: resim foto = …
        if (first.type == TokenType::IDENTIFIER && peek(1).type == TokenType::IDENTIFIER &&
            peek(2).type == TokenType::ASSIGN && typeFromKeyword(first.text) != ValueType::NONE) {
            auto statement = std::make_unique<Statement>();
            statement->kind = Statement::Kind::ASSIGN;
            statement->declaredType = typeFromKeyword(first.text);
            statement->range = first.range;
            advance();
            statement->name = peek().text;
            statement->nameRange = peek().range;
            advance();
            advance();   // '='
            statement->value = parseExpression();
            if (!statement->value) {
                synchronize();
                return nullptr;
            }
            return endStatement(std::move(statement));
        }
        if (first.type == TokenType::IDENTIFIER && peek(1).type == TokenType::IDENTIFIER &&
            typeFromKeyword(first.text) != ValueType::NONE) {
            error(peek(1).range, "Bildirimde '=' bekleniyor: " + first.text + " " + peek(1).text + " = …");
            synchronize();
            return nullptr;
        }

        if (first.type == TokenType::IDENTIFIER && peek(1).type == TokenType::ASSIGN) {
            auto statement = std::make_unique<Statement>();
            statement->kind = Statement::Kind::ASSIGN;
            statement->name = first.text;
            statement->nameRange = first.range;
            statement->range = first.range;
            advance();
            advance();
            statement->value = parseExpression();
            if (!statement->value) {
                synchronize();
                return nullptr;
            }
            return endStatement(std::move(statement));
        }

        auto statement = std::make_unique<Statement>();
        statement->kind = Statement::Kind::EXPRESSION;
        statement->range = first.range;
        statement->value = parseExpression();
        if (!statement->value) {
            synchronize();
            return nullptr;
        }
        return endStatement(std::move(statement));
    }

    std::unique_ptr<Statement> endStatement(std::unique_ptr<Statement> statement) {
        statement->lastLine = peek().range.line;
        const TokenType next = peek().type;
        if (next != TokenType::SEPARATOR && next != TokenType::END && next != TokenType::RIGHT_BRACE) {
            error(peek().range, "Deyim burada bitmeli; satır sonu veya ';' bekleniyor.");
            synchronize();
        }
        return statement;
    }

    std::unique_ptr<Statement> parseLoop() {
        const Token& keyword = advance();
        auto statement = std::make_unique<Statement>();
        statement->kind = Statement::Kind::LOOP;
        statement->range = keyword.range;

        if (peek().type != TokenType::IDENTIFIER) {
            error(peek().range, "Döngü değişkeni bekleniyor: her resim : dizin { … }");
            synchronize();
            return nullptr;
        }
        statement->name = peek().text;
        statement->nameRange = peek().range;
        advance();

        if (!match(TokenType::COLON)) {
            error(peek().range, "':' bekleniyor: her resim : dizin { … }");
            synchronize();
            return nullptr;
        }
        statement->value = parseExpression();
        if (!statement->value) {
            synchronize();
            return nullptr;
        }
        skipNewlines();
        if (!match(TokenType::LEFT_BRACE)) {
            error(peek().range, "Döngü gövdesi için '{' bekleniyor.");
            synchronize();
            return nullptr;
        }
        while (true) {
            skipSeparators();
            if (peek().type == TokenType::RIGHT_BRACE) {
                advance();
                break;
            }
            if (peek().type == TokenType::END) {
                error(keyword.range, "Döngü kapanmamış: '}' eksik.");
                break;
            }
            if (auto inner = parseStatement()) statement->body.push_back(std::move(inner));
        }
        return statement;
    }

    // { … } gövdesi; '{' okunmuş olmalı. Kapanmazsa false (hata bildirilir).
    bool parseBlock(std::vector<std::unique_ptr<Statement>>& body, const Token& opener, const char* what) {
        while (true) {
            skipSeparators();
            if (peek().type == TokenType::RIGHT_BRACE) {
                advance();
                return true;
            }
            if (peek().type == TokenType::END) {
                error(opener.range, std::string(what) + " kapanmamış: '}' eksik.");
                return false;
            }
            if (peek().type == TokenType::IDENTIFIER && (Keywords::isProcedure(peek().text) || Keywords::isEvent(peek().text)) &&
                peek(1).type == TokenType::IDENTIFIER) {
                error(peek().range, std::string(what) + " içinde işlem / olay tanımlanamaz.");
                synchronize();
                continue;
            }
            if (auto inner = parseStatement()) body.push_back(std::move(inner));
        }
    }

    // eger koşul { … } [degilse { … } | degilse eger koşul { … } …]
    std::unique_ptr<Statement> parseIf() {
        const Token keyword = advance();
        auto statement = std::make_unique<Statement>();
        statement->kind = Statement::Kind::IF;
        statement->range = keyword.range;
        statement->value = parseExpression();
        if (!statement->value) {
            synchronize();
            return nullptr;
        }
        skipNewlines();
        if (!match(TokenType::LEFT_BRACE)) {
            error(peek().range, "Koşuldan sonra '{' bekleniyor: eger koşul { … }");
            synchronize();
            return nullptr;
        }
        if (!parseBlock(statement->body, keyword, "eger bloğu")) return statement;

        // degilse: kapanan '}' ile aynı ya da sonraki satırda
        std::size_t lookahead = 0;
        while (peek(lookahead).type == TokenType::SEPARATOR && peek(lookahead).text == "\n") ++lookahead;
        if (peek(lookahead).type != TokenType::IDENTIFIER || !Keywords::isElse(peek(lookahead).text)) return statement;
        for (std::size_t i = 0; i < lookahead; ++i) advance();
        const Token elseKeyword = advance();
        if (peek().type == TokenType::IDENTIFIER && Keywords::isIf(peek().text)) {
            if (auto nested = parseIf()) statement->elseBody.push_back(std::move(nested));
            return statement;
        }
        skipNewlines();
        if (!match(TokenType::LEFT_BRACE)) {
            error(peek().range, "'" + elseKeyword.text + "' sonrasında '{' bekleniyor.");
            synchronize();
            return statement;
        }
        parseBlock(statement->elseBody, elseKeyword, "degilse bloğu");
        return statement;
    }

    // islem ad(p1, p2) { … }   ya da   olay ad(p) { … }
    std::unique_ptr<Statement> parseProcedure(bool event = false) {
        const Token& keyword = advance();
        auto statement = std::make_unique<Statement>();
        statement->kind = event ? Statement::Kind::EVENT : Statement::Kind::PROCEDURE;
        statement->range = keyword.range;
        statement->name = peek().text;
        statement->nameRange = peek().range;
        advance();

        if (!match(TokenType::LEFT_PAREN)) {
            error(peek().range, event ? "Olay adından sonra '(' bekleniyor: olay sayfaDegisti(sayfa) { … }"
                                      : "İşlem adından sonra '(' bekleniyor: islem ad(r) { … }");
            synchronize();
            return nullptr;
        }
        if (!match(TokenType::RIGHT_PAREN)) {
            while (true) {
                if (peek().type != TokenType::IDENTIFIER) {
                    error(peek().range, "Parametre adı bekleniyor.");
                    synchronize();
                    return nullptr;
                }
                statement->parameters.push_back(peek().text);
                statement->parameterRanges.push_back(peek().range);
                advance();
                if (match(TokenType::COMMA)) continue;
                if (match(TokenType::RIGHT_PAREN)) break;
                error(peek().range, "',' veya ')' bekleniyor.");
                synchronize();
                return nullptr;
            }
        }
        skipNewlines();
        if (!match(TokenType::LEFT_BRACE)) {
            error(peek().range, event ? "Olay gövdesi için '{' bekleniyor." : "İşlem gövdesi için '{' bekleniyor.");
            synchronize();
            return nullptr;
        }
        parseBlock(statement->body, keyword, event ? "Olay" : "İşlem");
        return statement;
    }

    // Öncelik (düşükten yükseğe): veya, ve, degil, karşılaştırma, + -, * / %, tekli -, zincir (.komut()).
    std::unique_ptr<Expression> parseExpression() { return parseOr(); }

    std::unique_ptr<Expression> binary(std::unique_ptr<Expression> left, Expression::Operator op, std::unique_ptr<Expression> right,
                                       const SourceRange& range) {
        auto node = std::make_unique<Expression>();
        node->kind = Expression::Kind::BINARY;
        node->op = op;
        node->range = left->range;
        node->nameRange = range;   // işlecin konumu
        node->target = std::move(left);
        node->arguments.push_back(std::move(right));
        return node;
    }

    std::unique_ptr<Expression> parseOr() {
        auto left = parseAnd();
        while (left && peek().type == TokenType::IDENTIFIER && Keywords::isOr(peek().text)) {
            const SourceRange range = advance().range;
            skipNewlines();
            auto right = parseAnd();
            if (!right) return nullptr;
            left = binary(std::move(left), Expression::Operator::OR, std::move(right), range);
        }
        return left;
    }

    std::unique_ptr<Expression> parseAnd() {
        auto left = parseNot();
        while (left && peek().type == TokenType::IDENTIFIER && Keywords::isAnd(peek().text)) {
            const SourceRange range = advance().range;
            skipNewlines();
            auto right = parseNot();
            if (!right) return nullptr;
            left = binary(std::move(left), Expression::Operator::AND, std::move(right), range);
        }
        return left;
    }

    std::unique_ptr<Expression> parseNot() {
        if (peek().type == TokenType::IDENTIFIER && Keywords::isNot(peek().text)) {
            const SourceRange range = advance().range;
            auto operand = parseNot();
            if (!operand) return nullptr;
            auto node = std::make_unique<Expression>();
            node->kind = Expression::Kind::NOT;
            node->range = range;
            node->target = std::move(operand);
            return node;
        }
        return parseComparison();
    }

    std::unique_ptr<Expression> parseComparison() {
        auto left = parseAdditive();
        while (left) {
            Expression::Operator op;
            switch (peek().type) {
                case TokenType::EQUAL:         op = Expression::Operator::EQUAL; break;
                case TokenType::NOT_EQUAL:     op = Expression::Operator::NOT_EQUAL; break;
                case TokenType::LESS:          op = Expression::Operator::LESS; break;
                case TokenType::LESS_EQUAL:    op = Expression::Operator::LESS_EQUAL; break;
                case TokenType::GREATER:       op = Expression::Operator::GREATER; break;
                case TokenType::GREATER_EQUAL: op = Expression::Operator::GREATER_EQUAL; break;
                default: return left;
            }
            const SourceRange range = advance().range;
            auto right = parseAdditive();
            if (!right) return nullptr;
            left = binary(std::move(left), op, std::move(right), range);
        }
        return left;
    }

    std::unique_ptr<Expression> parseAdditive() {
        auto left = parseMultiplicative();
        while (left && (peek().type == TokenType::PLUS || peek().type == TokenType::MINUS)) {
            const Expression::Operator op = peek().type == TokenType::PLUS ? Expression::Operator::ADD : Expression::Operator::SUBTRACT;
            const SourceRange range = advance().range;
            auto right = parseMultiplicative();
            if (!right) return nullptr;
            left = binary(std::move(left), op, std::move(right), range);
        }
        return left;
    }

    std::unique_ptr<Expression> parseMultiplicative() {
        auto left = parseUnary();
        while (left && (peek().type == TokenType::STAR || peek().type == TokenType::SLASH || peek().type == TokenType::PERCENT)) {
            const Expression::Operator op = peek().type == TokenType::STAR    ? Expression::Operator::MULTIPLY
                                          : peek().type == TokenType::SLASH   ? Expression::Operator::DIVIDE
                                                                              : Expression::Operator::REMAINDER;
            const SourceRange range = advance().range;
            auto right = parseUnary();
            if (!right) return nullptr;
            left = binary(std::move(left), op, std::move(right), range);
        }
        return left;
    }

    std::unique_ptr<Expression> parseUnary() {
        if (peek().type == TokenType::MINUS) {
            const Token& minus = advance();
            auto operand = parseUnary();
            if (!operand) return nullptr;
            auto negate = std::make_unique<Expression>();
            negate->kind = Expression::Kind::NEGATE;
            negate->range = minus.range;
            negate->target = std::move(operand);
            return negate;
        }
        return parsePostfix();
    }

    std::unique_ptr<Expression> parsePostfix() {
        auto expression = parsePrimary();
        if (!expression) return nullptr;

        // Zincir: .komut(...) — alt satırdan da devam edebilir.
        while (true) {
            std::size_t lookahead = 0;
            while (peek(lookahead).type == TokenType::SEPARATOR && peek(lookahead).text == "\n") ++lookahead;
            if (peek(lookahead).type != TokenType::DOT) break;
            for (std::size_t i = 0; i < lookahead; ++i) advance();
            advance();   // '.'

            if (peek().type != TokenType::IDENTIFIER) {
                error(peek().range, "'.' sonrasında komut adı bekleniyor.");
                return nullptr;
            }
            const Token& name = advance();
            auto method = std::make_unique<Expression>();
            method->kind = Expression::Kind::METHOD;
            method->text = name.text;
            method->range = expression->range;
            method->nameRange = name.range;
            method->target = std::move(expression);
            if (!match(TokenType::LEFT_PAREN)) {
                error(name.range, "'" + name.text + "' komutundan sonra '(' bekleniyor.");
                return nullptr;
            }
            if (!parseArguments(*method)) return nullptr;
            expression = std::move(method);
        }
        return expression;
    }

    bool parseArguments(Expression& call) {
        skipNewlines();
        if (match(TokenType::RIGHT_PAREN)) return true;
        while (true) {
            skipNewlines();
            auto argument = parseExpression();
            if (!argument) return false;
            call.arguments.push_back(std::move(argument));
            skipNewlines();
            if (match(TokenType::COMMA)) continue;
            if (match(TokenType::RIGHT_PAREN)) return true;
            error(peek().range, "',' veya ')' bekleniyor.");
            return false;
        }
    }

    std::unique_ptr<Expression> parsePrimary() {
        const Token& token = peek();
        auto expression = std::make_unique<Expression>();
        expression->range = token.range;

        switch (token.type) {
            case TokenType::NUMBER:
                expression->kind = Expression::Kind::NUMBER;
                expression->number = token.number;
                advance();
                return expression;

            case TokenType::STRING:
                if (token.unterminated) error(token.range, token.block ? "Metin kapanmamış: '\"\"\"' eksik." : "Metin kapanmamış: '\"' eksik.");
                expression->kind = Expression::Kind::STRING;
                expression->text = token.text;
                advance();
                return expression;

            case TokenType::IDENTIFIER:
                if (Keywords::isTrue(token.text) || Keywords::isFalse(token.text)) {
                    expression->kind = Expression::Kind::NUMBER;
                    expression->number = Keywords::isTrue(token.text) ? 1.0 : 0.0;
                    advance();
                    return expression;
                }
                if (Keywords::isReserved(token.text)) {
                    error(token.range, "'" + token.text + "' anahtar kelimedir; değer olarak kullanılamaz.");
                    return nullptr;
                }
                advance();
                expression->text = token.text;
                expression->nameRange = token.range;
                if (match(TokenType::LEFT_PAREN)) {
                    expression->kind = Expression::Kind::CALL;
                    if (!parseArguments(*expression)) return nullptr;
                } else {
                    expression->kind = Expression::Kind::VARIABLE;
                }
                return expression;

            case TokenType::LEFT_PAREN: {
                advance();
                auto inner = parseExpression();
                if (!inner) return nullptr;
                if (!match(TokenType::RIGHT_PAREN)) {
                    error(peek().range, "')' bekleniyor.");
                    return nullptr;
                }
                return inner;
            }

            case TokenType::INVALID:
                error(token.range, "Beklenmeyen karakter: '" + token.text + "'.");
                advance();
                return nullptr;

            default:
                error(token.range, token.type == TokenType::END || token.type == TokenType::SEPARATOR
                                       ? "Değer bekleniyor."
                                       : "Beklenmeyen '" + token.text + "'.");
                return nullptr;
        }
    }
};

} // namespace

Program Parser::parse(std::string_view source, std::vector<Diagnostic>& diagnostics) {
    ParserState state(Lexer::tokenize(source), diagnostics);
    return state.parseProgram();
}

} // namespace Kscript
