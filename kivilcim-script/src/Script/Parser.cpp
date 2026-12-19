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

    // islem ad(p1, p2) { … }
    std::unique_ptr<Statement> parseProcedure() {
        const Token& keyword = advance();
        auto statement = std::make_unique<Statement>();
        statement->kind = Statement::Kind::PROCEDURE;
        statement->range = keyword.range;
        statement->name = peek().text;
        statement->nameRange = peek().range;
        advance();

        if (!match(TokenType::LEFT_PAREN)) {
            error(peek().range, "İşlem adından sonra '(' bekleniyor: islem ad(r) { … }");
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
            error(peek().range, "İşlem gövdesi için '{' bekleniyor.");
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
                error(keyword.range, "İşlem kapanmamış: '}' eksik.");
                break;
            }
            if (peek().type == TokenType::IDENTIFIER && Keywords::isProcedure(peek().text)) {
                error(peek().range, "İşlem içinde işlem tanımlanamaz.");
                synchronize();
                continue;
            }
            if (auto inner = parseStatement()) statement->body.push_back(std::move(inner));
        }
        return statement;
    }

    std::unique_ptr<Expression> parseExpression() {
        if (peek().type == TokenType::MINUS) {
            const Token& minus = advance();
            auto operand = parseExpression();
            if (!operand) return nullptr;
            auto negate = std::make_unique<Expression>();
            negate->kind = Expression::Kind::NEGATE;
            negate->range = minus.range;
            negate->target = std::move(operand);
            return negate;
        }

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
                if (token.unterminated) error(token.range, "Metin kapanmamış: '\"' eksik.");
                expression->kind = Expression::Kind::STRING;
                expression->text = token.text;
                advance();
                return expression;

            case TokenType::IDENTIFIER:
                if (Keywords::isLoop(token.text) || Keywords::isProcedure(token.text)) {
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
