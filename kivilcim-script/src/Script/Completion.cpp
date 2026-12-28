#include "Script/Completion.h"
#include "Script/Analyzer.h"
#include "Script/CommandRegistry.h"
#include "Script/Lexer.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <set>

namespace Kscript {

namespace {

std::string_view lineAt(std::string_view source, int line) {
    std::size_t start = 0;
    for (int i = 0; i < line; ++i) {
        const std::size_t next = source.find('\n', start);
        if (next == std::string_view::npos) return {};
        start = next + 1;
    }
    std::size_t end = source.find('\n', start);
    if (end == std::string_view::npos) end = source.size();
    return source.substr(start, end - start);
}

std::string lower(std::string_view text) {
    std::string result(text);
    for (char& c : result) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return result;
}

// 0: başlıyor, 1: içeriyor, -1: eşleşmiyor
int matchRank(std::string_view candidate, const std::string& prefix) {
    if (prefix.empty()) return 0;
    const std::string name = lower(candidate);
    if (name.rfind(prefix, 0) == 0) return 0;
    if (name.find(prefix) != std::string::npos) return 1;
    return -1;
}

CompletionItem commandItem(const Command& command, Language language) {
    CompletionItem item;
    item.kind = command.kind == CommandKind::METHOD ? CompletionItem::Kind::METHOD : CompletionItem::Kind::FUNCTION;
    item.label = command.name(language);
    item.insertText = item.label + "()";
    item.cursorOffset = command.parameters.empty() ? 0 : -1;
    item.detail = command.signature(language);
    item.documentation = command.doc(language);
    return item;
}

// Üç tırnaklı metinlerin içi boşluğa çevrilmiş kaynak: satır ve sütunlar aynı kalır, satır satır çalışan kod
// içlerindeki tırnak, parantez ve '#' işaretlerine takılmaz. insideText: imleç metnin ya da yorumun içinde mi.
std::string withoutBlockTexts(std::string_view source, int cursorLine, int cursorColumn, bool& insideText) {
    std::string result(source);
    std::size_t cursor = 0;
    for (int i = 0; i < cursorLine && cursor < source.size(); ++i) {
        const std::size_t next = source.find('\n', cursor);
        cursor = next == std::string_view::npos ? source.size() : next + 1;
    }
    cursor += static_cast<std::size_t>(cursorColumn);

    insideText = false;
    std::size_t i = 0;
    while (i < source.size()) {
        const std::size_t start = i;
        bool closed = false;
        if (const Lexer::BlockText block = Lexer::readBlockText(source, i); block.found) {
            i = block.end;
            closed = block.closed;
            for (std::size_t k = start; k < i; ++k) {
                if (result[k] != '\n') result[k] = ' ';
            }
        } else if (source[i] == '"') {
            for (++i; i < source.size() && source[i] != '\n' && !closed; ++i) {
                if (source[i] == '\\' && i + 1 < source.size() && (source[i + 1] == '"' || source[i + 1] == '\\')) ++i;
                else if (source[i] == '"') closed = true;
            }
        } else if (source[i] == '#') {
            i = std::min(source.find('\n', i), source.size());
        } else {
            ++i;
            continue;
        }
        if (cursor > start && (cursor < i || (cursor == i && !closed))) insideText = true;
    }
    return result;
}

// İmleçteki '.' öncesindeki zincirin türü: değişken / işlev çağrısı ile başlayıp
// yöntemlerle devam eden ifade ileri doğru çözülür. Satır '.' ile başlıyorsa önceki
// satırlar zincire eklenir. lastMethod: zincirdeki son yöntem (yoksa nullptr).
ValueType receiverType(std::string_view source, int line, int dotColumn, const Analysis& analysis, const Command** lastMethod) {
    if (lastMethod != nullptr) *lastMethod = nullptr;
    std::string chain(lineAt(source, line).substr(0, dotColumn));
    int current = line;
    auto trimmedStartsWithDot = [](const std::string& text) {
        const std::size_t first = text.find_first_not_of(" \t");
        return first == std::string::npos || text[first] == '.';   // boş: zincir önceki satırda
    };
    while (trimmedStartsWithDot(chain) && current > 0) {
        --current;
        std::string previous(lineAt(source, current));
        const std::size_t comment = previous.find('#');
        if (comment != std::string::npos) previous.resize(comment);
        chain = previous + chain;
    }

    while (!chain.empty() && (chain.back() == ' ' || chain.back() == '\t' || chain.back() == '\r')) chain.pop_back();

    // Geriye doğru zincirin başını bul: tanımlayıcılar, noktalar, dengeli parantezler.
    int position = static_cast<int>(chain.size());
    while (position > 0) {
        const char c = chain[position - 1];
        if (c == ')') {
            int balance = 0;
            bool inString = false;
            int i = position - 1;
            for (; i >= 0; --i) {
                if (chain[i] == '"') inString = !inString;
                if (inString) continue;
                if (chain[i] == ')') ++balance;
                else if (chain[i] == '(' && --balance == 0) break;
            }
            if (i < 0) return ValueType::ANY;
            position = i;
        } else if (c == '.' || c == ' ' || c == '\t' || c == '\r' || Lexer::isIdentifierPart(static_cast<unsigned char>(c))) {
            if ((c == ' ' || c == '\t' || c == '\r')) {
                // Boşluk yalnızca '.' komşusunda zincirin parçasıdır.
                int before = position - 1;
                while (before > 0 && (chain[before - 1] == ' ' || chain[before - 1] == '\t' || chain[before - 1] == '\r')) --before;
                int after = position;
                const bool nearDot = (before > 0 && chain[before - 1] == '.') || (after < static_cast<int>(chain.size()) && chain[after] == '.');
                if (!nearDot) break;
                position = before;
                continue;
            }
            --position;
        } else {
            break;
        }
    }

    // İleri doğru ayrıştır: ad [ (…) ] { . ad [ (…) ] }
    struct Segment { std::string name; bool call = false; std::string firstArgument; };
    std::vector<Segment> segments;
    std::size_t i = static_cast<std::size_t>(position);
    while (i < chain.size()) {
        while (i < chain.size() && (chain[i] == ' ' || chain[i] == '\t' || chain[i] == '\r' || chain[i] == '.')) ++i;
        const std::size_t nameStart = i;
        while (i < chain.size() && Lexer::isIdentifierPart(static_cast<unsigned char>(chain[i]))) ++i;
        if (i == nameStart) break;
        Segment segment;
        segment.name = chain.substr(nameStart, i - nameStart);
        if (i < chain.size() && chain[i] == '(') {
            segment.call = true;
            int balance = 0;
            bool inString = false;
            const std::size_t open = i;
            for (; i < chain.size(); ++i) {
                if (chain[i] == '"') inString = !inString;
                if (inString) continue;
                if (chain[i] == '(') ++balance;
                else if (chain[i] == ')' && --balance == 0) { ++i; break; }
            }
            segment.firstArgument = chain.substr(open + 1, i > open + 1 ? i - open - 2 : 0);
        }
        segments.push_back(std::move(segment));
    }
    if (segments.empty()) return ValueType::ANY;

    ValueType type = ValueType::ANY;
    const Segment& head = segments.front();
    if (head.call) {
        if (const Command* function = CommandRegistry::findFunction(head.name)) {
            type = function->returns;
            if (function->id == CommandId::READ) {
                type = lower(head.firstArgument).find(".kdepth") != std::string::npos ? ValueType::DEPTH : ValueType::IMAGE;
            }
        }
    } else {
        type = analysis.typeOf(head.name, line);
    }
    for (std::size_t s = 1; s < segments.size(); ++s) {
        const Command* method = CommandRegistry::findMethod(segments[s].name, type);
        if (method == nullptr) return ValueType::ANY;
        type = method->returns;
        if (lastMethod != nullptr) *lastMethod = method;
    }
    return type;
}

} // namespace

CompletionResult Completion::complete(std::string_view source, int line, int byteColumn, Language language, bool force) {
    CompletionResult result;
    const int column = std::clamp(byteColumn, 0, static_cast<int>(lineAt(source, line).size()));
    bool insideText = false;
    const std::string plain = withoutBlockTexts(source, line, column, insideText);
    if (insideText) return result;
    const std::string_view text = lineAt(plain, line);

    int start = column;
    while (start > 0 && Lexer::isIdentifierPart(static_cast<unsigned char>(text[start - 1]))) --start;
    result.replaceStart = start;
    result.replaceEnd = column;
    const std::string prefix = lower(text.substr(start, column - start));

    int probe = start - 1;
    while (probe >= 0 && (text[probe] == ' ' || text[probe] == '\t')) --probe;
    result.memberContext = probe >= 0 && text[probe] == '.';
    // Önceki satırın sonundaki zincir devamı: satır '.' ile başlıyorsa zaten yakalanır.

    if (prefix.empty() && !result.memberContext && !force) return result;
    if (!prefix.empty() && std::isdigit(static_cast<unsigned char>(prefix[0]))) return result;

    std::vector<std::pair<int, CompletionItem>> ranked;
    const auto add = [&](CompletionItem item) {
        const int rank = matchRank(item.label, prefix);
        if (rank < 0) return;
        if (!prefix.empty() && lower(item.label) == prefix && item.kind != CompletionItem::Kind::SNIPPET) return;   // zaten yazılmış
        ranked.emplace_back(rank, std::move(item));
    };

    const Analysis analysis = Analyzer::analyze(source, language);
    if (result.memberContext) {
        const Command* last = nullptr;
        const ValueType target = receiverType(plain, line, probe, analysis, &last);
        const bool inIlluminateChain = last != nullptr && (last->id == CommandId::ILLUMINATE || last->id == CommandId::AMBIENT ||
                                                           last->id == CommandId::SHADOW_STRENGTH);
        std::set<std::string> names;
        for (const Command& command : CommandRegistry::all()) {
            if (command.kind != CommandKind::METHOD) continue;
            if (target != ValueType::ANY && command.target != target) continue;
            const bool chainOnly = command.id == CommandId::AMBIENT || command.id == CommandId::SHADOW_STRENGTH;
            if (chainOnly && !inIlluminateChain) continue;
            if (isLayerTransform(command.id) && (last == nullptr || !(isTransformable(last->id) || isLayerTransform(last->id)))) continue;
            if (!names.insert(command.name(language)).second) continue;   // tür bilinmiyorsa aynı ad bir kez
            CompletionItem item = commandItem(command, language);
            if (target == ValueType::ANY) item.detail += std::string(" · ") + typeName(command.target);
            add(item);
        }
    } else {
        // Döngü kalıbı
        CompletionItem loop;
        loop.kind = CompletionItem::Kind::SNIPPET;
        loop.label = Keywords::loop(language);
        loop.insertText = language == Language::ENGLISH ? "for image : folder {\n    \n}" : "her resim : dizin {\n    \n}";
        loop.cursorOffset = -2;
        loop.detail = language == Language::ENGLISH ? "for image : folder { … }" : "her resim : dizin { … }";
        loop.documentation = language == Language::ENGLISH ? "Runs the block for every image in the folder."
                                                           : "Klasördeki her resim için bloğu çalıştırır.";
        add(loop);

        // İşlem kalıbı
        CompletionItem procedure;
        procedure.kind = CompletionItem::Kind::SNIPPET;
        procedure.label = Keywords::procedure(language);
        procedure.insertText = language == Language::ENGLISH ? "function edit(image) {\n    \n}" : "islem duzenle(foto) {\n    \n}";
        procedure.cursorOffset = -2;
        procedure.detail = language == Language::ENGLISH ? "function name(parameters) { … }" : "islem ad(parametreler) { … }";
        procedure.documentation = language == Language::ENGLISH ? "Defines a reusable block; call it as name(…)."
                                                                : "Yeniden kullanılabilir blok tanımlar; ad(…) diye çağrılır.";
        add(procedure);

        // Koşul kalıbı
        CompletionItem condition;
        condition.kind = CompletionItem::Kind::SNIPPET;
        condition.label = language == Language::ENGLISH ? Keywords::IF_ENGLISH : Keywords::IF_TURKISH;
        condition.insertText = language == Language::ENGLISH ? "if  {\n    \n}" : "eger  {\n    \n}";
        condition.cursorOffset = -9;   // "eger |"
        condition.detail = language == Language::ENGLISH ? "if condition { … } else { … }" : "eger koşul { … } degilse { … }";
        condition.documentation = language == Language::ENGLISH
                                      ? "Runs the block when the condition holds (non-zero number, non-empty string). "
                                        "Operators: + - * / %  == != < <= > >=  and or not."
                                      : "Koşul doğruysa (sıfır olmayan sayı, boş olmayan yazı) bloğu çalıştırır. "
                                        "İşleçler: + - * / %  == != < <= > >=  ve veya degil.";
        add(condition);
        CompletionItem otherwise;
        otherwise.kind = CompletionItem::Kind::SNIPPET;
        otherwise.label = language == Language::ENGLISH ? Keywords::ELSE_ENGLISH : Keywords::ELSE_TURKISH;
        otherwise.insertText = otherwise.label + " {\n    \n}";
        otherwise.cursorOffset = -2;
        otherwise.detail = language == Language::ENGLISH ? "} else { … }" : "} degilse { … }";
        otherwise.documentation = language == Language::ENGLISH ? "Runs when the preceding if condition fails."
                                                                : "Önceki eger koşulu tutmazsa çalışır.";
        add(otherwise);

        // Olay kalıpları (eklenti betikleri)
        for (const EventInfo& event : events()) {
            CompletionItem item;
            item.kind = CompletionItem::Kind::SNIPPET;
            const std::string keyword = language == Language::ENGLISH ? Keywords::EVENT_ENGLISH : Keywords::EVENT_TURKISH;
            const std::string parameter = event.parameterCount == 0 ? ""
                                        : event.parameterType == ValueType::PAGE ? (language == Language::ENGLISH ? "page" : "sayfa")
                                                                                  : (language == Language::ENGLISH ? "key" : "anahtar");
            item.label = keyword + " " + event.name(language);
            item.insertText = item.label + "(" + parameter + ") {\n    \n}";
            item.cursorOffset = -2;
            item.detail = item.label + "(" + parameter + ") { … }";
            item.documentation = language == Language::ENGLISH ? event.docEnglish : event.docTurkish;
            add(item);
        }

        // Tür bildirimleri (yalnızca satır başında anlamlı)
        bool lineStart = true;
        for (int k = 0; k < start; ++k) {
            if (text[k] != ' ' && text[k] != '\t') lineStart = false;
        }
        if (lineStart) {
            std::set<std::string> typeNames;
            for (const TypeKeyword& keyword : TYPE_KEYWORDS) {
                const std::string name = language == Language::ENGLISH ? keyword.english : keyword.turkish;
                if (language == Language::TURKISH && std::string(keyword.turkish) == "isik") continue;   // ışık önerilir
                if (!typeNames.insert(name).second) continue;
                CompletionItem item;
                item.kind = CompletionItem::Kind::KEYWORD;
                item.label = name;
                item.insertText = name + " ";
                item.detail = std::string(language == Language::ENGLISH ? "type" : "tür") + " · " + typeName(keyword.type);
                item.documentation = language == Language::ENGLISH ? "Typed declaration: " + name + " name = …"
                                                                   : "Türlü bildirim: " + name + " ad = …";
                add(item);
            }
        }

        // Değişkenler ve işlemler (imleçte görünenler)
        std::set<std::string> seen;
        for (const Symbol& symbol : analysis.symbols) {
            if (symbol.kind != Symbol::Kind::PROCEDURE) {
                if (symbol.definition.line > line || (symbol.definition.line == line && symbol.definition.column >= start)) continue;
                if (symbol.scope.length > 0 && (line < symbol.scope.line || line >= symbol.scope.line + symbol.scope.length)) continue;
            }
            if (!seen.insert(symbol.name).second) continue;
            CompletionItem item;
            item.label = symbol.name;
            if (symbol.kind == Symbol::Kind::PROCEDURE) {
                item.kind = CompletionItem::Kind::FUNCTION;
                item.insertText = symbol.name + "()";
                item.cursorOffset = symbol.detail.find("()") == std::string::npos ? -1 : 0;
                item.detail = std::string(language == Language::ENGLISH ? "function " : "islem ") + symbol.detail;
            } else {
                item.kind = CompletionItem::Kind::VARIABLE;
                item.insertText = symbol.name;
                item.detail = std::string(language == Language::ENGLISH ? "variable" : "değişken") + " · " +
                              typeName(analysis.typeOf(symbol.name, line));
            }
            add(item);
        }
        for (const Command& command : CommandRegistry::all()) {
            if (command.kind == CommandKind::FUNCTION) add(commandItem(command, language));
        }
    }

    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second.label.size() < b.second.label.size();
    });
    for (auto& entry : ranked) result.items.push_back(std::move(entry.second));
    return result;
}

SignatureHelp Completion::signature(std::string_view source, int line, int byteColumn, Language language) {
    SignatureHelp help;
    const int column = std::clamp(byteColumn, 0, static_cast<int>(lineAt(source, line).size()));
    bool insideText = false;
    const std::string plain = withoutBlockTexts(source, line, column, insideText);
    if (insideText) return help;
    const std::string_view text = lineAt(plain, line);

    // İmleçten geriye: kapanmamış '(' ve virgül sayısı (metinler atlanır).
    int depth = 0;
    int commas = 0;
    bool inString = false;
    for (int i = column - 1; i >= 0; --i) {
        const char c = text[i];
        if (c == '"') { inString = !inString; continue; }
        if (inString) continue;
        if (c == ')') ++depth;
        else if (c == '(') {
            if (depth == 0) {
                int end = i;
                while (end > 0 && text[end - 1] == ' ') --end;
                int start = end;
                while (start > 0 && Lexer::isIdentifierPart(static_cast<unsigned char>(text[start - 1]))) --start;
                const std::string name(text.substr(start, end - start));
                int dot = start - 1;
                while (dot >= 0 && (text[dot] == ' ' || text[dot] == '\t')) --dot;
                const Command* command = nullptr;
                if (dot >= 0 && text[dot] == '.') {
                    const Analysis analysis = Analyzer::analyze(source, language);
                    command = CommandRegistry::findMethod(name, receiverType(plain, line, dot, analysis, nullptr));
                    if (command == nullptr) command = CommandRegistry::findMethod(name, ValueType::ANY);
                } else {
                    command = CommandRegistry::findFunction(name);
                }
                if (command == nullptr) return help;
                help.active = true;
                help.commandName = command->name(language);
                for (const Parameter& parameter : command->parameters) {
                    std::string entry = language == Language::ENGLISH ? parameter.english : parameter.turkish;
                    if (parameter.variadic) entry += "…";
                    if (parameter.optional && parameter.type != ValueType::NUMBER) entry += "?";
                    entry += ": ";
                    entry += typeName(parameter.type);
                    if (parameter.optional && parameter.type == ValueType::NUMBER) {
                        char fallback[32];
                        std::snprintf(fallback, sizeof(fallback), " = %g", parameter.defaultNumber);
                        entry += fallback;
                    }
                    help.parameters.push_back(entry);
                }
                const int count = static_cast<int>(command->parameters.size());
                help.activeParameter = command->isVariadic() && commas >= count ? count - 1 : commas;
                help.documentation = command->doc(language);
                return help;
            }
            --depth;
        } else if (c == ',' && depth == 0) {
            ++commas;
        }
    }
    return help;
}

} // namespace Kscript
