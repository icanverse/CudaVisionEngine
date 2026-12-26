#include "Tools/TextCursor.h"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace Kui {

namespace {

constexpr float NO_COLUMN = -1e30f;

bool isContinuation(char byte) {
    return (static_cast<unsigned char>(byte) & 0xC0) == 0x80;
}

std::size_t previousOffset(const std::string& text, std::size_t offset) {
    if (offset == 0) return 0;
    --offset;
    while (offset > 0 && isContinuation(text[offset])) --offset;
    return offset;
}

std::size_t nextOffset(const std::string& text, std::size_t offset) {
    if (offset >= text.size()) return text.size();
    ++offset;
    while (offset < text.size() && isContinuation(text[offset])) ++offset;
    return offset;
}

// ASCII dışındaki harfler (ş, ğ, é...) sözcüğün parçasıdır.
enum class CharKind { SPACE, WORD, SYMBOL, NEWLINE };

CharKind kindAt(const std::string& text, std::size_t offset) {
    const unsigned char byte = static_cast<unsigned char>(text[offset]);
    if (byte == '\n') return CharKind::NEWLINE;
    if (byte == ' ' || byte == '\t') return CharKind::SPACE;
    return byte >= 0x80 || std::isalnum(byte) != 0 || byte == '_' ? CharKind::WORD : CharKind::SYMBOL;
}

std::size_t wordLeft(const std::string& text, std::size_t offset) {
    while (offset > 0 && kindAt(text, previousOffset(text, offset)) == CharKind::SPACE) offset = previousOffset(text, offset);
    if (offset == 0) return 0;
    const CharKind kind = kindAt(text, previousOffset(text, offset));
    if (kind == CharKind::NEWLINE) return previousOffset(text, offset);
    while (offset > 0 && kindAt(text, previousOffset(text, offset)) == kind) offset = previousOffset(text, offset);
    return offset;
}

std::size_t wordRight(const std::string& text, std::size_t offset) {
    if (offset >= text.size()) return text.size();
    const CharKind kind = kindAt(text, offset);
    if (kind == CharKind::NEWLINE) return nextOffset(text, offset);
    while (offset < text.size() && kindAt(text, offset) == kind) offset = nextOffset(text, offset);
    while (offset < text.size() && kindAt(text, offset) == CharKind::SPACE) offset = nextOffset(text, offset);
    return offset;
}

} // namespace

std::string TextCursor::selected(const std::string& text) const {
    const std::size_t begin = std::min(selectionBegin(), text.size());
    return text.substr(begin, std::min(selectionEnd(), text.size()) - begin);
}

void TextCursor::moveTo(std::size_t offset, bool extend, bool lineEnd) {
    caretOffset = offset;
    if (!extend) anchorOffset = offset;
    atLineEnd = lineEnd;
    wantedX = NO_COLUMN;
}

void TextCursor::selectAll(const std::string& text) {
    moveTo(0, false);
    moveTo(text.size(), true);
}

void TextCursor::selectWord(const std::string& text) {
    if (text.empty()) return;
    std::size_t at = std::min(caretOffset, text.size());
    // İmleç sözcüğün hemen ardındaysa o sözcük seçilir.
    if (at == text.size() || (at > 0 && kindAt(text, at) != CharKind::WORD && kindAt(text, previousOffset(text, at)) == CharKind::WORD)) {
        at = previousOffset(text, at);
    }
    const CharKind kind = kindAt(text, at);
    if (kind == CharKind::NEWLINE) return;
    std::size_t begin = at;
    std::size_t end = at;
    while (begin > 0 && kindAt(text, previousOffset(text, begin)) == kind) begin = previousOffset(text, begin);
    while (end < text.size() && kindAt(text, end) == kind) end = nextOffset(text, end);
    moveTo(begin, false);
    moveTo(end, true, true);
}

void TextCursor::selectParagraph(const std::string& text) {
    const std::size_t at = std::min(caretOffset, text.size());
    const std::size_t before = at == 0 ? std::string::npos : text.rfind('\n', at - 1);
    const std::size_t after = text.find('\n', at);
    moveTo(before == std::string::npos ? 0 : before + 1, false);
    moveTo(after == std::string::npos ? text.size() : after, true, true);
}

void TextCursor::left(const std::string& text, bool word, bool extend) {
    if (hasSelection() && !extend && !word) moveTo(selectionBegin(), false);
    else moveTo(word ? wordLeft(text, caretOffset) : previousOffset(text, caretOffset), extend);
}

void TextCursor::right(const std::string& text, bool word, bool extend) {
    if (hasSelection() && !extend && !word) moveTo(selectionEnd(), false);
    else moveTo(word ? wordRight(text, caretOffset) : nextOffset(text, caretOffset), extend);
}

std::size_t TextCursor::lineOf(const Kutil::TextLayout& layout) const {
    std::size_t found = 0;
    for (std::size_t i = 0; i < layout.lines.size(); ++i) {
        if (layout.lines[i].offsets.front() > caretOffset) break;
        // Sarılan satırın sonu sonraki satırın başıyla aynı konumdur.
        if (i > 0 && atLineEnd && layout.lines[i].offsets.front() == caretOffset && layout.lines[i - 1].offsets.back() == caretOffset) break;
        found = i;
    }
    return found;
}

TextCursor::Place TextCursor::place(const Kutil::TextLayout& layout) const {
    Place result;
    if (layout.lines.empty()) return result;
    result.line = lineOf(layout);
    const Kutil::TextLine& line = layout.lines[result.line];
    const auto found = std::lower_bound(line.offsets.begin(), line.offsets.end(), caretOffset);
    const std::size_t index = found == line.offsets.end() ? line.offsets.size() - 1 : static_cast<std::size_t>(found - line.offsets.begin());
    result.x = line.carets[index];
    result.top = line.top;
    result.height = line.height;
    return result;
}

std::size_t TextCursor::hit(const Kutil::TextLayout& layout, float x, float y, bool& lineEnd) {
    lineEnd = false;
    if (layout.lines.empty()) return 0;
    std::size_t row = 0;
    while (row + 1 < layout.lines.size() && y >= layout.lines[row + 1].top) ++row;
    const Kutil::TextLine& line = layout.lines[row];
    std::size_t best = 0;
    for (std::size_t i = 1; i < line.carets.size(); ++i) {
        if (std::fabs(line.carets[i] - x) < std::fabs(line.carets[best] - x)) best = i;
    }
    lineEnd = best + 1 == line.offsets.size();
    return line.offsets[best];
}

void TextCursor::vertical(const Kutil::TextLayout& layout, std::size_t line, bool extend) {
    const float column = wantedX > NO_COLUMN ? wantedX : place(layout).x;
    bool lineEnd = false;
    const std::size_t offset = hit(layout, column, layout.lines[line].top + layout.lines[line].height * 0.01f, lineEnd);
    moveTo(offset, extend, lineEnd);
    wantedX = column;
}

void TextCursor::up(const Kutil::TextLayout& layout, bool extend) {
    if (layout.lines.empty()) return;
    const std::size_t line = lineOf(layout);
    if (line == 0) moveTo(0, extend);
    else vertical(layout, line - 1, extend);
}

void TextCursor::down(const std::string& text, const Kutil::TextLayout& layout, bool extend) {
    if (layout.lines.empty()) return;
    const std::size_t line = lineOf(layout);
    if (line + 1 >= layout.lines.size()) moveTo(text.size(), extend, true);
    else vertical(layout, line + 1, extend);
}

void TextCursor::home(const Kutil::TextLayout& layout, bool extend) {
    if (!layout.lines.empty()) moveTo(layout.lines[lineOf(layout)].offsets.front(), extend);
}

void TextCursor::end(const Kutil::TextLayout& layout, bool extend) {
    if (!layout.lines.empty()) moveTo(layout.lines[lineOf(layout)].offsets.back(), extend, true);
}

bool TextCursor::eraseRange(std::string& text, std::size_t begin, std::size_t end) {
    begin = std::min(begin, text.size());
    end = std::min(end, text.size());
    if (begin >= end) return false;
    text.erase(begin, end - begin);
    moveTo(begin, false);
    return true;
}

bool TextCursor::insert(std::string& text, const std::string& typed) {
    const bool erased = eraseRange(text, selectionBegin(), selectionEnd());
    if (typed.empty()) return erased;
    const std::size_t at = std::min(caretOffset, text.size());
    text.insert(at, typed);
    moveTo(at + typed.size(), false);
    return true;
}

bool TextCursor::eraseBackward(std::string& text, bool word) {
    if (hasSelection()) return eraseRange(text, selectionBegin(), selectionEnd());
    return eraseRange(text, word ? wordLeft(text, caretOffset) : previousOffset(text, caretOffset), caretOffset);
}

bool TextCursor::eraseForward(std::string& text, bool word) {
    if (hasSelection()) return eraseRange(text, selectionBegin(), selectionEnd());
    return eraseRange(text, caretOffset, word ? wordRight(text, caretOffset) : nextOffset(text, caretOffset));
}

void TextCursor::follow(const std::string& before, const std::string& after) {
    std::size_t same = 0;
    while (same < before.size() && same < after.size() && before[before.size() - 1 - same] == after[after.size() - 1 - same]) ++same;
    std::size_t offset = after.size() - same;
    while (offset < after.size() && isContinuation(after[offset])) ++offset;
    moveTo(offset, false);
}

} // namespace Kui
