#ifndef KIVILCIM_UI_TOOLS_TEXTCURSOR_H
#define KIVILCIM_UI_TOOLS_TEXTCURSOR_H

#include "Text/TextStyle.h"

#include <cstddef>
#include <string>

namespace Kui {

    // Metin içindeki imleç ve seçim. Konumlar UTF-8 bayt konumudur ve hep bir harf sınırındadır. Satırla ilgili
    // hareketler yerleşimi (Kutil::TextLayout) kullanır; çizim ve klavye bilgisi TextTool'dadır.
    class TextCursor {
    public:
        // İmlecin ekrana çizileceği yer (yerleşimin birimiyle).
        struct Place {
            std::size_t line = 0;
            float x = 0.0f;
            float top = 0.0f;
            float height = 0.0f;
        };

        [[nodiscard]] std::size_t caret() const { return caretOffset; }
        [[nodiscard]] std::size_t selectionBegin() const { return caretOffset < anchorOffset ? caretOffset : anchorOffset; }
        [[nodiscard]] std::size_t selectionEnd() const { return caretOffset < anchorOffset ? anchorOffset : caretOffset; }
        [[nodiscard]] bool hasSelection() const { return caretOffset != anchorOffset; }
        [[nodiscard]] std::string selected(const std::string& text) const;

        // extend: seçim büyür (Shift); değilse seçim bırakılır.
        void moveTo(std::size_t offset, bool extend, bool lineEnd = false);
        void selectAll(const std::string& text);
        void selectWord(const std::string& text);
        void selectParagraph(const std::string& text);

        void left(const std::string& text, bool word, bool extend);
        void right(const std::string& text, bool word, bool extend);
        void up(const Kutil::TextLayout& layout, bool extend);
        void down(const std::string& text, const Kutil::TextLayout& layout, bool extend);
        void home(const Kutil::TextLayout& layout, bool extend);
        void end(const Kutil::TextLayout& layout, bool extend);

        // Seçimin yerine yazar. Metin değiştiyse true.
        bool insert(std::string& text, const std::string& typed);
        bool eraseBackward(std::string& text, bool word);
        bool eraseForward(std::string& text, bool word);

        // Metin dışarıdan değişti (geri al / yinele): imleç değişen yerin sonuna gider.
        void follow(const std::string& before, const std::string& after);

        [[nodiscard]] Place place(const Kutil::TextLayout& layout) const;
        // Noktaya en yakın harf sınırı; lineEnd: sarılan satırın sonu (sonraki satırın başıyla aynı konum).
        static std::size_t hit(const Kutil::TextLayout& layout, float x, float y, bool& lineEnd);

    private:
        std::size_t caretOffset = 0;
        std::size_t anchorOffset = 0;
        bool atLineEnd = false;
        float wantedX = -1e30f;         // dikey harekette korunan sütun; geçersizse çok küçük

        bool eraseRange(std::string& text, std::size_t begin, std::size_t end);
        void vertical(const Kutil::TextLayout& layout, std::size_t line, bool extend);
        [[nodiscard]] std::size_t lineOf(const Kutil::TextLayout& layout) const;
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_TEXTCURSOR_H
