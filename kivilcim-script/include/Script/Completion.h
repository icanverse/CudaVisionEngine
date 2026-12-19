#ifndef KIVILCIM_SCRIPT_SCRIPT_COMPLETION_H
#define KIVILCIM_SCRIPT_SCRIPT_COMPLETION_H

#include "Script/ScriptTypes.h"

#include <string>
#include <string_view>
#include <vector>

namespace Kscript {

    struct CompletionItem {
        enum class Kind { KEYWORD, FUNCTION, METHOD, VARIABLE, SNIPPET };

        Kind kind = Kind::FUNCTION;
        std::string label;           // listede görünen
        std::string insertText;      // yazılan sözcüğün yerine konur
        int cursorOffset = 0;        // ekledikten sonra imleç kaydırması (ör. parantez içine: -1)
        std::string detail;          // imza / tür
        std::string documentation;
    };

    struct CompletionResult {
        std::vector<CompletionItem> items;
        int replaceStart = 0;        // satırda değiştirilecek sözcüğün başı (bayt)
        int replaceEnd = 0;          // imleç (bayt)
        bool memberContext = false;  // '.' sonrası: yalnızca yöntemler
    };

    // İmlecin içinde olduğu çağrının imzası (parametre ipucu).
    struct SignatureHelp {
        bool active = false;
        std::string commandName;
        std::vector<std::string> parameters;   // "miktar: sayı = 0"
        int activeParameter = 0;
        std::string documentation;
    };

    // Öneriler. line / byteColumn: imleç (0 tabanlı, satır içi bayt). Yalnızca
    // seçili dildeki adlar önerilir; ön ek büyük/küçük harf duyarsız eşleşir,
    // başlayanlar önce, içerenler sonra gelir. Değişkenler imleçten önce
    // tanımlananlardır. Ön ek boşsa ve '.' sonrası değilse liste boştur
    // (force true ise tümü: Ctrl+Boşluk).
    class Completion {
    public:
        [[nodiscard]] static CompletionResult complete(std::string_view source, int line, int byteColumn,
                                                       Language language, bool force = false);
        [[nodiscard]] static SignatureHelp signature(std::string_view source, int line, int byteColumn, Language language);
    };

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_COMPLETION_H
