#ifndef KIVILCIM_SCRIPT_SCRIPT_SCRIPTTYPES_H
#define KIVILCIM_SCRIPT_SCRIPT_SCRIPTTYPES_H

#include <string>
#include <string_view>

namespace Kscript {

    // Komut ve anahtar kelime adlarının dili. Ayrıştırıcı ikisini de her zaman
    // kabul eder; dil yalnızca önerileri ve üretilen kodu belirler.
    enum class Language { TURKISH = 0, ENGLISH = 1 };

    // Betik dosyası uzantısı.
    inline constexpr const char* FILE_EXTENSION = ".kvlcm-betik";

    // Kaynaktaki konum: satır ve sütun 0 tabanlı, sütun satır içi BAYT indeksidir (UTF-8).
    struct SourceRange {
        int line = 0;
        int column = 0;
        int length = 0;
    };

    // ERROR değil: windows.h ERROR makrosu tanımlar.
    enum class Severity { FAILURE, WARNING };

    struct Diagnostic {
        Severity severity = Severity::FAILURE;
        SourceRange range;
        std::string message;     // Türkçe
    };

    // Değer türleri. TEXT / DEPTH / LIGHT / MASK çalışma alanının katman türleridir. DOCUMENT / PAGE yalnızca
    // eklenti betiklerinde anlamlıdır (açık belge ve sayfaları); doğruluk değerleri sayıdır (1 / 0).
    enum class ValueType { NONE, NUMBER, STRING, IMAGE, TEXT, DEPTH, LIGHT, MASK, DOCUMENT, PAGE, ANY };

    [[nodiscard]] inline const char* typeName(ValueType type) {
        switch (type) {
            case ValueType::NUMBER: return "sayı";
            case ValueType::STRING: return "yazı";
            case ValueType::IMAGE:  return "resim";
            case ValueType::TEXT:   return "metin";
            case ValueType::DEPTH:  return "fiziksel";
            case ValueType::LIGHT:  return "ışık";
            case ValueType::MASK:   return "maske";
            case ValueType::DOCUMENT: return "belge";
            case ValueType::PAGE:   return "sayfa";
            case ValueType::ANY:    return "değer";
            default:                return "boş";
        }
    }

    // Tür anahtar kelimeleri (bildirim: "resim foto = …"). Bağlamsaldır: yalnızca
    // "tür ad =" kalıbında tür sayılır; başka yerde değişken adı olabilir.
    struct TypeKeyword {
        const char* turkish;
        const char* english;
        ValueType type;
    };

    inline constexpr TypeKeyword TYPE_KEYWORDS[] = {
        {"resim", "image", ValueType::IMAGE},
        {"metin", "text", ValueType::TEXT},
        {"fiziksel", "depth", ValueType::DEPTH},
        {"ışık", "light", ValueType::LIGHT},
        {"isik", "light", ValueType::LIGHT},     // Türkçe karaktersiz yazım
        {"maske", "mask", ValueType::MASK},
        {"sayi", "number", ValueType::NUMBER},
        {"yazi", "string", ValueType::STRING},
        {"belge", "document", ValueType::DOCUMENT},
        {"sayfa", "page", ValueType::PAGE},
    };

    // Eklenti betiklerinde hazır gelen açık belge değişkeni.
    inline constexpr const char* DOCUMENT_VARIABLE = "belge";
    inline constexpr const char* DOCUMENT_VARIABLE_ENGLISH = "document";

    [[nodiscard]] inline ValueType typeFromKeyword(std::string_view word) {
        for (const TypeKeyword& keyword : TYPE_KEYWORDS) {
            if (word == keyword.turkish || word == keyword.english) return keyword.type;
        }
        return ValueType::NONE;
    }

    [[nodiscard]] inline const char* typeKeyword(ValueType type, Language language) {
        for (const TypeKeyword& keyword : TYPE_KEYWORDS) {
            if (keyword.type == type) return language == Language::ENGLISH ? keyword.english : keyword.turkish;
        }
        return "";
    }

    // Bir türün değeri, beklenen türün yerine geçebilir mi? (fiziksel → resim: gri harita)
    [[nodiscard]] inline bool assignable(ValueType from, ValueType to) {
        if (from == to || from == ValueType::ANY || to == ValueType::ANY) return true;
        if (to == ValueType::IMAGE && from == ValueType::DEPTH) return true;
        if (to == ValueType::TEXT && from == ValueType::STRING) return true;   // metin baslik = "MERHABA"
        return false;
    }

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_SCRIPTTYPES_H
