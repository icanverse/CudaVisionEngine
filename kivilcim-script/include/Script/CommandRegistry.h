#ifndef KIVILCIM_SCRIPT_SCRIPT_COMMANDREGISTRY_H
#define KIVILCIM_SCRIPT_SCRIPT_COMMANDREGISTRY_H

#include "Script/ScriptTypes.h"

#include <string>
#include <string_view>
#include <vector>

namespace Kscript {

    enum class CommandId {
        // Giriş / çıkış
        READ, PRINT, SAVE,
        // Ayarlar (resmi yerinde değiştirir; isteğe bağlı son argüman maske)
        BRIGHTNESS, CONTRAST, SATURATION, HUE, EXPOSURE, GAMMA, WHITE_BALANCE, SHADOWS, HIGHLIGHTS,
        // Kayıt defterindeki herhangi bir ayar (yerleşik ya da eklenti): resim.ayar("kimlik", değerler…)
        ADJUST,
        // Renk araçları (kivilcim.renk): seviyeler, eğriler, renk aralıkları, LUT
        LEVELS, AUTO_LEVELS, CURVE, HUE_CURVE, COLOR_RANGE, LUT, LUT_IMAGE, LUT_SAVE,
        // Filtreler
        BLUR, GAUSSIAN_BLUR, SHARPEN, EMBOSS, RETINEX,
        // Analiz (yeni değer döndürür)
        EDGES, SOBEL_X, SOBEL_Y, DEPTH_MAP, MOTION,
        // Görselleştirme (döngüdeki önceki resme göre hareket)
        MOTION_COLOR, MOTION_ARROWS, NORMAL_MAP,
        // Renk
        SELECT_COLOR, RECOLOR,
        // Birleştirme ve geometri
        BLEND, LAYER, CROP, RESIZE,
        // Katmanlar: metin ekleme, ışıklandırma
        ADD_TEXT, ILLUMINATE, AMBIENT, SHADOW_STRENGTH, PORTRAIT_LIGHT,
        // Katman dönüşümü: yalnızca katman(…) ve ekle(…) zincirinde, yazıldığı sırayla
        TRANSFORM, WARP, WARP_POINTS,
        // Lens; rötuş (maskenin gösterdiği yerde) ve görüntüden maske
        PERSPECTIVE, DISTORTION, LENS_PROFILE, DENOISE,
        CLONE, HEAL, CONTENT_FILL, SIMILAR_COLOR, COLOR_MASK,
        // Metin
        TEXT_POSITION, TEXT_SIZE, TEXT_FONT, TEXT_COLOR, TEXT_BOLD, TEXT_ITALIC, TEXT_ALIGN, TEXT_WIDTH,
        TEXT_OUTLINE, TEXT_SHADOW,
        // Işık
        POINT_LIGHT, PARALLEL_LIGHT, SPOT_LIGHT,
        LIGHT_COLOR, LIGHT_POWER, LIGHT_HEIGHT, LIGHT_REACH, LIGHT_CONE,
        // Maske
        MASK_BOX, MASK_ELLIPSE, MASK_FREEFORM, MASK_IMAGE,
        MASK_UNION, MASK_SUBTRACT, MASK_INTERSECT, MASK_INVERT, MASK_FEATHER,
        // Fiziksel katman
        DEPTH_CONTOUR, DEPTH_REGION,
        // Belge (eklenti betikleri): açık belge ve sayfaları
        DOC_PAGE_COUNT, DOC_ACTIVE_PAGE, DOC_PAGE, DOC_ADD_PAGE, DOC_GO, DOC_EXPORT,
        PAGE_NAME, PAGE_INDEX, PAGE_MOVE, PAGE_RENAME,
        // Sunum araçları (OZELLIK sunum açıkken): gösterim, müzik, sayfa sesi, geçiş
        DOC_SHOW_START, DOC_SHOW_STOP, DOC_SHOWING, DOC_MUSIC, DOC_AUTO_ADVANCE, DOC_SLIDE_SIZE,
        PAGE_TRANSITION, PAGE_TRANSITION_ID, PAGE_SOUND,
        // Eklenti ayarları ve bildirim
        SETTING, SETTING_WRITE, NOTIFY, PICK_OPEN, PICK_SAVE
    };

    // yak(…) ardından gelen ışık ayarları (ortam, golge, portre)
    [[nodiscard]] constexpr bool isLightingOption(CommandId id) {
        return id == CommandId::AMBIENT || id == CommandId::SHADOW_STRENGTH || id == CommandId::PORTRAIT_LIGHT;
    }

    // Katman zinciri: foto.katman("a.png").buk("yay", 0.4).donustur(0.1, 0, 0.5)
    [[nodiscard]] constexpr bool isLayerTransform(CommandId id) {
        return id == CommandId::TRANSFORM || id == CommandId::WARP || id == CommandId::WARP_POINTS;
    }
    [[nodiscard]] constexpr bool isTransformable(CommandId id) { return id == CommandId::LAYER || id == CommandId::ADD_TEXT; }

    enum class CommandKind {
        FUNCTION,   // oku("...")
        METHOD      // resim.parlak(0.1)
    };

    enum class CommandCategory { INPUT_OUTPUT, ADJUSTMENT, FILTER, ANALYSIS, VISUALIZATION, COLOR, COMPOSE,
                                 TEXT, LIGHT, MASK, DEPTH, DOCUMENT };

    struct Parameter {
        const char* turkish;
        const char* english;
        ValueType type;
        bool optional;
        double defaultNumber;
        bool variadic = false;     // son parametre: aynı türden istenen sayıda (hat: x1, y1, x2, y2, …)
    };

    // Bir komut: iki dilde ad, hedef türü (yöntemlerde), parametreler, dönüş ve açıklama.
    // mutates: hedefi yerinde değiştirir ve hedefi döndürür (zincirlenir);
    // false ise hedefe dokunmadan yeni değer döndürür.
    struct Command {
        CommandId id;
        CommandKind kind;
        CommandCategory category;
        ValueType target;            // METHOD: hangi türün üzerinde çağrılır; FUNCTION: NONE
        const char* turkish;
        const char* english;
        std::vector<Parameter> parameters;
        ValueType returns;
        bool mutates;
        const char* docTurkish;
        const char* docEnglish;

        [[nodiscard]] const char* name(Language language) const {
            return language == Language::ENGLISH ? english : turkish;
        }
        [[nodiscard]] const char* doc(Language language) const {
            return language == Language::ENGLISH ? docEnglish : docTurkish;
        }
        [[nodiscard]] int requiredCount() const;
        [[nodiscard]] bool isVariadic() const { return !parameters.empty() && parameters.back().variadic; }
        [[nodiscard]] std::string signature(Language language) const;   // parlak(miktar: sayı, maske?: maske)
    };

    // Anahtar kelimeler: döngü (her / for), işlem tanımı (islem / function), koşul (eger / if, degilse / else),
    // olay (olay / on), mantık (ve / and, veya / or, degil / not) ve doğruluk değerleri (dogru / true = 1, yanlis / false = 0).
    struct Keywords {
        static constexpr const char* LOOP_TURKISH = "her";
        static constexpr const char* LOOP_ENGLISH = "for";
        static constexpr const char* PROCEDURE_TURKISH = "islem";
        static constexpr const char* PROCEDURE_ENGLISH = "function";

        static constexpr const char* IF_TURKISH = "eger";
        static constexpr const char* IF_ENGLISH = "if";
        static constexpr const char* ELSE_TURKISH = "degilse";
        static constexpr const char* ELSE_ENGLISH = "else";
        static constexpr const char* EVENT_TURKISH = "olay";
        static constexpr const char* EVENT_ENGLISH = "on";

        [[nodiscard]] static bool isIf(std::string_view word) { return word == IF_TURKISH || word == "eğer" || word == IF_ENGLISH; }
        [[nodiscard]] static bool isElse(std::string_view word) {
            return word == ELSE_TURKISH || word == "değilse" || word == ELSE_ENGLISH;
        }
        [[nodiscard]] static bool isEvent(std::string_view word) { return word == EVENT_TURKISH || word == EVENT_ENGLISH; }
        [[nodiscard]] static bool isAnd(std::string_view word) { return word == "ve" || word == "and"; }
        [[nodiscard]] static bool isOr(std::string_view word) { return word == "veya" || word == "or"; }
        [[nodiscard]] static bool isNot(std::string_view word) { return word == "degil" || word == "değil" || word == "not"; }
        [[nodiscard]] static bool isTrue(std::string_view word) { return word == "dogru" || word == "doğru" || word == "true"; }
        [[nodiscard]] static bool isFalse(std::string_view word) { return word == "yanlis" || word == "yanlış" || word == "false"; }
        // Değer ya da ad olarak kullanılamayan sözcükler (dogru / yanlis değerdir, burada sayılmaz).
        [[nodiscard]] static bool isReserved(std::string_view word) {
            return isLoop(word) || isProcedure(word) || isIf(word) || isElse(word) || isEvent(word) || isAnd(word) ||
                   isOr(word) || isNot(word);
        }

        [[nodiscard]] static bool isLoop(std::string_view word) { return word == LOOP_TURKISH || word == LOOP_ENGLISH; }
        [[nodiscard]] static bool isProcedure(std::string_view word) {
            return word == PROCEDURE_TURKISH || word == PROCEDURE_ENGLISH;
        }
        [[nodiscard]] static const char* loop(Language language) { return language == Language::ENGLISH ? LOOP_ENGLISH : LOOP_TURKISH; }
        [[nodiscard]] static const char* procedure(Language language) {
            return language == Language::ENGLISH ? PROCEDURE_ENGLISH : PROCEDURE_TURKISH;
        }
    };

    // Eklenti betiklerinin olayları: olay sayfaDegisti(sayfa) { … }. Belge olayları yalnızca eklentide tetiklenir.
    struct EventInfo {
        const char* turkish;
        const char* english;
        int parameterCount;          // 0 ya da 1
        ValueType parameterType;     // tek parametrenin türü
        const char* docTurkish;
        const char* docEnglish;

        [[nodiscard]] const char* name(Language language) const { return language == Language::ENGLISH ? english : turkish; }
    };

    [[nodiscard]] const std::vector<EventInfo>& events();
    // Türkçe ya da İngilizce adla arar.
    [[nodiscard]] const EventInfo* findEvent(std::string_view name);

    class CommandRegistry {
    public:
        [[nodiscard]] static const std::vector<Command>& all();
        [[nodiscard]] static const Command& get(CommandId id);

        // İşlev adı (iki dilde).
        [[nodiscard]] static const Command* findFunction(std::string_view name);
        // Yöntem: ad + hedef türü. Hedef ANY ise ada uyan ilk yöntem.
        [[nodiscard]] static const Command* findMethod(std::string_view name, ValueType target);
        [[nodiscard]] static const Command* findAny(std::string_view name);

        // Argümanları parametrelere bağlar. Maske gibi isteğe bağlı sondaki bir parametre,
        // aradaki isteğe bağlı parametreler atlanarak doğrudan verilebilir
        // (foto.beyazDenge(25, sol)). Değişken parametre kalan tüm argümanları alır.
        // parameterOf[i]: i. argümanın parametre indeksi. Hata: false + Türkçe mesaj.
        [[nodiscard]] static bool bind(const Command& command, const std::vector<ValueType>& arguments,
                                       std::vector<int>& parameterOf, std::string& error, Language language);

        // Bilinmeyen ad için en yakın komut (düzenleme uzaklığına göre; yoksa nullptr).
        [[nodiscard]] static const Command* closest(std::string_view name, CommandKind kind, ValueType target, Language language);
    };

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_COMMANDREGISTRY_H
