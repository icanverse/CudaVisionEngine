#ifndef KIVILCIM_ASSISTANT_ASSISTANT_FEATURECATALOG_H
#define KIVILCIM_ASSISTANT_ASSISTANT_FEATURECATALOG_H

#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace Kassist {

    // Sözcük kalıpları: "aydınlat*" (devamı serbest), "çok daha" (art arda sözcükler).
    struct WordPatterns {
        std::vector<std::vector<std::string>> patterns;
        [[nodiscard]] bool matches(const std::vector<std::string>& words) const;
    };

    // Programın bir özelliği: nasıl istenir, nasıl uygulanır.
    struct Feature {
        std::string id;              // "pozlama"
        std::string nameTr;
        std::string nameEn;
        // "olcum": miktarı Krender::AdjustmentAdvisor bulur; "onayar <kimlik>", "renk", "arac <ad>";
        // "ayar <kimlik> [anahtar=orta güçteki değer ...]" (değer yoksa ayar açılır, kullanıcı doldurur)
        std::string action;
        int fixedDirection = 0;      // YON: istek hep aynı yönde (gürültü azaltılır)
        bool corrective = false;     // DUZELT: sıfat sorunu anlatır ("gölgeler çok koyu" → aç), yön terstir
        WordPatterns increase, decrease;     // eylem: aydınlat / karart
        WordPatterns plentiful, scarce;      // sıfat: parlak / karanlık
        WordPatterns terms;                  // geçiyorsa özellik kesinleşir
    };

    // Özellik kataloğu (resources/kus/ozellikler.kvlcm-kus): modelin eğitildiği örneklerle aynı dosya.
    class FeatureCatalog {
    public:
        bool load(const std::filesystem::path& file, std::string& error);

        [[nodiscard]] const Feature* find(const std::string& id) const;
        [[nodiscard]] const std::vector<Feature>& features() const { return list; }
        // Ortak sözcükler: AYIR, BIRLIKTE, BIRAZ, COKCA, YAKINMA, KESIN_YAKINMA, ISTEK, ARTIR, AZALT, TERS
        [[nodiscard]] const WordPatterns& words(const std::string& name) const;
        // Metinde adı geçen renk aralığı ("mavi"); yoksa boş.
        [[nodiscard]] std::string color(const std::vector<std::string>& words) const;

        // Küçük harf (UTF-8; Türkçe metinde I → ı).
        [[nodiscard]] static std::string lower(std::string_view text);
        // Küçük harfli metnin sözcükleri; noktalama atılır, "b&w" tek sözcüktür.
        [[nodiscard]] static std::vector<std::string> split(std::string_view lowerText);

    private:
        std::vector<Feature> list;
        std::map<std::string, WordPatterns> shared;
        std::vector<std::pair<std::string, WordPatterns>> colors;
    };

} // namespace Kassist

#endif // KIVILCIM_ASSISTANT_ASSISTANT_FEATURECATALOG_H
