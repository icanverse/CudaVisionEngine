#ifndef KIVILCIM_ASSISTANT_ASSISTANT_WISHPARSER_H
#define KIVILCIM_ASSISTANT_ASSISTANT_WISHPARSER_H

#include "Assistant/FeatureCatalog.h"
#include "Assistant/LanguageModel.h"

#include <string>
#include <string_view>
#include <vector>

namespace Kassist {

    // Cümlenin bir parçasından çıkan istek.
    struct Wish {
        // İstek uygulanmadan önce kullanıcıya sorulması gereken
        enum class Question { NONE, FEATURE, DIRECTION, COLOR };
        struct Candidate {
            std::string feature;
            int direction = 0;                  // 0: gerekmiyor ya da anlaşılmadı
        };

        std::string text;                       // parçanın kendisi
        std::string feature;                    // katalog kimliği; "-": program bunu yapamaz
        Question question = Question::FEATURE;
        float confidence = 0.0f;                // modelin tahmini, terim eklenmiş hâliyle
        std::vector<Candidate> candidates;      // en olası özellikler, sırayla (en çok üç)
        int direction = 0;                      // +1 artır, -1 azalt, 0 gerekmiyor ya da anlaşılmadı
        float strength = 1.0f;                  // 0.5 "biraz", 1 orta, 1.6 "çok"
        float percent = 0.0f;                   // "%20"; yoksa 0
        std::string color;                      // renk aralığı isteğinde ("mavi")

        [[nodiscard]] bool certain() const { return question == Question::NONE; }
    };

    // Yazılan isteği programın özelliklerine çevirir. Özelliği model ve terimler, yön ile miktarı kurallar bulur.
    class WishParser {
    public:
        static constexpr float CERTAIN = 0.6f;       // bunun altındaki tahmin kullanıcıya sorulur

        WishParser(const FeatureCatalog& catalog, const LanguageModel& model) : catalog(catalog), model(model) {}

        [[nodiscard]] std::vector<Wish> parse(std::string_view text) const;

        // Kullanıcı adaylardan birini seçti: eksik yön ya da renk varsa question onu gösterir.
        void choose(Wish& wish, const Wish::Candidate& candidate) const;

    private:
        [[nodiscard]] std::vector<std::string> parts(const std::string& lowerText) const;
        // Bağlaçsız ikinci isteğin ilk sözcüğü; yoksa 0.
        [[nodiscard]] std::size_t secondWish(const std::vector<std::string>& words) const;
        [[nodiscard]] Wish understand(const std::string& part) const;
        // Özelliği belli olan istekte eksik kalan: renk, yön ya da hiçbiri.
        [[nodiscard]] Wish::Question missing(const Wish& wish) const;
        [[nodiscard]] int direction(const Feature& feature, const std::vector<std::string>& words) const;

        const FeatureCatalog& catalog;
        const LanguageModel& model;
    };

} // namespace Kassist

#endif // KIVILCIM_ASSISTANT_ASSISTANT_WISHPARSER_H
