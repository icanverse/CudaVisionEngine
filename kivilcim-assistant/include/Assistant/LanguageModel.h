#ifndef KIVILCIM_ASSISTANT_ASSISTANT_LANGUAGEMODEL_H
#define KIVILCIM_ASSISTANT_ASSISTANT_LANGUAGEMODEL_H

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace Kassist {

    // Küçük metin modeli (multilingual-e5-small, MIT) ve üstündeki özellik sınıflandırıcısı. İşlemcide
    // çalışır. Dosyayı tools/kus_model_uret.py üretir: sözcük tablosu küçük harfli Türkçe / İngilizceye
    // indirilmiş, ağırlıklar int8. Yüklendikten sonra değişmez; birden çok iş parçacığı kullanabilir.
    class LanguageModel {
    public:
        struct Score {
            std::string feature;       // katalogdaki kimlik; "-" kapsam dışı
            float probability = 0.0f;
        };

        LanguageModel();
        ~LanguageModel();
        LanguageModel(const LanguageModel&) = delete;
        LanguageModel& operator=(const LanguageModel&) = delete;

        bool load(const std::filesystem::path& file, std::string& error);
        [[nodiscard]] bool loaded() const;

        // Metin küçük harfli olmalıdır (FeatureCatalog::lower). Birim uzunlukta vektör.
        [[nodiscard]] std::vector<float> embed(std::string_view lowerText) const;
        // Tüm özelliklerin olasılığı, büyükten küçüğe.
        [[nodiscard]] std::vector<Score> classify(std::string_view lowerText) const;
        [[nodiscard]] std::vector<std::uint32_t> tokenize(std::string_view lowerText) const;

    private:
        struct Network;
        std::unique_ptr<Network> network;
    };

} // namespace Kassist

#endif // KIVILCIM_ASSISTANT_ASSISTANT_LANGUAGEMODEL_H
