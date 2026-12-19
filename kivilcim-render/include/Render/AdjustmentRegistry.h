#ifndef KIVILCIM_RENDER_RENDER_ADJUSTMENTREGISTRY_H
#define KIVILCIM_RENDER_RENDER_ADJUSTMENTREGISTRY_H

#include <array>
#include <string>
#include <vector>

class EngineFactory;

namespace Krender {

    // Bir ayarın en çok bu kadar parametresi olur.
    constexpr int MAX_ADJUSTMENT_PARAMETERS = 4;

    // Parametre değerleri, tanımdaki sırayla.
    using AdjustmentValues = std::array<float, MAX_ADJUSTMENT_PARAMETERS>;

    struct ParameterDefinition {
        std::string key;          // ör. "parlaklik"
        std::string nameTr;
        std::string nameEn;
        float neutral = 0.0f;     // etkisiz değer; bu değerdeki adım atlanır
        float minimum = 0.0f;
        float maximum = 1.0f;
    };

    // Motorun güncel görüntüsüne (float RGB) ayarı uygular. Etkisiz parametreler atlanır.
    using AdjustmentFunction = void (*)(EngineFactory& engine, const AdjustmentValues& values);

    struct AdjustmentDefinition {
        std::string id;           // ör. "ayar.parlaklik_kontrast"; kalıcıdır, değiştirilmez
        std::string nameTr;
        std::string nameEn;
        std::vector<ParameterDefinition> parameters;
        AdjustmentFunction apply = nullptr;

        // Parametreleri etkisiz değerleriyle dolu değer dizisi.
        [[nodiscard]] AdjustmentValues neutralValues() const;
        // Tüm parametreler etkisizse true (ayar görüntüyü değiştirmez).
        [[nodiscard]] bool isNeutral(const AdjustmentValues& values) const;
        // Anahtarı verilen parametrenin sırası; yoksa -1.
        [[nodiscard]] int parameterIndex(const std::string& key) const;
    };

    // Ayarların tek kayıt defteri. Yerleşik ayarlar ilk erişimde kaydolur;
    // eklentiler (Kplugin) ileride aynı add() ile kaydolacak.
    class AdjustmentRegistry {
    public:
        // Aynı kimlik varsa false (ilk kayıt geçerli kalır).
        static bool add(AdjustmentDefinition definition);
        [[nodiscard]] static const AdjustmentDefinition* find(const std::string& id);
        [[nodiscard]] static const std::vector<AdjustmentDefinition>& all();

        // Kimliği verilen ayarı uygular. Bilinmeyen kimlikte false.
        static bool apply(EngineFactory& engine, const std::string& id, const AdjustmentValues& values);
    };

    // Yerleşik ayar kimlikleri.
    namespace AdjustmentIds {
        inline constexpr const char* BRIGHTNESS_CONTRAST = "ayar.parlaklik_kontrast";   // parlaklik, kontrast
        inline constexpr const char* COLOR_BALANCE = "ayar.renk_dengesi";               // sicaklik, ton
        inline constexpr const char* EXPOSURE_GAMMA = "ayar.pozlama_gama";              // pozlama, gama
        inline constexpr const char* SHADOWS_HIGHLIGHTS = "ayar.golge_isik";            // golge, isik
        inline constexpr const char* HUE_SATURATION = "ayar.ton_doygunluk";             // aci, doygunluk, aciklik
        inline constexpr const char* BLUR_SHARPEN = "ayar.bulaniklik_netlik";           // bulaniklik, netlik
    }

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_ADJUSTMENTREGISTRY_H
