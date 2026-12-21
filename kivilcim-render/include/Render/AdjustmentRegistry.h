#ifndef KIVILCIM_RENDER_RENDER_ADJUSTMENTREGISTRY_H
#define KIVILCIM_RENDER_RENDER_ADJUSTMENTREGISTRY_H

#include <array>
#include <functional>
#include <string>
#include <vector>

class EngineFactory;

namespace Krender {

    // Bir ayarın en çok bu kadar parametresi olur (çekirdek eklentilerine KvParams ile geçer).
    constexpr int MAX_ADJUSTMENT_PARAMETERS = 16;

    // Parametre değerleri, tanımdaki sırayla.
    using AdjustmentValues = std::array<float, MAX_ADJUSTMENT_PARAMETERS>;

    struct ParameterDefinition {
        std::string key;          // ör. "parlaklik"; projede değer bu anahtarla saklanır
        std::string nameTr;
        std::string nameEn;
        float neutral = 0.0f;     // etkisiz değer; bu değerdeki adım atlanır
        float minimum = 0.0f;     // kaydırıcı aralığı
        float maximum = 1.0f;
        std::string format = "%.2f";   // kaydırıcıda gösterim (printf)

        [[nodiscard]] const std::string& displayName(bool english = false) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }
    };

    // Motorun güncel görüntüsüne (float RGB) ayarı uygular. Etkisiz parametreler atlanır.
    using AdjustmentFunction = std::function<void(EngineFactory& engine, const AdjustmentValues& values)>;

    struct AdjustmentDefinition {
        std::string id;           // kalıcıdır: yerleşikte "ayar.parlaklik_kontrast", eklentide "<eklenti>/<yerel kimlik>"
        std::string nameTr;
        std::string nameEn;
        std::string descriptionTr;
        std::string descriptionEn;
        std::string pluginId;     // tanımı getiren eklenti (yerleşikler: kivilcim.yerlesik)
        std::string iconFile;     // UTF-8 mutlak yol (AYAR içindeki IKON, yoksa eklentinin IKON'u); boş: varsayılan
        std::vector<ParameterDefinition> parameters;
        AdjustmentFunction apply;

        [[nodiscard]] const std::string& displayName(bool english = false) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }
        [[nodiscard]] const std::string& description(bool english = false) const {
            return english && !descriptionEn.empty() ? descriptionEn : descriptionTr;
        }
        [[nodiscard]] bool isBuiltin() const;

        // Parametreleri etkisiz değerleriyle dolu değer dizisi.
        [[nodiscard]] AdjustmentValues neutralValues() const;
        // Tüm parametreler etkisizse true (ayar görüntüyü değiştirmez).
        [[nodiscard]] bool isNeutral(const AdjustmentValues& values) const;
        // Anahtarı verilen parametrenin sırası; yoksa -1.
        [[nodiscard]] int parameterIndex(const std::string& key) const;
    };

    // Ayarların tek kayıt defteri. Yerleşik ayarlar da eklenti sözleşmesiyle kaydolur: programa gömülü
    // manifest (kivilcim.yerlesik) ilk erişimde Kplugin üzerinden yüklenir. Eklentiler (Kplugin, AYAR
    // katkısı) aynı yoldan gelir. Tanımlar silinmez taşınmaz: find() işaretçisi program boyunca geçerlidir
    // (yalnızca yükleme sırasında başarısız olan eklentinin tanımları kaldırılır).
    class AdjustmentRegistry {
    public:
        // Aynı kimlik varsa false (ilk kayıt geçerli kalır).
        static bool add(AdjustmentDefinition definition);
        // Yükleme sırasında geri alma (başarısız eklenti).
        static void remove(const std::string& id);
        [[nodiscard]] static const AdjustmentDefinition* find(const std::string& id);
        // Kayıt sırasıyla (önce yerleşikler).
        [[nodiscard]] static std::vector<const AdjustmentDefinition*> all();

        // Kimliği verilen ayarı uygular. Bilinmeyen kimlikte false.
        static bool apply(EngineFactory& engine, const std::string& id, const AdjustmentValues& values);
    };

    // Eklenti desteğini kurar (AYAR işleyicisi + yerleşik manifest) ve kurulu eklentileri
    // (program ve kullanıcı klasörleri) yükler. Programın açılışında bir kez çağrılır; tekrarı bir şey yapmaz.
    void loadPlugins();

    // Yerleşik ayar kimlikleri.
    namespace AdjustmentIds {
        inline constexpr const char* BUILTIN_PLUGIN = "kivilcim.yerlesik";
        inline constexpr const char* BRIGHTNESS_CONTRAST = "ayar.parlaklik_kontrast";   // parlaklik, kontrast
        inline constexpr const char* COLOR_BALANCE = "ayar.renk_dengesi";               // sicaklik, ton
        inline constexpr const char* EXPOSURE_GAMMA = "ayar.pozlama_gama";              // pozlama, gama
        inline constexpr const char* SHADOWS_HIGHLIGHTS = "ayar.golge_isik";            // golge, isik
        inline constexpr const char* HUE_SATURATION = "ayar.ton_doygunluk";             // aci, doygunluk, aciklik
        inline constexpr const char* BLUR_SHARPEN = "ayar.bulaniklik_netlik";           // bulaniklik, netlik
    }

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_ADJUSTMENTREGISTRY_H
