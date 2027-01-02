#ifndef KIVILCIM_RENDER_RENDER_ADJUSTMENTREGISTRY_H
#define KIVILCIM_RENDER_RENDER_ADJUSTMENTREGISTRY_H

#include "Platform/Locale.h"
#include "Render/ToneCurve.h"

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

class EngineFactory;

namespace Kdepth { class DepthMap; }

namespace Krender {

    // Bir ayarın en çok bu kadar parametresi olur (çekirdek eklentilerine KvParams ile geçer).
    constexpr int MAX_ADJUSTMENT_PARAMETERS = 32;

    // Parametre türleri. Sayı dışındakilerin değeri metindir (AdjustmentValues::texts):
    //   CURVE "0,0;0.5,0.6;1,1" (ToneCurve), COLOR "#rrggbb", LUT başvurusu (LutLibrary).
    enum class ParameterType { NUMBER, CURVE, COLOR, LUT };

    // Parametre değerleri, tanımdaki sırayla. Metin parametresinin sayısı 0, sayınınki boş metindir.
    class AdjustmentValues {
    public:
        std::array<float, MAX_ADJUSTMENT_PARAMETERS> numbers{};
        std::vector<std::string> texts;       // gerekince büyür; eksik olan boş metindir

        float& operator[](std::size_t index) { return numbers[index]; }
        float operator[](std::size_t index) const { return numbers[index]; }
        [[nodiscard]] std::size_t size() const { return numbers.size(); }
        [[nodiscard]] const std::string& text(std::size_t index) const {
            static const std::string empty;
            return index < texts.size() ? texts[index] : empty;
        }
        void setText(std::size_t index, std::string value) {
            if (index >= numbers.size()) return;
            if (texts.size() <= index) texts.resize(index + 1);
            texts[index] = std::move(value);
        }
    };

    struct ParameterDefinition {
        std::string key;          // ör. "parlaklik"; projede değer bu anahtarla saklanır
        std::string nameTr;
        std::string nameEn;
        float neutral = 0.0f;     // etkisiz değer; bu değerdeki adım atlanır
        float minimum = 0.0f;     // kaydırıcı aralığı
        float maximum = 1.0f;
        std::string format = "%.2f";   // kaydırıcıda gösterim (printf)

        ParameterType type = ParameterType::NUMBER;
        std::string neutralText;                  // COLOR'ın varsayılanı; CURVE ve LUT'ta boş (etkisiz)
        CurveKind curve = CurveKind::TONE;        // yalnızca CURVE
        int group = -1;                           // AdjustmentDefinition::groups sırası; -1: grupsuz

        [[nodiscard]] bool isText() const { return type != ParameterType::NUMBER; }
        // Metin bu türe uygun mu (boş metin her zaman uygundur).
        [[nodiscard]] bool accepts(const std::string& text, std::string& error) const;

        [[nodiscard]] const std::string& displayName(bool english = Kcore::Locale::english()) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }
    };

    // Özellikler panelinde sekme olarak gösterilen parametre grubu (manifestte GRUP).
    struct ParameterGroup {
        std::string nameTr;
        std::string nameEn;
        [[nodiscard]] const std::string& displayName(bool english = Kcore::Locale::english()) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }
    };

    // Parametrelerin özel düzenleyicisi (manifestte GORUNUM); STANDARD: türüne göre satırlar.
    //   LEVELS: her grupta siyah, gama, beyaz, çıkış siyahı, çıkış beyazı (histogram üstünde tutamaklar)
    //   RANGES: her grupta 8 renk aralığı (görüntüden sürükleyerek ayarlanabilir)
    //   LENS: şiddetler ve makine / lens seçimi; katsayıları Krender::LensLibrary doldurur
    enum class AdjustmentView { STANDARD, LEVELS, RANGES, LENS };

    // Motorun güncel görüntüsüne (float RGB) ayarı uygular. Etkisiz parametreler atlanır.
    using AdjustmentFunction = std::function<void(EngineFactory& engine, const AdjustmentValues& values)>;

    // Derinlik haritasıyla çalışan ayar (manifestte DERINLIK).
    using DepthAdjustmentFunction = std::function<void(EngineFactory& engine, const AdjustmentValues& values, const Kdepth::DepthMap& depth)>;

    struct AdjustmentDefinition {
        std::string id;           // kalıcıdır: yerleşikte "ayar.parlaklik_kontrast", eklentide "<eklenti>/<yerel kimlik>"
        std::string nameTr;
        std::string nameEn;
        std::string descriptionTr;
        std::string descriptionEn;
        std::string pluginId;     // tanımı getiren eklenti (yerleşikler: kivilcim.yerlesik)
        std::string iconFile;     // UTF-8 mutlak yol (AYAR içindeki IKON, yoksa eklentinin IKON'u); boş: varsayılan
        std::vector<ParameterDefinition> parameters;
        std::vector<ParameterGroup> groups;
        AdjustmentView view = AdjustmentView::STANDARD;
        bool pointwise = false;   // sonuç yalnızca pikselin kendi rengine bağlı (LUT'a yazılabilir)
        AdjustmentFunction apply;                 // derinlikli ayarda derinlik görüntünün kendisinden tahmin edilir
        DepthAdjustmentFunction applyWithDepth;   // boşsa ayar derinlik kullanmaz
        [[nodiscard]] bool usesDepth() const { return static_cast<bool>(applyWithDepth); }
        std::function<bool()> prepare;   // çekirdeği önceden derler (yoksa gerekmez)

        [[nodiscard]] const std::string& displayName(bool english = Kcore::Locale::english()) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }
        [[nodiscard]] const std::string& description(bool english = Kcore::Locale::english()) const {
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

        // Kimliği verilen ayarı uygular. Bilinmeyen kimlikte false. depth: derinlikli ayarların haritası; yoksa
        // görüntüden tahmin edilir.
        static bool apply(EngineFactory& engine, const std::string& id, const AdjustmentValues& values,
                          const Kdepth::DepthMap* depth = nullptr);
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
        inline constexpr const char* DEPTH_BLUR = "ayar.derinlik_bulaniklik";           // miktar, odak, alan, parlama
        inline constexpr const char* FOG = "ayar.sis";                                  // yogunluk, baslangic, renk

        // Programla gelen renk paketi (resources/eklentiler/kivilcim.renk); eklentilerle aynı yoldan yüklenir.
        inline constexpr const char* COLOR_PLUGIN = "kivilcim.renk";
        inline constexpr const char* LEVELS = "kivilcim.renk/seviyeler";     // <kanal>_siyah, _gama, _beyaz, _cikis_siyah, _cikis_beyaz
        inline constexpr const char* CURVES = "kivilcim.renk/egriler";       // rgb, kirmizi, yesil, mavi, parlaklik
        inline constexpr const char* HUE_CURVES = "kivilcim.renk/ton_egrileri";
        inline constexpr const char* COLOR_RANGES = "kivilcim.renk/hsl";     // ton_<renk>, doygunluk_<renk>, parlaklik_<renk>
        inline constexpr const char* SPLIT_TONING = "kivilcim.renk/tonlama";          // guc, golge, isik, denge, gecis, ten
        inline constexpr const char* SELECTIVE_COLOR = "kivilcim.renk/secici_renk";   // guc, renk, tolerans, yumusaklik
        inline constexpr const char* FOCUS_ACCENT = "kivilcim.renk/odak_vurgusu";     // karartma, solma
        inline constexpr const char* LUT = "kivilcim.renk/lut";              // lut, yogunluk

        // Programla gelen lens paketi (resources/eklentiler/kivilcim.lens).
        inline constexpr const char* LENS_PLUGIN = "kivilcim.lens";
        inline constexpr const char* PERSPECTIVE = "kivilcim.lens/perspektif";     // dikey, yatay, aci, oran, olcek, kirp
        inline constexpr const char* DISTORTION = "kivilcim.lens/bozulma";         // bozulma, kirmizi, mavi, kirp
        inline constexpr const char* LENS_PROFILE = "kivilcim.lens/lens_profili";  // siddet_*, kirp, odak, diyafram, carpan, katsayılar
        inline constexpr const char* DENOISE = "kivilcim.lens/gurultu";            // parlaklik, ayrinti, renk
    }

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_ADJUSTMENTREGISTRY_H
