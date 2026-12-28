#ifndef KIVILCIM_PLUGIN_PLUGIN_UICONTRIBUTIONREGISTRY_H
#define KIVILCIM_PLUGIN_PLUGIN_UICONTRIBUTIONREGISTRY_H

#include "Platform/Locale.h"
#include <string>
#include <vector>

namespace Kplugin {

    // Arayüz katkı noktaları. Öğeler manifestte tanımlanır; tıklanınca / değişince eklentinin
    // betiğindeki işlem çağrılır. Eklenti arayüz kodu yazmaz: öğeleri motor kendi görünümüyle çizer.
    //
    //   MENU <yerel> <dosya|duzen|katmanlar|filtreler|araclar> "Ad" ["Name"] <işlem>
    //   ALT_BAR <yerel> <ikon> "İpucu" ["Tooltip"] <işlem>
    //   SAYFA_ARASI <yerel> <ikon> "Ad" ["Name"] <işlem>        # işlem(önceki, sonraki)
    //   DISA_AKTAR <yerel> <uzantı> "Ad" ["Name"] <işlem>       # işlem(hedef yol)
    //   PANEL <yerel> "Başlık" ["Title"]
    //     KAYDIRICI <k> "Ad" ["Name"] <varsayılan> <en az> <en çok> [bicim=%.2f] [islem=<işlem>]
    //     ANAHTAR <k> "Ad" ["Name"] <0|1> [islem=<işlem>]
    //     METIN <k> "Ad" ["Name"] ["varsayilan=..."] [islem=<işlem>]
    //     DUGME <k> "Ad" ["Name"] islem=<işlem>
    //   SON
    //   (Denetimlerdeki isteğe bağlı parçalar anahtar=değer biçimindedir: okuyucu tırnaklı ve tırnaksız sözcüğü
    //    ayırt etmez, böylece İngilizce ad ile varsayılan metin karışmaz.)
    //
    // <ikon>: paket içi .png yolu ya da yerleşik ikon adı (ör. Play, Star).
    // İngilizce ad, tırnaklı ikinci değer olarak verilirse kullanılır; işlem adı tırnaksızdır.
    namespace UiPoints {
        inline constexpr const char* MENU = "MENU";
        inline constexpr const char* BOTTOM_BAR = "ALT_BAR";
        inline constexpr const char* PANEL = "PANEL";
        inline constexpr const char* BETWEEN_PAGES = "SAYFA_ARASI";
        inline constexpr const char* EXPORT = "DISA_AKTAR";
    }

    enum class UiPoint { MENU, BOTTOM_BAR, PANEL, BETWEEN_PAGES, EXPORT };

    enum class MenuSlot { FILE, EDIT, LAYERS, FILTERS, TOOLS };

    enum class ControlKind { SLIDER, TOGGLE, TEXT, BUTTON };

    struct PanelControl {
        ControlKind kind = ControlKind::BUTTON;
        std::string key;                // eklenti ayarındaki anahtar (yerel kimlik biçiminde)
        std::string nameTr;
        std::string nameEn;
        double defaultNumber = 0.0;     // KAYDIRICI / ANAHTAR
        double minimum = 0.0;
        double maximum = 1.0;
        std::string format = "%.2f";
        std::string defaultText;        // METIN
        std::string procedure;          // değişince / tıklanınca (DUGME'de zorunlu)

        [[nodiscard]] const std::string& displayName(bool english = Kcore::Locale::english()) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }
    };

    struct UiItem {
        std::string pluginId;
        UiPoint point = UiPoint::MENU;
        std::string id;                 // <eklenti kimliği>/<yerel kimlik>
        std::string nameTr;             // ad / ipucu / panel başlığı
        std::string nameEn;
        std::string procedure;          // PANEL'de boş (denetimlerin kendi işlemleri var)
        MenuSlot menu = MenuSlot::TOOLS;
        std::string iconFile;           // paket içi ikonun mutlak yolu (UTF-8); boşsa iconName
        std::string iconName;           // yerleşik ikon adı
        std::string extension;          // DISA_AKTAR: nokta olmadan, küçük harf (ör. "gif")
        std::vector<PanelControl> controls;

        [[nodiscard]] const std::string& displayName(bool english = Kcore::Locale::english()) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }
    };

    class UiContributionRegistry {
    public:
        // MENU, ALT_BAR, PANEL, SAYFA_ARASI, DISA_AKTAR işleyicilerini kaydeder (PluginRegistry ilk kullanımda çağırır).
        static void install();

        [[nodiscard]] static std::vector<UiItem> all();
        [[nodiscard]] static std::vector<UiItem> ofPoint(UiPoint point);

        // İşlem adı biçimi: ASCII harf ya da _ ile başlar, harf / rakam / _ ile sürer (ör. sayfaNumarala).
        [[nodiscard]] static bool isValidProcedureName(const std::string& name);
    };

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_UICONTRIBUTIONREGISTRY_H
