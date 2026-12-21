#ifndef KIVILCIM_PLUGIN_PLUGIN_KVLCMTEXT_H
#define KIVILCIM_PLUGIN_PLUGIN_KVLCMTEXT_H

#include <string>
#include <string_view>
#include <vector>

namespace Kplugin {

    // Satır tabanlı .kvlcm metninin bir satırı: boşlukla ayrılmış sözcükler.
    struct KvlcmLine {
        int number = 0;                     // 1'den başlar (hata iletileri için)
        std::vector<std::string> tokens;
    };

    // .kvlcm satır okuyucu (manifest, ön ayar ve ileride diğer .kvlcm dosyaları):
    //   - Her satır boşlukla ayrılmış sözcüklerdir; ilk sözcük komut kelimesidir (Türkçe karaktersiz).
    //   - "Çift tırnak" içi tek sözcüktür; içinde \" ve \\ kaçışları geçerlidir.
    //   - Tırnak dışındaki # satır sonuna kadar yorumdur. Boş satırlar atlanır.
    //   - Baştaki UTF-8 BOM yok sayılır.
    // Kapanmamış tırnakta false + Türkçe ileti.
    bool parseKvlcmLines(std::string_view text, std::vector<KvlcmLine>& out, std::string& error);

    // Sözcüğü gerekiyorsa tırnaklayıp kaçışlar (yazarken).
    std::string quoteKvlcm(std::string_view word);

    // "anahtar=değer" sözcüğünü ayırır; '=' yoksa false.
    bool splitKeyValue(const std::string& token, std::string& key, std::string& value);

    // Ondalık sayı (yerel ayardan bağımsız, '.' ayraç). Geçersizse false.
    bool parseNumber(const std::string& text, float& value);
    bool parseInteger(const std::string& text, int& value);

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_KVLCMTEXT_H
