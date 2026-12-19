#ifndef KIVILCIM_UTILITY_TEXT_FONTCATALOG_H
#define KIVILCIM_UTILITY_TEXT_FONTCATALOG_H

#include <filesystem>
#include <string>
#include <vector>

namespace Kutil {

    // Bir font dosyasındaki yüz (.ttc koleksiyonlarında index > 0 olabilir).
    struct FontFace {
        std::filesystem::path path;     // boşsa bu yüz yok
        int collectionIndex = 0;

        [[nodiscard]] bool exists() const { return !path.empty(); }
    };

    // Bir font ailesi ve dört biçim yüzü. Eksik yüzler rasterleştiricide üretilir
    // (italik eğme, kalın kalınlaştırma).
    struct FontFamily {
        std::string name;               // UTF-8
        FontFace regular;
        FontFace bold;
        FontFace italic;
        FontFace boldItalic;
    };

    // Kullanılabilir fontlar: başta gömülü Inter, ardından sistem fontları
    // (Windows: %WINDIR%\Fonts ve kullanıcı fontları; diğer: /usr/share/fonts vb.).
    // Tarama ilk çağrıda yapılır; dosyaların yalnızca tablo dizini ile 'name',
    // 'OS/2' ve 'head' tabloları okunur, aileler ada göre gruplanır.
    class FontCatalog {
    public:
        static constexpr const char* DEFAULT_FAMILY = "Inter";

        // Gömülü Inter "lib-assets/font/Inter/static/" altında, bu köke göredir
        // (varsayılan: çalışma dizini). İlk families() çağrısından önce verilmelidir.
        static void setAssetRoot(const std::filesystem::path& root);

        static const std::vector<FontFamily>& families();

        // Ada göre aile; boş ad veya bulunamazsa varsayılan (Inter).
        static const FontFamily& find(const std::string& name);

        // Görünen ad: boş → "Inter".
        static const char* displayName(const std::string& name);
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_TEXT_FONTCATALOG_H
