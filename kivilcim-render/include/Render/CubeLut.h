#ifndef KIVILCIM_RENDER_RENDER_CUBELUT_H
#define KIVILCIM_RENDER_RENDER_CUBELUT_H

#include "Platform/Locale.h"
#include "Render/AdjustmentRegistry.h"

#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Krender {

    // 3B renk tablosu (.cube). Değerler kırmızı en hızlı değişecek sırada RGB üçlüleridir.
    // LUT_1D_SIZE dosyaları okunurken 3B tabloya çevrilir.
    struct CubeLut {
        static constexpr int MAX_SIZE = 129;
        static constexpr int DEFAULT_SIZE = 33;

        std::string title;
        int size = 0;
        float domainMin[3] = {0.0f, 0.0f, 0.0f};
        float domainMax[3] = {1.0f, 1.0f, 1.0f};
        std::vector<float> values;                    // size³ × 3

        static bool parse(const std::string& text, CubeLut& out, std::string& error);
        static bool load(const std::filesystem::path& file, CubeLut& out, std::string& error);
        // Var olan dosyanın üstüne yazar (çağıran kullanıcıya sormuş olmalı).
        [[nodiscard]] bool save(const std::filesystem::path& file, std::string& error) const;

        // Kafes görüntüsü: genişlik size², yükseklik size; piksel (r + g·size, b). Değeri kendi rengidir.
        static std::vector<float> latticeImage(int size);
        // Kafes görüntüsünün işlenmiş hali → tablo.
        static bool fromLattice(const std::vector<float>& rgb, int width, int height, CubeLut& out, std::string& error);
    };

    // LUT parametresinin değeri bir başvurudur:
    //   "<eklenti>/<kimlik>"  içerik paketindeki LUT (ICERIK lut)
    //   "kullanici/<dosya>"   kullanıcının LUT klasöründeki dosya
    //   diğerleri             dosya yolu (UTF-8)
    struct LutItem {
        std::string reference;
        std::string nameTr;
        std::string nameEn;
        std::string pluginId;                         // kullanıcının dosyasında boş
        std::filesystem::path file;
        [[nodiscard]] const std::string& displayName(bool english = Kcore::Locale::english()) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }
    };

    class LutLibrary {
    public:
        // Kullanıcının LUT klasörü: Belgeler/KivilcimProjects/LUTlar (ilk içe aktarmada oluşturulur).
        [[nodiscard]] static std::filesystem::path userFolder();

        // Paketlerin LUT'ları, ardından kullanıcınınkiler (ada göre).
        [[nodiscard]] static std::vector<LutItem> list();
        [[nodiscard]] static std::filesystem::path resolve(const std::string& reference);
        [[nodiscard]] static std::string displayName(const std::string& reference);
        // Başvuru paket ya da kullanıcı kitaplığını mı gösteriyor (dosya yolu değil).
        [[nodiscard]] static bool isLibraryReference(const std::string& reference);

        // Tablo; önbelleklidir, dosya değişirse yeniden okunur. Hata: nullptr + ileti.
        static std::shared_ptr<const CubeLut> load(const std::string& reference, std::string& error);

        // Dosyayı denetleyip kullanıcının klasörüne kopyalar; başvurusunu döndürür (hata: boş + ileti).
        // Aynı içerik zaten oradaysa kopyalamaz; aynı adlı başka dosyanın üstüne yazmaz.
        static std::string import(const std::filesystem::path& file, std::string& error);
    };

    // Ayar zincirini tek tabloya çevirir. Yalnızca piksel piksel çalışan (NOKTASAL) ayarlar girer;
    // giremeyenlerin adları skipped'e yazılır.
    bool bakeLut(const std::vector<std::pair<std::string, AdjustmentValues>>& chain, int size, CubeLut& out,
                 std::vector<std::string>& skipped, std::string& error);

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_CUBELUT_H
