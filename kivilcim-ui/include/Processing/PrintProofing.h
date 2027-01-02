#ifndef KIVILCIM_UI_PROCESSING_PRINTPROOFING_H
#define KIVILCIM_UI_PROCESSING_PRINTPROOFING_H

#include "Data/EditorData.h"
#include "Render/PrintProfile.h"

#include <optional>
#include <string>
#include <vector>

namespace Kui {

    // Baskı profilini yükler ve önizleme tablosunu hazırlar (Görünüm › Baskı önizlemesi).
    class PrintProofing {
    public:
        // Renk farkı bunu aşan yer "basılamaz" sayılır (CIE76).
        static constexpr float GAMUT_LIMIT = 6.0f;

        // Profil henüz okunmadıysa okur (boş yol: sistemin profili). Kullanılabilir profil yoksa nullptr.
        const Krender::PrintProfile* load(const std::string& path, Kdata::PrintProofState& state);
        // Yeni profil dosyası. Okunamazsa false ve açıklama; eski profil kalır.
        bool choose(const std::string& path, Kdata::PrintProofState& state, std::string& error);

        // Önizleme değiştiyse true: getTable / getWarnAbove hatlara yeniden verilir. Her karede çağrılır.
        bool update(const std::string& path, Kdata::PrintProofState& state);
        [[nodiscard]] const std::vector<float>& getTable() const { return table; }      // boş: kapalı
        [[nodiscard]] float getWarnAbove() const { return warnAbove; }

        [[nodiscard]] static std::string systemProfile();

    private:
        std::optional<Krender::PrintProfile> profile;
        bool tried = false;
        unsigned revision = 0;          // profil değiştikçe artar
        std::vector<float> table;
        float warnAbove = 0.0f;
        unsigned shownRevision = 0;
        bool shownPaper = false;
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_PRINTPROOFING_H
