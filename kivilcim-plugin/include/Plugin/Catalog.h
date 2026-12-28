#ifndef KIVILCIM_PLUGIN_PLUGIN_CATALOG_H
#define KIVILCIM_PLUGIN_PLUGIN_CATALOG_H

#include "Platform/Locale.h"
#include "Plugin/Download.h"
#include "Plugin/Manifest.h"
#include "Plugin/PluginInstaller.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace Kplugin {

    // Eklenti kataloğu (katalog.kvlcm): Keşfet sekmesinin listesi. Eklenti deposunun GitHub
    // Releases sayfasında, paket zip'lerinin yanında yayımlanır.
    //
    //   KVLCM_KATALOG 1
    //   EKLENTI com.ornek.betik
    //     AD "Bölüm yardımcısı" "Section helper"
    //     ACIKLAMA "Türkçe" "English"
    //     SURUM 1.0.0
    //     MOTOR_API 1
    //     KADEME betik
    //     YAYINCI "Kıvılcım"
    //     LISANS Apache-2.0
    //     ARSIV com.ornek.betik-1.0.0.zip     # göreli: katalogun bulunduğu yere göre; ya da https://...
    //     BOYUT 4096                          # zip'in bayt boyutu
    //     ARSIV_OZET <sha256>                 # zip dosyasının SHA-256'sı (indirme doğrulaması)
    //     OZET <sha256>                       # paket özeti (computePackageDigest; açılan paket doğrulaması)
    //   SON
    struct CatalogEntry {
        std::string id;
        std::string nameTr;
        std::string nameEn;
        std::string descriptionTr;
        std::string descriptionEn;
        Version version;
        int engineApi = 0;
        Tier tier = Tier::CONTENT;
        std::string publisher;
        std::string license;
        std::string archive;
        std::uint64_t size = 0;
        std::string archiveDigest;
        std::string packageDigest;

        [[nodiscard]] const std::string& description(bool english = Kcore::Locale::english()) const {
            return english && !descriptionEn.empty() ? descriptionEn : descriptionTr;
        }
        [[nodiscard]] const std::string& displayName(bool english = Kcore::Locale::english()) const {
            if (english && !nameEn.empty()) return nameEn;
            return nameTr.empty() ? id : nameTr;
        }
    };

    struct Catalog {
        std::vector<CatalogEntry> entries;

        // Bilinmeyen alanlar yok sayılır (ileriki sürümler yeni alan ekleyebilsin); eksik zorunlu
        // alanlı ya da geçersiz kimlikli kayıt atlanır ve skipped'e yazılır.
        static bool parse(std::string_view text, Catalog& out, std::string& error,
                          std::vector<std::string>* skipped = nullptr);
        [[nodiscard]] std::string serialize() const;
        [[nodiscard]] const CatalogEntry* find(const std::string& id) const;
    };

    // Varsayılan katalog adresi: eklenti deposunun son sürümündeki katalog.kvlcm.
    // KIVILCIM_KATALOG ortam değişkeni bunu değiştirir (adres ya da yerel dosya yolu; deneme için).
    std::string catalogSource();
    // Kaydın arşiv adresi: mutlaksa olduğu gibi, göreliyse katalogun klasörüne / adresine göre.
    std::string resolveArchive(const std::string& catalogSource, const std::string& archive);

    // Kaynak bir https adresi mi (değilse yerel dosya yolu sayılır).
    bool isRemoteSource(const std::string& source);

    // Katalogu indirir (ya da yerel dosyadan okur) ve ayrıştırır. Ağa yalnızca bu çağrı çıkar.
    bool fetchCatalog(const std::string& source, Catalog& out, std::string& error,
                      std::vector<std::string>* skipped = nullptr);

    // Kaydın zip'ini indirir, zip özetini (ARSIV_OZET) denetler, PluginInstaller::inspect ile açar,
    // sonra kimliğin, sürümün ve paket özetinin (OZET) katalogla tuttuğunu denetler. Başarılı
    // önizleme PluginInstaller::install ile kurulur. İndirilen zip her durumda silinir.
    PackagePreview fetchPackage(const std::string& catalogSource, const CatalogEntry& entry,
                                DownloadProgress* progress);

    // Klasörü deterministik bir zip'e yazar (sıkıştırmasız; sabit tarih; dosyalar UTF-8 göreli
    // yollarıyla sıralı, kökte rootName/ klasörü). Aynı içerik her seferinde aynı baytları üretir.
    bool writeZip(const std::filesystem::path& folder, const std::string& rootName,
                  const std::filesystem::path& target, std::string& error);

    // Dosyanın SHA-256'sı (küçük harf onaltılık).
    bool fileDigest(const std::filesystem::path& file, std::string& hex, std::string& error);

    // pluginsFolder altındaki her eklenti klasörünü doğrular, <kimlik>-<sürüm>.zip olarak
    // outputFolder'a yazar ve katalog.kvlcm üretir. Manifestinde OZET olmayan ya da özeti tutmayan
    // paket reddedilir (katalogdaki her paket doğrulanabilsin). report: satır satır özet.
    bool buildCatalog(const std::filesystem::path& pluginsFolder, const std::filesystem::path& outputFolder,
                      std::string& report, std::string& error);

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_CATALOG_H
