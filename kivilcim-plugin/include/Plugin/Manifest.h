#ifndef KIVILCIM_PLUGIN_PLUGIN_MANIFEST_H
#define KIVILCIM_PLUGIN_PLUGIN_MANIFEST_H

#include "Platform/Locale.h"
#include "Plugin/KvlcmText.h"

#include <compare>
#include <string>
#include <string_view>
#include <vector>

namespace Kplugin {

    // Motorun eklentilere sunduğu API'nin sürümü. Sözleşme (manifest alanları, katkı biçimleri,
    // çekirdek imzası) geriye uyumsuz değişince ya da eski sürümlerin
    // tanımadığı bir satır gelince artar: eski sürüm eklentiyi "hatalı" değil "yeni sürüm gerekli" gösterir. Manifestteki MOTOR_API bu aralıkta olmalı.
    constexpr int ENGINE_API_VERSION = 2;      // 2: OZELLIK birlestirme (Sırça 1.2)
    constexpr int MIN_ENGINE_API_VERSION = 1;

    // Paket klasöründeki manifest dosyasının adı.
    inline constexpr const char* MANIFEST_FILE = "eklenti.kvlcm-eklenti";

    // Eklentinin ne kadar yetkiyle çalıştığı.
    enum class Tier {
        CONTENT,   // icerik   (A): kod çalıştırmaz; ön ayar, LUT, betik, materyal, fırça ucu
        KERNEL,    // cekirdek (B): CUDA kaynağı, ilk kullanımda NVRTC ile derlenir, yalnızca verilen tamponda çalışır
        SCRIPT,    // betik: Kıvılcım betiği çalıştırır (yalnızca betik dilinde); açık belge, kendi paketi, kullanıcının
                   // seçtiği dosyalar; ağ yok. Arayüz katkıları (MENU, PANEL, ...) betikteki işlemleri çağırır.
        NATIVE     // yerel    (C): DLL, tam yetki (Faz 4; yerleşik özellikler de bu kademededir)
    };

    const char* tierKeyword(Tier tier);
    const char* tierName(Tier tier, bool english = Kcore::Locale::english());

    struct Version {
        int major = 0;
        int minor = 0;
        int patch = 0;

        // "1", "1.2" ya da "1.2.3".
        static bool parse(const std::string& text, Version& out);
        [[nodiscard]] std::string text() const;
        auto operator<=>(const Version&) const = default;
    };

    // Betik kademesindeki ana betik dosyasının uzantısı.
    inline constexpr const char* SCRIPT_EXTENSION = ".kvlcm-betik";

    // Manifestteki bir katkı: başlık satırı (AYAR kimlik "Ad" "Name") ve blok gövdesi (AYAR ... SON).
    struct Contribution {
        std::string point;                     // genişletme noktası: AYAR, ICERIK, ...
        std::vector<std::string> arguments;    // başlık satırının kalan sözcükleri
        std::vector<KvlcmLine> body;           // blok katkılarında SON'a kadarki satırlar
        int line = 0;
    };

    // Eklenti manifesti (.kvlcm-eklenti):
    //
    //   KVLCM_EKLENTI 1
    //   KIMLIK com.ornek.film               # ters alan adı, küçük harf: [a-z0-9_] ve '.'
    //   AD "Film efektleri" "Film effects"  # Türkçe, İngilizce (İngilizce isteğe bağlı)
    //   ACIKLAMA "..." "..."
    //   SURUM 1.0.0
    //   MOTOR_API 1
    //   KADEME cekirdek                     # icerik | cekirdek | betik | yerel
    //   LISANS Apache-2.0                   # isteğe bağlı SPDX kimliği
    //   BETIK betik/ana.kvlcm-betik         # betik kademesinde gerekli: ana betik
    //   ARKA_UC cuda                        # cekirdek kademesinde gerekli
    //   YAYINCI "Örnek Yayıncı"
    //   OZET <sha256>                       # isteğe bağlı paket özeti (manifest hariç tüm dosyalar)
    //   IMZA <imza>                         # mağaza paketleri için; henüz doğrulanmıyor
    //   IKON ikon.png                       # isteğe bağlı; beyaz, şeffaf arka planlı (tema rengiyle boyanır)
    //
    //   AYAR film_greni "Film greni" "Film grain"
    //     KAYNAK kernels/film.cu
    //     GIRIS filmGreni
    //     PARAMETRE miktar "Miktar" "Amount" 0 0 1 "%.2f"
    //   SON
    //   ICERIK on_ayar sicak icerik/sicak.kvlcm-onayar "Sıcak" "Warm"
    //   OZELLIK sunum                       # uygulamada hazır duran bir özelliği açar (FeatureRegistry)
    struct Manifest {
        int formatVersion = 0;
        std::string id;
        std::string nameTr;
        std::string nameEn;
        std::string descriptionTr;
        std::string descriptionEn;
        Version version;
        int engineApi = 0;
        Tier tier = Tier::CONTENT;
        std::string backend;
        std::string publisher;
        std::string digest;
        std::string signature;
        std::string icon;                      // paket içi göreli yol; boş: kademeye göre varsayılan ikon
        std::string license;                   // SPDX kimliği (ör. Apache-2.0); boş: belirtilmemiş
        std::string script;                    // betik kademesi: paket içi ana betik yolu
        std::vector<Contribution> contributions;

        [[nodiscard]] const std::string& description(bool english = Kcore::Locale::english()) const {
            return english && !descriptionEn.empty() ? descriptionEn : descriptionTr;
        }
        [[nodiscard]] const std::string& displayName(bool english = Kcore::Locale::english()) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }

        // Ayrıştırır ve alanları doğrular (zorunlu alanlar, kimlik biçimi, sürüm). Hata: false + Türkçe ileti.
        static bool parse(std::string_view text, Manifest& out, std::string& error);
    };

    // Kimlik biçimi: küçük harf/rakam/alt çizgi parçaları, nokta ile ayrılmış, en az iki parça.
    bool isValidPluginId(const std::string& id);
    // Katkının yerel kimliği: [a-z0-9_]+ (ör. "film_greni").
    bool isValidLocalId(const std::string& id);
    // Paket içi göreli yol: mutlak değil, ".." yok, boş değil.
    bool isSafeRelativePath(const std::string& path);

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_MANIFEST_H
