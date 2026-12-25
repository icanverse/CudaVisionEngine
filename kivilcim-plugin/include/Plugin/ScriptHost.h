#ifndef KIVILCIM_PLUGIN_PLUGIN_SCRIPTHOST_H
#define KIVILCIM_PLUGIN_PLUGIN_SCRIPTHOST_H

#include "Script/Interpreter.h"

#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace Kplugin {

    // Açık belgenin betiklere görünen hali. Arayüz her kare üretir (ana iş parçacığı).
    struct DocumentSnapshot {
        bool open = false;
        int documentId = -1;                                // belge değişince "acildi" olayı
        std::vector<std::pair<int, std::string>> pages;     // (sayfa kimliği, ad), sırayla
        int activePageId = -1;
        bool showing = false;                               // tam ekran gösterim ("gosterimBasladi" / "gosterimBitti")
        std::map<int, std::string> transitions;             // sayfa kimliği → giriş geçişi (yalnızca geçişi olanlar)

        bool operator==(const DocumentSnapshot&) const = default;
    };

    // Betiğin istediği belge değişikliği; ana iş parçacığında, kare başında uygulanır.
    struct DocumentChange {
        enum class Kind { ADD_PAGE, GO_TO, MOVE_PAGE, RENAME_PAGE, EXPORT, NOTIFY, PICK_OPEN, PICK_SAVE,
                          SHOW_START, SHOW_STOP, MUSIC, PAGE_SOUND, AUTO_ADVANCE, SLIDE_SIZE, TRANSITION };
        Kind kind = Kind::NOTIFY;
        std::string pluginId;
        std::string pluginName;   // bildirimlerde
        int pageId = -1;          // MOVE_PAGE / RENAME_PAGE / PAGE_SOUND / TRANSITION
        int number = 0;           // GO_TO / MOVE_PAGE / SHOW_START: 1'den başlayan sayfa numarası; SLIDE_SIZE: genişlik
        int second = 0;           // SLIDE_SIZE: yükseklik
        double value = 0.0;       // MUSIC / PAGE_SOUND: düzey; AUTO_ADVANCE: sn; TRANSITION: sn (<= 0: geçişinki)
        std::string text;         // ADD_PAGE: görsel (boş: boş sayfa); RENAME: ad; EXPORT: yol; NOTIFY: ileti;
                                  // PICK_*: başlık; MUSIC / PAGE_SOUND: dosya, TRANSITION: kimlik (boş: kaldır)
        std::string extra;        // EXPORT: biçim; PICK_*: uzantılar ("png,jpg"); TRANSITION: yön (boş: korunur)
    };

    struct ChangeResult {
        bool ok = true;
        std::string error;
        int pageId = -1;          // ADD_PAGE: yeni sayfa
        std::string text;         // PICK_*: seçilen yol (iptal: boş)
    };

    struct HostCallbacks {
        std::function<DocumentSnapshot()> snapshot;                       // ana iş parçacığında çağrılır
        std::function<ChangeResult(const DocumentChange&)> apply;         // ana iş parçacığında çağrılır
    };

    // Betik eklentilerinin iletisi: yaz(...) (LOG), çalışma hatası / zaman aşımı (ERROR).
    struct ScriptMessage {
        enum class Kind { LOG, ERROR };
        Kind kind = Kind::LOG;
        std::string pluginId;
        std::string pluginName;
        std::string text;
    };

    // Betik kademesindeki eklentileri çalıştırır (Faz 3c).
    //  - Her eklentinin kendi iş parçacığı ve sıralı görev kuyruğu vardır; uygulama donmaz.
    //  - Belge okumaları anlık görüntüden; değişiklikler kuyrukla ana iş parçacığına geçer ve betik sonucunu
    //    bekler (bekleme süresi zaman aşımına sayılmaz).
    //  - Bir çağrı 5 sn'yi aşarsa durdurulur ve hata iletisi verilir; eklenti çalışmaya devam eder.
    //  - Dosya: göreli yol paket klasörüne çözülür (yalnızca okuma); başka dosyalar yalnızca kullanıcının dosya
    //    penceresinde seçtikleri (ve çağrıyla verilen yollar, ör. dışa aktarma hedefi). Ağ yok.
    //  - Bir eklentinin kendi yaptığı değişiklik kendisine olay olarak dönmez (döngü olmaz).
    // Tüm genel işlevler ana iş parçacığından çağrılır.
    class ScriptHost {
    public:
        // Etkin betik eklentilerini yükler (her biri kendi iş parçacığında; yükleme hatası eklentiyi FAILED yapar).
        static void start(HostCallbacks callbacks);
        static void stop();
        [[nodiscard]] static bool running();

        // Her kare: bekleyen değişiklikleri uygular, anlık görüntüyü yeniler, olayları dağıtır, süreyi denetler.
        static void update();

        // Belge kaydedildi ("kaydedildi" olayı).
        static void documentSaved();

        // Arayüz öğesinden işlem çağrısı (kuyruğa girer). allowedPaths: bu çağrı için izin verilen dosyalar
        // (ör. dışa aktarma hedefi). Eklenti yüklü değilse false.
        static bool call(const std::string& pluginId, const std::string& procedure, std::vector<Kscript::ScriptArgument> arguments,
                         std::vector<std::string> allowedPaths = {});
        [[nodiscard]] static bool isLoaded(const std::string& pluginId);

        // Eklenti ayarları (eklenti başına dosya: <kullanıcı klasörü>/eklenti_ayarlari/<kimlik>.kvlcm). Panel
        // denetimlerinin varsayılanları ilk okumada gelir. fromUser: arayüzden değişti ("ayarDegisti" olayı).
        static bool readSetting(const std::string& pluginId, const std::string& key, double& number, std::string& text, bool& isText);
        static void writeSetting(const std::string& pluginId, const std::string& key, double number, const std::string& text,
                                 bool isText, bool fromUser);

        [[nodiscard]] static std::vector<ScriptMessage> takeMessages();

        // Testler: kuyruklar boş ve çalışan çağrı yok.
        [[nodiscard]] static bool idle();
        static void setTimeoutSeconds(double seconds);
    };

} // namespace Kplugin

#endif // KIVILCIM_PLUGIN_PLUGIN_SCRIPTHOST_H
