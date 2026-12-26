#ifndef KIVILCIM_UI_PERSISTENCE_RECOVERYSTORE_H
#define KIVILCIM_UI_PERSISTENCE_RECOVERYSTORE_H

#include "Data/PageData.h"
#include "Data/ProjectData.h"
#include "Persistence/ProjectStore.h"

#include <condition_variable>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace Kui {

    // Otomatik kaydın kurtarma kopyaları.
    //
    // Projenin kaydına dokunulmaz: kaydedilmemiş değişikliği olan sayfalar %APPDATA%/Sirca/kurtarma altına,
    // proje klasörüyle aynı düzende yazılır (ProjectStore). İki yuva (a, b) sırayla kullanılır; yeni kopya
    // tamamlanıp işaret dosyası (kurtarma.kvlcm) yazılınca eskisi silinir, böylece yazarken çökme önceki
    // kopyayı bozmaz. Proje kaydedilince ya da kapanınca kopya silinir; açılışta bulunan kopya, program
    // beklenmedik biçimde kapandı demektir.
    //
    // Yazma ve silme arka planda, istek sırasıyla yapılır.
    class RecoveryStore {
    public:
        struct Page {
            int id = 0;
            Kdata::ProjectData project{0, ""};              // sayfanın görseli, boyutu, rengi
            std::shared_ptr<const PageSnapshot> content;    // boşsa yalnızca önizleme yazılır
            std::vector<unsigned char> preview;             // boş olabilir
            int previewWidth = 0;
            int previewHeight = 0;
        };
        struct Copy {
            Kdata::ProjectData project{0, ""};
            Kdata::PagesData pages;
            std::vector<Page> contents;     // yalnızca kayıttan farklı sayfalar
        };
        struct Entry {
            Kdata::ProjectData project{0, ""};      // asıl proje (kvlcmDir asıl konum)
            Kdata::ProjectData stored{0, ""};       // aynı kimlik, kvlcmDir kopyanın bulunduğu yuva
            long long savedAt = 0;                  // kopyanın zamanı (Unix, saniye)
            long long projectSavedAt = 0;           // asıl projenin son kaydı (0: hiç kaydedilmemiş)
        };

        RecoveryStore() = default;
        ~RecoveryStore();
        RecoveryStore(const RecoveryStore&) = delete;
        RecoveryStore& operator=(const RecoveryStore&) = delete;

        // Açılışta: beklenmedik kapanıştan kalan kopyalar, yeniden eskiye. Yarım kalmış ya da asıl projesi
        // sonradan kaydedilmiş kopyalar silinir; başka bir açık Sırça'nın kopyalarına dokunulmaz.
        [[nodiscard]] static std::vector<Entry> scan();

        void write(Copy copy);
        void discard(int projectId);
        // Sıradaki işler bitene kadar bekler.
        void finish();
        [[nodiscard]] bool isBusy();
        // Son yazma başarısızsa bir kez true.
        bool takeFailure();

        [[nodiscard]] static std::filesystem::path root();

    private:
        struct Job {
            int projectId = 0;
            std::unique_ptr<Copy> copy;     // boşsa silme
        };

        void enqueue(Job job);
        void run();
        [[nodiscard]] bool writeCopy(const Copy& copy);
        [[nodiscard]] bool isCancelled();

        std::mutex mutex;
        std::condition_variable wake;
        std::condition_variable idle;
        std::deque<Job> jobs;
        std::thread worker;
        int writingProject = -1;    // yazılmakta olan proje
        bool cancelWriting = false;
        bool working = false;
        bool stopping = false;
        bool failed = false;
    };

} // namespace Kui

#endif // KIVILCIM_UI_PERSISTENCE_RECOVERYSTORE_H
