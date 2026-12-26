#ifndef KIVILCIM_UI_PERSISTENCE_LIBRARYLOADER_H
#define KIVILCIM_UI_PERSISTENCE_LIBRARYLOADER_H

#include "Data/ProjectData.h"

#include <atomic>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace Kui {

    // Kütüphane kartlarının küçük resmini ve sayfa özetini arka planda okur; açılış projeleri beklemez.
    // Doku oluşturma (OpenGL) çağıranın işidir: sonuçlar ana iş parçacığında takeResults ile alınır.
    class LibraryLoader {
    public:
        static constexpr int WIDTH = 256;      // kart küçük resmi (RightPanel ile aynı)
        static constexpr int HEIGHT = 144;

        struct Result {
            int projectId = 0;
            std::vector<unsigned char> pixels;   // RGBA; boş: görsel yok ya da okunamadı
            int originalWidth = 0;
            int originalHeight = 0;
            bool presentation = false;
            int pageCount = 1;
        };

        LibraryLoader() = default;
        ~LibraryLoader() { stop(); }
        LibraryLoader(const LibraryLoader&) = delete;
        LibraryLoader& operator=(const LibraryLoader&) = delete;

        // Projeler verilen sırayla okunur.
        void start(std::vector<Kdata::ProjectData> projects);
        void stop();
        std::vector<Result> takeResults(std::size_t limit);

        // Tek projeyi çağıran iş parçacığında okur.
        static Result read(const Kdata::ProjectData& project);

    private:
        std::thread worker;
        std::atomic<bool> stopping{false};
        std::mutex mutex;
        std::deque<Result> results;
    };

} // namespace Kui

#endif // KIVILCIM_UI_PERSISTENCE_LIBRARYLOADER_H
