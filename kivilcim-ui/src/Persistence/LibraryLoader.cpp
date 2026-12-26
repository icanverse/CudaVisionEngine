#include "Persistence/LibraryLoader.h"

#include "Persistence/ProjectStore.h"
#include "Persistence/ThumbnailCache.h"
#include "TextureUtility/TextureUtility.h"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <utility>

namespace Kui {

LibraryLoader::Result LibraryLoader::read(const Kdata::ProjectData& project) {
    Result result;
    result.projectId = project.id;
    try {
        // Sayfa özeti sayfalar.kvlcm'den (kütüphane dosyası bunu taşımaz).
        Kdata::PagesData pages;
        ProjectStore::loadPages(project, pages);
        result.presentation = pages.presentation;
        result.pageCount = pages.count();

        // Önce disk önbelleği: orijinal görsel yalnızca önbellek yoksa çözülür.
        if (project.imagePath.empty() ||
            ThumbnailCache::load(project.imagePath, WIDTH, HEIGHT, result.pixels, result.originalWidth, result.originalHeight)) {
            return result;
        }
        if (unsigned char* pixels = TextureUtility::loadResizedPixels(project.imagePath, WIDTH, HEIGHT,
                                                                      result.originalWidth, result.originalHeight)) {
            result.pixels.assign(pixels, pixels + static_cast<std::size_t>(WIDTH) * HEIGHT * 4);
            std::free(pixels);
            ThumbnailCache::store(project.imagePath, WIDTH, HEIGHT, result.pixels.data(),
                                  result.originalWidth, result.originalHeight);
        }
    } catch (const std::exception& error) {
        std::cout << "[Kivilcim UI] Kart okunamadi (" << project.id << "): " << error.what() << std::endl;
    }
    return result;
}

void LibraryLoader::start(std::vector<Kdata::ProjectData> projects) {
    stop();
    if (projects.empty()) return;
    stopping = false;
    worker = std::thread([this, projects = std::move(projects)]() {
        for (const Kdata::ProjectData& project : projects) {
            if (stopping) return;
            Result result = read(project);
            std::lock_guard lock(mutex);
            results.push_back(std::move(result));
        }
    });
}

void LibraryLoader::stop() {
    stopping = true;
    if (worker.joinable()) worker.join();
    results.clear();
}

std::vector<LibraryLoader::Result> LibraryLoader::takeResults(std::size_t limit) {
    std::vector<Result> taken;
    std::lock_guard lock(mutex);
    while (!results.empty() && taken.size() < limit) {
        taken.push_back(std::move(results.front()));
        results.pop_front();
    }
    return taken;
}

} // namespace Kui
