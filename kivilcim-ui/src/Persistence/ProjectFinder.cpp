#include "Persistence/ProjectFinder.h"
#include "Platform/Locale.h"

#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"
#include "Persistence/ProjectStore.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>

using Kcore::tr;

namespace Kui {

namespace {

constexpr const char* FOLDER_PREFIX = "kivilcim_";

// "kivilcim_12" → 12. Yedek kopyalar ("kivilcim_12_yedek_...") ve başka adlar: 0.
int projectNumber(const std::string& folderName) {
    const std::string prefix = FOLDER_PREFIX;
    if (folderName.rfind(prefix, 0) != 0) return 0;
    const std::string digits = folderName.substr(prefix.size());
    if (digits.empty() || digits.size() > 9 || digits.front() == '0' ||
        !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        return 0;
    }
    return std::stoi(digits);
}

bool sameFolder(const std::filesystem::path& a, const std::filesystem::path& b) {
    std::error_code error;
    return a == b || (std::filesystem::equivalent(a, b, error) && !error);
}

long long savedSeconds(const std::filesystem::path& folder) {
    for (const char* name : {"sayfalar.kvlcm", "proje.kvlcm"}) {
        std::error_code error;
        const auto time = std::filesystem::last_write_time(folder / name, error);
        if (error) continue;
        const auto age = std::filesystem::file_time_type::clock::now() - time;
        return static_cast<long long>(std::time(nullptr)) - std::chrono::duration_cast<std::chrono::seconds>(age).count();
    }
    return 0;
}

// proje.kvlcm başındaki tuval bilgisi (sayfa listesi olmayan eski kayıtlarda boyut yalnızca burada).
void readCanvas(const std::filesystem::path& folder, Kdata::ProjectData& project) {
    std::ifstream file(folder / "proje.kvlcm", std::ios::binary);
    std::string line;
    for (int i = 0; i < 32 && std::getline(file, line) && line.rfind("PROJECT_META_END", 0) != 0; ++i) {
        const auto value = [&line](const char* key, int& target, int low, int high) {
            const std::string prefix = key;
            if (line.rfind(prefix, 0) != 0) return;
            try {
                const int number = std::stoi(line.substr(prefix.size()));
                if (number >= low && number <= high) target = number;
            } catch (const std::exception&) {
            }
        };
        value("CANVAS_W: ", project.projectWidth, 1, 1 << 20);
        value("CANVAS_H: ", project.projectHeight, 1, 1 << 20);
        value("CANVAS_RES: ", project.resolution, 1, 100000);
        value("BG_MODE: ", project.bgContentMode, 0, 3);
    }
}

FoundProject describe(const std::filesystem::path& base, const std::filesystem::path& folder, int number) {
    FoundProject found;
    Kdata::ProjectData& project = found.project;
    project.id = number;
    project.kvlcmDir = FileDialogs::toUtf8(base);
    readCanvas(folder, project);

    Kdata::PagesData pages;
    ProjectStore::loadPages(project, pages);
    // Projenin kendisi kimliği 0 olan sayfadır; silinmişse ilk sayfa.
    const auto main = std::find_if(pages.pages.begin(), pages.pages.end(), [](const Kdata::PageData& page) { return page.id == 0; });
    const Kdata::PageData& page = main != pages.pages.end() ? *main : pages.pages.front();
    project.imagePath = page.imagePath;
    if (page.width > 0 && page.height > 0) {
        project.projectWidth = page.width;
        project.projectHeight = page.height;
    }
    project.size = {project.projectWidth, project.projectHeight};
    project.orientation = project.projectWidth >= project.projectHeight ? 1 : 0;
    for (int c = 0; c < 3; ++c) project.bgColor[c] = page.bgColor[c];
    project.isPresentation = pages.presentation;
    project.pageCount = pages.count();
    found.previewFolder = ProjectStore::pageFolder(project, pages.pages[pages.activeIndex].id);

    // Ad: künye; künyesi olmayan eski kayıtta görselin adı.
    const ProjectLabel label = ProjectStore::loadLabel(folder);
    project.name = label.name;
    found.dismissed = label.unlisted;
    if (project.name.empty()) project.name = FileDialogs::toUtf8(FileDialogs::fromUtf8(project.imagePath).stem());
    if (project.name.empty()) project.name = tr("İsimsiz proje ") + std::to_string(number);

    found.savedAt = savedSeconds(folder);
    project.createdAt = found.savedAt;
    project.lastOpenedAt = found.savedAt;
    return found;
}

} // namespace

std::vector<FoundProject> ProjectFinder::scan(const std::vector<Kdata::ProjectData>& listed) {
    std::vector<std::filesystem::path> bases = {FileDialogs::fromUtf8(AppPaths::defaultProjectsDirectory())};
    for (const Kdata::ProjectData& project : listed) {
        if (project.kvlcmDir.empty()) continue;
        const std::filesystem::path base = FileDialogs::fromUtf8(project.kvlcmDir);
        if (std::none_of(bases.begin(), bases.end(), [&base](const auto& known) { return sameFolder(known, base); })) bases.push_back(base);
    }

    std::vector<FoundProject> result;
    for (const std::filesystem::path& base : bases) {
        std::error_code error;
        for (std::filesystem::directory_iterator entry(base, error), end; !error && entry != end; entry.increment(error)) {
            const std::filesystem::path folder = entry->path();
            const int number = projectNumber(FileDialogs::toUtf8(folder.filename()));
            if (number == 0) continue;
            Kdata::ProjectData probe(number, "");
            probe.kvlcmDir = FileDialogs::toUtf8(base);
            if (!ProjectStore::exists(probe)) continue;
            const bool known = std::any_of(listed.begin(), listed.end(), [&](const Kdata::ProjectData& project) {
                return project.id == number && sameFolder(ProjectStore::projectFolder(project), folder);
            });
            if (known) continue;
            try {
                result.push_back(describe(base, folder, number));
            } catch (const std::exception& failure) {
                std::cerr << "[Kivilcim UI] Proje okunamadi: " << FileDialogs::toUtf8(folder) << ": " << failure.what() << "\n";
            }
        }
    }
    std::stable_sort(result.begin(), result.end(), [](const FoundProject& a, const FoundProject& b) { return a.savedAt > b.savedAt; });
    return result;
}

} // namespace Kui
