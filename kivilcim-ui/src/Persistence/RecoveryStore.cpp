#include "Persistence/RecoveryStore.h"

#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <system_error>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace Kui {

namespace {

constexpr const char* MARKER_FILE = "kurtarma.kvlcm";
constexpr const char* WRITING_FILE = "yaziliyor.kvlcm";     // yazım sürerken: hangi programın yazdığı
constexpr const char* PAGES_FILE = "sayfalar.kvlcm";
constexpr const char* HEADER = "KVLCM_KURTARMA 1";
constexpr const char* SLOTS[] = {"a", "b"};

// Çalışan programı tanıtır: kimlik numarası yeniden kullanılabildiği için başlangıç zamanıyla birlikte.
struct ProcessTag {
    unsigned long id = 0;
    unsigned long long startedAt = 0;
};

#ifdef _WIN32
unsigned long long startTime(HANDLE process) {
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(process, &created, &exited, &kernel, &user)) return 0;
    return (static_cast<unsigned long long>(created.dwHighDateTime) << 32) | created.dwLowDateTime;
}

ProcessTag currentProcess() { return {GetCurrentProcessId(), startTime(GetCurrentProcess())}; }

bool isRunning(const ProcessTag& tag) {
    if (tag.id == 0) return false;
    const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, tag.id);
    if (process == nullptr) return false;
    DWORD exitCode = 0;
    const bool running = GetExitCodeProcess(process, &exitCode) && exitCode == STILL_ACTIVE && startTime(process) == tag.startedAt;
    CloseHandle(process);
    return running;
}
#else
ProcessTag currentProcess() { return {}; }
bool isRunning(const ProcessTag&) { return false; }
#endif

// Projenin son kaydını tanıtan damga (sayfa listesi her kayıtta yazılır); kayıt yoksa 0.
long long saveStamp(const Kdata::ProjectData& project) {
    std::error_code error;
    const auto time = std::filesystem::last_write_time(ProjectStore::projectFolder(project) / PAGES_FILE, error);
    return error ? 0 : static_cast<long long>(time.time_since_epoch().count());
}

long long unixSeconds(long long stamp) {
    if (stamp == 0) return 0;
    const std::filesystem::file_time_type time{std::filesystem::file_time_type::duration(stamp)};
    const auto age = std::filesystem::file_time_type::clock::now() - time;
    return static_cast<long long>(std::time(nullptr)) - std::chrono::duration_cast<std::chrono::seconds>(age).count();
}

// "ANAHTAR değer" satırları; değer satır sonuna kadardır (adlarda boşluk olabilir).
std::map<std::string, std::string> readFields(const std::filesystem::path& path) {
    std::map<std::string, std::string> fields;
    std::ifstream file(path, std::ios::binary);
    std::string line;
    if (!file || !std::getline(file, line) || line != HEADER) return fields;
    while (std::getline(file, line)) {
        const std::size_t space = line.find(' ');
        if (space != std::string::npos) fields[line.substr(0, space)] = line.substr(space + 1);
    }
    return fields;
}

ProcessTag processOf(const std::map<std::string, std::string>& fields) {
    ProcessTag tag;
    if (const auto found = fields.find("SUREC"); found != fields.end()) std::istringstream(found->second) >> tag.id >> tag.startedAt;
    return tag;
}

std::string oneLine(std::string text) {
    std::replace_if(text.begin(), text.end(), [](char c) { return c == '\n' || c == '\r'; }, ' ');
    return text;
}

bool writeMarker(const std::filesystem::path& folder, const Kdata::ProjectData& project, long long stamp) {
    const ProcessTag process = currentProcess();
    std::ofstream file(folder / MARKER_FILE, std::ios::binary | std::ios::trunc);
    if (!file) return false;
    file << HEADER << "\n";
    file << "SUREC " << process.id << " " << process.startedAt << "\n";
    file << "ZAMAN " << static_cast<long long>(std::time(nullptr)) << "\n";
    file << "KAYIT " << stamp << "\n";
    file << "PROJE " << project.id << " " << project.projectWidth << " " << project.projectHeight << " " << project.resolution << " "
         << project.bgContentMode << " " << project.bgColor[0] << " " << project.bgColor[1] << " " << project.bgColor[2] << " "
         << project.createdAt << "\n";
    file << "AD " << oneLine(project.name) << "\n";
    file << "KLASOR " << oneLine(project.kvlcmDir) << "\n";
    file << "GORSEL " << oneLine(project.imagePath) << "\n";
    file << "TAMAM 1\n";    // en son satır: dosya eksiksiz yazıldı
    file.close();
    return static_cast<bool>(file);
}

bool readMarker(const std::filesystem::path& folder, Kdata::ProjectData& project, long long& savedAt, long long& stamp,
                ProcessTag& process) {
    const std::map<std::string, std::string> fields = readFields(folder / MARKER_FILE);
    if (fields.count("TAMAM") == 0) return false;
    try {
        process = processOf(fields);
        savedAt = std::stoll(fields.at("ZAMAN"));
        stamp = std::stoll(fields.at("KAYIT"));
        std::istringstream values(fields.at("PROJE"));
        values >> project.id >> project.projectWidth >> project.projectHeight >> project.resolution >> project.bgContentMode >>
            project.bgColor[0] >> project.bgColor[1] >> project.bgColor[2] >> project.createdAt;
        if (!values) return false;
        const auto text = [&fields](const char* key) {
            const auto found = fields.find(key);
            return found != fields.end() ? found->second : std::string();
        };
        project.name = text("AD");
        project.kvlcmDir = text("KLASOR");
        project.imagePath = text("GORSEL");
        return project.id > 0;
    } catch (const std::exception&) {
        return false;
    }
}

Kdata::ProjectData inSlot(Kdata::ProjectData project, const char* slot) {
    project.kvlcmDir = FileDialogs::toUtf8(RecoveryStore::root() / slot);
    return project;
}

// Daha yeni bir Sırça'nın kopyası: okunamaz ama silinmez de (o sürüm açılınca önerir).
bool isNewerCopy(const std::filesystem::path& folder) {
    constexpr const char* PREFIX = "KVLCM_KURTARMA ";
    for (const char* name : {MARKER_FILE, WRITING_FILE}) {
        std::ifstream file(folder / name, std::ios::binary);
        std::string line;
        if (file && std::getline(file, line) && line.rfind(PREFIX, 0) == 0 &&
            std::atoi(line.c_str() + std::char_traits<char>::length(PREFIX)) > std::atoi(HEADER + std::char_traits<char>::length(PREFIX))) {
            return true;
        }
    }
    return false;
}

// Yalnızca kurtarma klasörünün içindeki bir kopyayı siler. İşaret önce gider: yarım silinen kopya önerilmez.
void removeCopy(const std::filesystem::path& folder) {
    std::error_code error;
    if (!std::filesystem::exists(folder, error) || isNewerCopy(folder)) return;
    std::filesystem::remove(folder / MARKER_FILE, error);
    std::filesystem::remove_all(folder, error);
    if (error) std::cerr << "[Kurtarma] Kopya silinemedi: " << FileDialogs::toUtf8(folder) << "\n";
}

} // namespace

std::filesystem::path RecoveryStore::root() { return AppPaths::dataDirectory() / "kurtarma"; }

std::vector<RecoveryStore::Entry> RecoveryStore::scan() {
    std::vector<Entry> entries;
    for (const char* slot : SLOTS) {
        std::error_code error;
        std::vector<std::filesystem::path> folders;
        for (const auto& item : std::filesystem::directory_iterator(root() / slot, error)) {
            if (item.is_directory(error) && AppPaths::utf8(item.path().filename()).rfind("kivilcim_", 0) == 0) folders.push_back(item.path());
        }
        for (const std::filesystem::path& folder : folders) {
            if (isNewerCopy(folder) || isRunning(processOf(readFields(folder / WRITING_FILE)))) continue;
            Entry entry;
            long long stamp = 0;
            ProcessTag process;
            if (!readMarker(folder, entry.project, entry.savedAt, stamp, process)) {
                removeCopy(folder);     // yazılırken yarım kalmış
                continue;
            }
            if (isRunning(process)) continue;
            const long long current = saveStamp(entry.project);
            if (current != stamp) {
                removeCopy(folder);     // proje kopyadan sonra kaydedilmiş: kopya eski
                continue;
            }
            entry.projectSavedAt = unixSeconds(current);
            entry.stored = inSlot(entry.project, slot);
            entries.push_back(std::move(entry));
        }
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.savedAt > b.savedAt; });
    // Aynı projenin iki yuvada da kopyası varsa yenisi geçerlidir.
    std::set<int> seen;
    entries.erase(std::remove_if(entries.begin(), entries.end(), [&seen](const Entry& entry) { return !seen.insert(entry.project.id).second; }),
                  entries.end());
    return entries;
}

RecoveryStore::~RecoveryStore() {
    {
        const std::lock_guard<std::mutex> lock(mutex);
        stopping = true;
    }
    wake.notify_all();
    if (worker.joinable()) worker.join();   // sıradaki işler tamamlanır
}

void RecoveryStore::enqueue(Job job) {
    {
        const std::lock_guard<std::mutex> lock(mutex);
        // Aynı projenin bekleyen işleri artık gereksiz; silinecekse yazılmakta olan da yarıda kesilir.
        jobs.erase(std::remove_if(jobs.begin(), jobs.end(), [&job](const Job& waiting) { return waiting.projectId == job.projectId; }),
                   jobs.end());
        if (!job.copy && writingProject == job.projectId) cancelWriting = true;
        jobs.push_back(std::move(job));
        if (!worker.joinable()) worker = std::thread(&RecoveryStore::run, this);
    }
    wake.notify_all();
}

void RecoveryStore::write(Copy copy) {
    Job job;
    job.projectId = copy.project.id;
    job.copy = std::make_unique<Copy>(std::move(copy));
    enqueue(std::move(job));
}

void RecoveryStore::discard(int projectId) {
    Job job;
    job.projectId = projectId;
    enqueue(std::move(job));
}

void RecoveryStore::finish() {
    std::unique_lock<std::mutex> lock(mutex);
    idle.wait(lock, [this] { return jobs.empty() && !working; });
}

bool RecoveryStore::isBusy() {
    const std::lock_guard<std::mutex> lock(mutex);
    return working || !jobs.empty();
}

bool RecoveryStore::takeFailure() {
    const std::lock_guard<std::mutex> lock(mutex);
    return std::exchange(failed, false);
}

bool RecoveryStore::isCancelled() {
    const std::lock_guard<std::mutex> lock(mutex);
    return cancelWriting;
}

void RecoveryStore::run() {
    std::unique_lock<std::mutex> lock(mutex);
    for (;;) {
        wake.wait(lock, [this] { return stopping || !jobs.empty(); });
        if (jobs.empty()) return;
        const Job job = std::move(jobs.front());
        jobs.pop_front();
        working = true;
        cancelWriting = false;
        writingProject = job.copy ? job.projectId : -1;
        lock.unlock();

        bool success = true;
        try {
            if (job.copy) {
                success = writeCopy(*job.copy);
            } else {
                Kdata::ProjectData project(job.projectId, "");
                for (const char* slot : SLOTS) removeCopy(ProjectStore::projectFolder(inSlot(project, slot)));
            }
        } catch (const std::exception& error) {
            std::cerr << "[Kurtarma] " << error.what() << "\n";
            success = false;
        }

        lock.lock();
        if (!success && !cancelWriting) failed = true;
        working = false;
        writingProject = -1;
        if (jobs.empty()) idle.notify_all();
    }
}

bool RecoveryStore::writeCopy(const Copy& copy) {
    const auto started = std::chrono::steady_clock::now();
    // Geçerli kopyanın bulunmadığı yuvaya yazılır.
    int target = 0;
    long long newest = -1;
    for (int i = 0; i < 2; ++i) {
        Kdata::ProjectData marked(0, "");
        long long savedAt = 0, stamp = 0;
        ProcessTag process;
        if (readMarker(ProjectStore::projectFolder(inSlot(copy.project, SLOTS[i])), marked, savedAt, stamp, process) && savedAt > newest) {
            newest = savedAt;
            target = 1 - i;
        }
    }
    if (isNewerCopy(ProjectStore::projectFolder(inSlot(copy.project, SLOTS[target])))) target = 1 - target;
    const Kdata::ProjectData stored = inSlot(copy.project, SLOTS[target]);
    const std::filesystem::path folder = ProjectStore::projectFolder(stored);
    const std::filesystem::path previous = ProjectStore::projectFolder(inSlot(copy.project, SLOTS[1 - target]));
    const long long stamp = saveStamp(copy.project);

    if (isNewerCopy(folder)) return false;   // iki yuvada da daha yeni sürümün kopyası var
    removeCopy(folder);
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    {
        const ProcessTag process = currentProcess();
        std::ofstream(folder / WRITING_FILE, std::ios::binary) << HEADER << "\nSUREC " << process.id << " " << process.startedAt << "\n";
    }

    bool success = !error;
    for (const Page& page : copy.contents) {
        if (!success || isCancelled()) break;
        const std::filesystem::path pageFolder = ProjectStore::pageFolder(stored, page.id);
        if (page.content) success = ProjectStore::write(pageFolder, page.project, *page.content);
        if (success && !page.preview.empty()) {
            std::filesystem::create_directories(pageFolder, error);
            ProjectStore::savePreview(pageFolder, page.preview, page.previewWidth, page.previewHeight);
        }
    }
    success = success && !isCancelled() && ProjectStore::savePages(stored, copy.pages) && writeMarker(folder, copy.project, stamp);
    if (!success) {
        if (!isCancelled()) std::cerr << "[Kurtarma] Kopya yazilamadi: " << FileDialogs::toUtf8(folder) << "\n";
        removeCopy(folder);
        return false;
    }
    std::filesystem::remove(folder / WRITING_FILE, error);
    removeCopy(previous);
    std::cout << "[Kurtarma] Kopya yazildi: " << copy.contents.size() << " sayfa, "
              << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count() << " ms\n";
    return true;
}

} // namespace Kui
