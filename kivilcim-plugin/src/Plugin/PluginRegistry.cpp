#include "Plugin/PluginRegistry.h"

#include "Platform/Resources.h"
#include "Plugin/ContentRegistry.h"
#include "Plugin/FeatureRegistry.h"
#include "Plugin/UiContributionRegistry.h"
#include "Plugin/Sha256.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <system_error>

namespace Kplugin {

namespace fs = std::filesystem;

namespace {

struct RegistryState {
    std::mutex mutex;
    std::map<std::string, ContributionHandler> handlers;
    std::vector<PluginInfo> plugins;
    bool installedLoaded = false;
    std::set<std::string> switchedOff;   // eklenti_durumu.kvlcm'den
    bool switchedOffLoaded = false;
};

constexpr const char* STATE_HEADER = "KVLCM_EKLENTI_DURUM";

// Kapalı eklenti listesini bir kez okur (kilit tutulurken çağrılır).
void loadSwitchedOff(RegistryState& registry) {
    if (registry.switchedOffLoaded) return;
    registry.switchedOffLoaded = true;
    std::ifstream file(PluginRegistry::stateFile(), std::ios::binary);
    if (!file) return;
    std::ostringstream buffer;
    buffer << file.rdbuf();
    std::vector<KvlcmLine> lines;
    std::string error;
    if (!parseKvlcmLines(buffer.str(), lines, error) || lines.empty() || lines.front().tokens.front() != STATE_HEADER) {
        std::cerr << "[Eklenti] Durum dosyası okunamadı, yok sayıldı: " << error << "\n";
        return;
    }
    for (std::size_t i = 1; i < lines.size(); ++i) {
        if (lines[i].tokens.size() == 2 && lines[i].tokens[0] == "KAPALI") registry.switchedOff.insert(lines[i].tokens[1]);
    }
}

RegistryState& state() {
    static RegistryState instance;
    return instance;
}

// ICERIK işleyicisi Kplugin'in kendisinde; ilk kullanımda kaydolur.
void ensureCoreHandlers() {
    static std::once_flag once;
    std::call_once(once, [] {
        ContentRegistry::install();
        FeatureRegistry::install();
        UiContributionRegistry::install();
    });
}

std::string utf8(const fs::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

bool readText(const fs::path& path, std::string& text) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    std::ostringstream buffer;
    buffer << file.rdbuf();
    text = buffer.str();
    return true;
}

const char* originTag(Origin origin) {
    switch (origin) {
        case Origin::BUILTIN: return "yerleşik";
        case Origin::PROGRAM: return "program";
        case Origin::USER:    return "kullanıcı";
    }
    return "";
}

// Manifesti yükleme öncesi denetler: sürüm, kademe, arka uç, paket özeti. Uymazsa durum ve ileti yazılır.
bool checkCompatibility(PluginInfo& info) {
    const Manifest& manifest = info.manifest;
    if (manifest.engineApi > ENGINE_API_VERSION) {
        info.status = Status::DISABLED;
        info.message = "daha yeni bir Sırça sürümü gerekiyor (motor API " + std::to_string(manifest.engineApi) +
                       ", bu sürüm " + std::to_string(ENGINE_API_VERSION) + ")";
        return false;
    }
    if (manifest.engineApi < MIN_ENGINE_API_VERSION) {
        info.status = Status::DISABLED;
        info.message = "motor API " + std::to_string(manifest.engineApi) + " artık desteklenmiyor (en az " +
                       std::to_string(MIN_ENGINE_API_VERSION) + ")";
        return false;
    }
    if (manifest.tier == Tier::NATIVE && info.origin != Origin::BUILTIN) {
        info.status = Status::DISABLED;
        info.message = "yerel (DLL) eklentiler bu sürümde desteklenmiyor";
        return false;
    }
    if (manifest.tier == Tier::KERNEL) {
        if (manifest.backend.empty()) {
            info.status = Status::FAILED;
            info.message = "çekirdek eklentisinde ARKA_UC gerekli (ör. cuda)";
            return false;
        }
        if (manifest.backend != "cuda") {
            info.status = Status::DISABLED;
            info.message = "bu arka uçta yok: " + manifest.backend + " (desteklenen: cuda)";
            return false;
        }
    }
    if (manifest.tier == Tier::SCRIPT && !info.folder.empty()) {
        std::error_code code;
        if (!std::filesystem::is_regular_file(info.file(manifest.script), code)) {
            info.status = Status::FAILED;
            info.message = "betik dosyası bulunamadı: " + manifest.script;
            return false;
        }
    }
    if (!manifest.digest.empty() && !info.folder.empty()) {
        std::string digest;
        std::string error;
        if (!computePackageDigest(info.folder, digest, error)) {
            info.status = Status::FAILED;
            info.message = "paket özeti hesaplanamadı: " + error;
            return false;
        }
        if (digest != manifest.digest) {
            info.status = Status::FAILED;
            info.message = "paket özeti tutmuyor: dosyalar manifest yazıldıktan sonra değişmiş";
            return false;
        }
        info.digestVerified = true;
    }
    if (!manifest.signature.empty()) {
        info.message = "imza doğrulanmadı (imza doğrulama henüz yok)";
    }
    return true;
}

// Katkıları işler; biri başarısız olursa öncekiler geri alınır.
bool applyContributions(PluginInfo& info, const std::map<std::string, ContributionHandler>& handlers) {
    std::vector<const Contribution*> applied;
    for (const Contribution& contribution : info.manifest.contributions) {
        const auto handler = handlers.find(contribution.point);
        std::string error;
        bool ok = false;
        if (handler == handlers.end() || !handler->second.apply) {
            error = "bilinmeyen katkı noktası '" + contribution.point + "'";
        } else {
            try {
                ok = handler->second.apply(info, contribution, error);
            } catch (const std::exception& exception) {
                error = exception.what();
            }
        }
        if (!ok) {
            for (auto it = applied.rbegin(); it != applied.rend(); ++it) {
                const auto revert = handlers.find((*it)->point);
                if (revert != handlers.end() && revert->second.revert) revert->second.revert(info, **it);
            }
            info.status = Status::FAILED;
            info.message = std::to_string(contribution.line) + ". satır (" + contribution.point + "): " + error;
            return false;
        }
        applied.push_back(&contribution);
    }
    return true;
}

// Eklentiyi işler ve listeye ekler; ACTIVE kaldıysa true.
bool loadPlugin(PluginInfo info) {
    RegistryState& registry = state();
    std::map<std::string, ContributionHandler> handlers;
    {
        std::lock_guard lock(registry.mutex);
        handlers = registry.handlers;
        loadSwitchedOff(registry);
        if (info.status == Status::ACTIVE && info.origin != Origin::BUILTIN &&
            registry.switchedOff.count(info.manifest.id) > 0) {
            info.status = Status::DISABLED;
            info.switchedOff = true;
            info.message = "kapalı (kullanıcı kapattı)";
        }
        if (info.status == Status::ACTIVE) {
            for (const PluginInfo& other : registry.plugins) {
                if (other.manifest.id == info.manifest.id) {
                    info.status = Status::DISABLED;
                    info.message = "aynı kimlikle bir eklenti zaten yüklü (" + std::string(originTag(other.origin)) + ")";
                    break;
                }
            }
        }
    }

    // İşleyiciler kilit dışında çağrılır (kendi kayıt defterlerini kilitlerler).
    if (info.status == Status::ACTIVE && checkCompatibility(info)) applyContributions(info, handlers);

    const std::string name = info.manifest.id.empty() ? utf8(info.folder.filename()) : info.manifest.id;
    if (info.status == Status::ACTIVE) {
        std::cout << "[Eklenti] Yüklendi: " << name << " " << info.manifest.version.text() << " ("
                  << tierName(info.manifest.tier, false) << ", " << originTag(info.origin) << ")"
                  << (info.message.empty() ? "" : " - " + info.message) << "\n";
    } else {
        std::cout << "[Eklenti] " << (info.status == Status::FAILED ? "Hatalı" : "Devre dışı") << ": " << name
                  << " - " << info.message << "\n";
    }

    const bool active = info.status == Status::ACTIVE;
    std::lock_guard lock(registry.mutex);
    registry.plugins.push_back(std::move(info));
    return active;
}

} // namespace

const char* originName(Origin origin, bool english) {
    switch (origin) {
        case Origin::BUILTIN: return english ? "Built-in" : "Yerleşik";
        case Origin::PROGRAM: return english ? "Bundled" : "Programla gelen";
        case Origin::USER:    return english ? "Installed" : "Kullanıcı";
    }
    return "";
}

const char* statusName(Status status, bool english) {
    switch (status) {
        case Status::ACTIVE:   return english ? "Active" : "Etkin";
        case Status::DISABLED: return english ? "Disabled" : "Devre dışı";
        case Status::FAILED:   return english ? "Failed" : "Hatalı";
    }
    return "";
}

fs::path PluginInfo::file(const std::string& relativeUtf8) const {
    return folder / fs::path(std::u8string(relativeUtf8.begin(), relativeUtf8.end()));
}

void PluginRegistry::registerHandler(const std::string& point, ContributionHandler handler) {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    registry.handlers[point] = std::move(handler);
}

bool PluginRegistry::loadBuiltin(std::string_view manifestText, std::string& error) {
    ensureCoreHandlers();
    PluginInfo info;
    info.origin = Origin::BUILTIN;
    if (!Manifest::parse(manifestText, info.manifest, error)) {
        std::cerr << "[Eklenti] Yerleşik manifest okunamadı: " << error << "\n";
        return false;
    }
    return loadPlugin(std::move(info));
}

bool PluginRegistry::validatePackage(const fs::path& folder, Manifest& manifest, std::string& error) {
    std::string text;
    if (!readText(folder / MANIFEST_FILE, text)) {
        error = std::string(MANIFEST_FILE) + " okunamadı";
        return false;
    }
    return Manifest::parse(text, manifest, error);
}

bool PluginRegistry::loadPackage(const fs::path& folder, Origin origin) {
    ensureCoreHandlers();
    PluginInfo info;
    info.folder = folder;
    info.origin = origin;
    std::string error;
    if (!validatePackage(folder, info.manifest, error)) {
        info.status = Status::FAILED;
        info.message = "manifest: " + error;
    }
    return loadPlugin(std::move(info));
}

namespace {

// Kökün paket klasörleri, ada göre sıralı. Nokta ile başlayanlar (kurulum ara klasörleri) atlanır.
std::vector<fs::path> packageFolders(const fs::path& root) {
    std::vector<fs::path> folders;
    std::error_code code;
    if (!fs::is_directory(root, code)) return folders;
    for (fs::directory_iterator it(root, code), end; !code && it != end; it.increment(code)) {
        const std::u8string name = it->path().filename().u8string();
        if (!name.empty() && name.front() == u8'.') continue;
        if (it->is_directory(code) && fs::is_regular_file(it->path() / MANIFEST_FILE, code)) folders.push_back(it->path());
    }
    std::sort(folders.begin(), folders.end());
    return folders;
}

bool sameFolder(const fs::path& a, const fs::path& b) {
    std::error_code code;
    return fs::equivalent(a, b, code) && !code;
}

} // namespace

int PluginRegistry::loadFolder(const fs::path& root, Origin origin) {
    int loaded = 0;
    for (const fs::path& folder : packageFolders(root)) {
        if (loadPackage(folder, origin)) ++loaded;
    }
    return loaded;
}

int PluginRegistry::rescan() {
    loadInstalled();
    const std::vector<PluginInfo> known = plugins();
    int loaded = 0;
    for (const auto& [root, origin] : {std::pair{programFolder(), Origin::PROGRAM}, std::pair{userFolder(), Origin::USER}}) {
        for (const fs::path& folder : packageFolders(root)) {
            const bool isKnown = std::any_of(known.begin(), known.end(), [&](const PluginInfo& plugin) {
                return !plugin.folder.empty() && sameFolder(plugin.folder, folder);
            });
            if (!isKnown && loadPackage(folder, origin)) ++loaded;
        }
    }
    return loaded;
}

bool PluginRegistry::isSwitchedOff(const std::string& id) {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    loadSwitchedOff(registry);
    return registry.switchedOff.count(id) > 0;
}

bool PluginRegistry::setSwitchedOff(const std::string& id, bool off, std::string& error) {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    loadSwitchedOff(registry);
    for (const PluginInfo& plugin : registry.plugins) {
        if (plugin.manifest.id == id && plugin.origin == Origin::BUILTIN) {
            error = "yerleşik eklenti kapatılamaz";
            return false;
        }
    }
    std::set<std::string> next = registry.switchedOff;
    if (off) next.insert(id);
    else next.erase(id);

    const fs::path file = stateFile();
    if (file.empty()) {
        error = "kullanıcı klasörü bulunamadı";
        return false;
    }
    std::error_code code;
    fs::create_directories(file.parent_path(), code);
    const fs::path temporary = file.parent_path() / (file.filename().u8string() + u8".yaziliyor");
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) {
            error = "durum dosyası yazılamadı: " + utf8(temporary);
            return false;
        }
        out << STATE_HEADER << " 1\n# Kapalı eklentiler (Sırça yazar; elle de düzenlenebilir)\n";
        for (const std::string& entry : next) out << "KAPALI " << quoteKvlcm(entry) << "\n";
        if (!out) {
            error = "durum dosyası yazılamadı: " + utf8(temporary);
            return false;
        }
    }
    fs::rename(temporary, file, code);
    if (code) {
        error = "durum dosyası yazılamadı: " + code.message();
        return false;
    }
    registry.switchedOff = std::move(next);
    return true;
}

void PluginRegistry::markRemoved(const std::string& id) {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    for (PluginInfo& plugin : registry.plugins) {
        if (plugin.manifest.id == id && plugin.origin == Origin::USER) plugin.removed = true;
    }
}

void PluginRegistry::markUpdatePending(const std::string& id) {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    for (PluginInfo& plugin : registry.plugins) {
        if (plugin.manifest.id == id) plugin.updatePending = true;
    }
}

fs::path PluginRegistry::stateFile() {
    const fs::path folder = userFolder();
    return folder.empty() ? fs::path() : folder / "eklenti_durumu.kvlcm";
}

void PluginRegistry::loadInstalled() {
    {
        RegistryState& registry = state();
        std::lock_guard lock(registry.mutex);
        if (registry.installedLoaded) return;
        registry.installedLoaded = true;
    }
    loadFolder(programFolder(), Origin::PROGRAM);
    loadFolder(userFolder(), Origin::USER);
}

std::vector<PluginInfo> PluginRegistry::plugins() {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    return registry.plugins;
}

std::optional<PluginInfo> PluginRegistry::find(const std::string& id) {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    for (const PluginInfo& plugin : registry.plugins) {
        if (plugin.manifest.id == id && plugin.status != Status::DISABLED) return plugin;
    }
    return std::nullopt;
}

void PluginRegistry::markFailed(const std::string& id, const std::string& message) {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    for (PluginInfo& plugin : registry.plugins) {
        if (plugin.manifest.id == id && plugin.status == Status::ACTIVE) {
            plugin.status = Status::FAILED;
            plugin.message = message;
            std::cerr << "[Eklenti] Hatalı: " << id << " - " << message << "\n";
        }
    }
}

fs::path PluginRegistry::programFolder() {
    return Kcore::Resources::path("eklentiler");
}

fs::path PluginRegistry::userFolder() {
    // KIVILCIM_EKLENTILER: kullanıcı eklenti klasörünü değiştirir (test, eklenti geliştirme).
#ifdef _WIN32
    if (const wchar_t* custom = _wgetenv(L"KIVILCIM_EKLENTILER"); custom != nullptr && *custom != L'\0') return fs::path(custom);
#else
    if (const char* custom = std::getenv("KIVILCIM_EKLENTILER"); custom != nullptr && *custom != '\0') return fs::path(custom);
#endif
#ifdef _WIN32
    if (const wchar_t* appData = _wgetenv(L"APPDATA"); appData != nullptr && *appData != L'\0') {
        return fs::path(appData) / "Sirca" / "eklentiler";
    }
#else
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        return fs::path(home) / ".config" / "sirca" / "eklentiler";
    }
#endif
    return {};
}

} // namespace Kplugin
