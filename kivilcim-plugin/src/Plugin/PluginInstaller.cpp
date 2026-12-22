#include "Plugin/PluginInstaller.h"

#include "Plugin/Sha256.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace Kplugin {

namespace fs = std::filesystem;

namespace {

std::string utf8(const fs::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

fs::path fromUtf8(const std::string& text) {
    return fs::path(std::u8string(text.begin(), text.end()));
}

bool sameFolder(const fs::path& a, const fs::path& b) {
    std::error_code code;
    return fs::equivalent(a, b, code) && !code;
}

std::string uniqueSuffix() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

bool hasManifest(const fs::path& folder) {
    std::error_code code;
    return fs::is_regular_file(folder / MANIFEST_FILE, code);
}

// Manifest kökte ya da tek bir alt klasörde olabilir (zip'ler çoğu zaman klasörüyle sıkıştırılır).
fs::path findPackageRoot(const fs::path& folder) {
    if (hasManifest(folder)) return folder;
    std::error_code code;
    fs::path found;
    int candidates = 0;
    for (fs::directory_iterator it(folder, code), end; !code && it != end; it.increment(code)) {
        if (it->is_directory(code) && hasManifest(it->path())) {
            found = it->path();
            ++candidates;
        }
    }
    return candidates == 1 ? found : fs::path();
}

// Paket yalnızca sıradan dosya ve klasör içermeli (bağlantı ile paket dışına çıkılmasın).
bool onlyRegularEntries(const fs::path& folder, std::string& error) {
    std::error_code code;
    for (fs::recursive_directory_iterator it(folder, fs::directory_options::none, code), end; !code && it != end;
         it.increment(code)) {
        const fs::file_status status = it->symlink_status(code);
        if (fs::is_symlink(status) || (!fs::is_regular_file(status) && !fs::is_directory(status))) {
            error = "pakette bağlantı ya da özel dosya var: " + utf8(it->path().lexically_relative(folder));
            return false;
        }
    }
    if (code) {
        error = "paket okunamadı: " + code.message();
        return false;
    }
    return true;
}

bool isZip(const fs::path& file) {
    std::string extension = utf8(file.extension());
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return extension == ".zip";
}

// Arşivi target klasörüne açar. Yollar ASCII kalsın diye arşiv geçici köke "paket.zip" adıyla
// kopyalanır ve çıkarıcı hedef klasörde göreli yolla çalışır (Windows tar.exe ANSI argüman okur).
// Çıkarıcı ".." içeren ve mutlak yolları reddeder (bsdtar varsayılanı).
bool extractZip(const fs::path& archive, const fs::path& root, const fs::path& target, std::string& error) {
    std::error_code code;
    const fs::path copy = root / "paket.zip";
    fs::copy_file(archive, copy, fs::copy_options::overwrite_existing, code);
    if (code) {
        error = "arşiv kopyalanamadı: " + code.message();
        return false;
    }
    fs::create_directories(target, code);
#ifdef _WIN32
    wchar_t system[MAX_PATH] = {};
    if (GetSystemDirectoryW(system, MAX_PATH) == 0) {
        error = "sistem klasörü bulunamadı";
        return false;
    }
    const std::wstring tar = std::wstring(system) + L"\\tar.exe";
    std::wstring commandLine = L"\"" + tar + L"\" -xf ..\\paket.zip";
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    const std::wstring workingFolder = target.wstring();
    if (!CreateProcessW(tar.c_str(), commandLine.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                        workingFolder.c_str(), &startup, &process)) {
        error = "arşiv açılamadı: tar.exe çalıştırılamadı (Windows 10 1803 ve sonrası gerekir)";
        return false;
    }
    const DWORD wait = WaitForSingleObject(process.hProcess, 120000);
    DWORD exitCode = 1;
    if (wait == WAIT_OBJECT_0) GetExitCodeProcess(process.hProcess, &exitCode);
    else TerminateProcess(process.hProcess, 1);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    if (wait != WAIT_OBJECT_0) {
        error = "arşiv açılamadı: zaman aşımı";
        return false;
    }
    if (exitCode != 0) {
        error = "arşiv açılamadı (bozuk zip ya da paket dışına çıkan yol)";
        return false;
    }
#else
    const std::string folder = utf8(target);
    std::string quoted = "'";
    for (char c : folder) quoted += c == '\'' ? std::string("'\\''") : std::string(1, c);
    quoted += "'";
    const std::string command = "cd " + quoted + " && (bsdtar -xf ../paket.zip || unzip -q ../paket.zip) >/dev/null 2>&1";
    if (std::system(command.c_str()) != 0) {
        error = "arşiv açılamadı (bsdtar ya da unzip gerekli; bozuk zip ya da paket dışına çıkan yol)";
        return false;
    }
#endif
    fs::remove(copy, code);
    return true;
}

// Klasörü çöp kutusuna taşır (geri alınabilir). Windows dışında kullanıcı klasörünün yanındaki
// eklentiler_kaldirilan/ klasörüne.
bool moveToTrash(const fs::path& folder, std::string& error) {
#ifdef _WIN32
    std::wstring from = fs::absolute(folder).wstring();
    from.push_back(L'\0');   // çift sonlandırıcı
    SHFILEOPSTRUCTW operation{};
    operation.wFunc = FO_DELETE;
    operation.pFrom = from.c_str();
    operation.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI;
    const int result = SHFileOperationW(&operation);
    if (result != 0 || operation.fAnyOperationsAborted) {
        error = "klasör Geri Dönüşüm Kutusu'na taşınamadı (kod " + std::to_string(result) + "); açık bir dosya olabilir";
        return false;
    }
    return true;
#else
    std::error_code code;
    const fs::path bin = PluginRegistry::userFolder().parent_path() / "eklentiler_kaldirilan";
    fs::create_directories(bin, code);
    fs::rename(folder, bin / (folder.filename().u8string() + u8"_" + fromUtf8(uniqueSuffix()).u8string()), code);
    if (code) {
        error = "klasör taşınamadı: " + code.message();
        return false;
    }
    return true;
#endif
}

void removeTemporary(const fs::path& folder) {
    if (folder.empty()) return;
    std::error_code code;
    fs::remove_all(folder, code);   // yalnızca kurulumun kendi geçici klasörü
}

} // namespace

PackagePreview PluginInstaller::inspect(const fs::path& source) {
    PackagePreview preview;
    std::error_code code;

    fs::path folder;
    if (fs::is_directory(source, code)) {
        folder = findPackageRoot(source);
        if (folder.empty()) {
            preview.error = std::string("klasörde ") + MANIFEST_FILE + " bulunamadı";
            return preview;
        }
    } else if (fs::is_regular_file(source, code) && isZip(source)) {
        preview.extractedRoot = fs::temp_directory_path(code) / fromUtf8("sirca_eklenti_" + uniqueSuffix());
        const fs::path target = preview.extractedRoot / "icerik";
        fs::create_directories(target, code);
        if (code || !extractZip(source, preview.extractedRoot, target, preview.error)) {
            if (preview.error.empty()) preview.error = "geçici klasör oluşturulamadı: " + code.message();
            discard(preview);
            return preview;
        }
        folder = findPackageRoot(target);
        if (folder.empty()) {
            preview.error = std::string("arşivde ") + MANIFEST_FILE + " bulunamadı";
            discard(preview);
            return preview;
        }
    } else {
        preview.error = "eklenti bir klasör ya da .zip arşivi olmalı";
        return preview;
    }
    preview.folder = folder;

    if (!onlyRegularEntries(folder, preview.error)) return preview;
    std::string error;
    if (!PluginRegistry::validatePackage(folder, preview.manifest, error)) {
        preview.error = "manifest: " + error;
        return preview;
    }
    const Manifest& manifest = preview.manifest;
    if (manifest.engineApi > ENGINE_API_VERSION) {
        preview.error = "daha yeni bir Sırça sürümü gerekiyor (motor API " + std::to_string(manifest.engineApi) + ")";
        return preview;
    }
    if (manifest.engineApi < MIN_ENGINE_API_VERSION) {
        preview.error = "motor API " + std::to_string(manifest.engineApi) + " artık desteklenmiyor";
        return preview;
    }
    if (manifest.tier == Tier::NATIVE) {
        preview.error = "yerel (DLL) eklentiler bu sürümde kurulamaz";
        return preview;
    }
    if (manifest.tier == Tier::KERNEL && manifest.backend != "cuda") {
        preview.error = "bu arka uçta çalışmaz: " + (manifest.backend.empty() ? std::string("ARKA_UC yok") : manifest.backend);
        return preview;
    }
    if (!manifest.digest.empty()) {
        std::string digest;
        if (!computePackageDigest(folder, digest, error)) {
            preview.error = "paket özeti hesaplanamadı: " + error;
            return preview;
        }
        if (digest != manifest.digest) {
            preview.error = "paket özeti tutmuyor: dosyalar manifest yazıldıktan sonra değişmiş";
            return preview;
        }
        preview.digestVerified = true;
    }

    const fs::path userRoot = PluginRegistry::userFolder();
    if (userRoot.empty()) {
        preview.error = "kullanıcı eklenti klasörü bulunamadı";
        return preview;
    }
    for (const PluginInfo& plugin : PluginRegistry::plugins()) {
        if (plugin.manifest.id != manifest.id) continue;
        if (plugin.origin != Origin::USER) {
            preview.error = "bu kimlikle " + std::string(plugin.origin == Origin::BUILTIN ? "yerleşik" : "programla gelen") +
                            " bir eklenti var: " + manifest.id;
            return preview;
        }
        if (plugin.removed) continue;
        if (sameFolder(plugin.folder, folder)) {
            preview.error = "bu paket zaten kurulu (aynı klasör)";
            return preview;
        }
        preview.installed = plugin;
    }
    if (sameFolder(folder.parent_path(), userRoot)) {
        preview.error = "bu klasör zaten eklenti klasöründe; \"Yeniden tara\" ile yüklenir";
        return preview;
    }

    if (manifest.tier == Tier::KERNEL) {
        preview.warning = "Ekran kartında çalışan CUDA kodu içerir. Yalnızca güvendiğin kaynaklardan kur.";
    } else if (manifest.tier == Tier::SCRIPT) {
        preview.warning = "Betik çalıştırır: açık belgeyi okuyup değiştirebilir, kendi klasöründen okur. Başka dosyalara "
                          "yalnızca senin seçtiklerin üzerinden erişir; internete çıkamaz.";
    }
    if (manifest.signature.empty()) {
        if (!preview.warning.empty()) preview.warning += " ";
        preview.warning += "Paket imzasız.";
    }
    preview.valid = true;
    return preview;
}

InstallResult PluginInstaller::install(PackagePreview& preview) {
    InstallResult result;
    if (!preview.valid) {
        result.message = preview.error.empty() ? "paket geçersiz" : preview.error;
        discard(preview);
        return result;
    }
    const Manifest& manifest = preview.manifest;
    const fs::path userRoot = PluginRegistry::userFolder();
    std::error_code code;
    fs::create_directories(userRoot, code);

    // Önce ara klasöre kopyalanır (nokta ile başlar, yükleyici atlar), sonra yerine taşınır.
    const fs::path staging = userRoot / fromUtf8("." + manifest.id + ".kuruluyor");
    removeTemporary(staging);
    fs::copy(preview.folder, staging, fs::copy_options::recursive, code);
    if (code) {
        result.message = "paket kopyalanamadı: " + code.message();
        removeTemporary(staging);
        discard(preview);
        return result;
    }

    const fs::path target = preview.installed ? preview.installed->folder : userRoot / fromUtf8(manifest.id);
    if (fs::exists(target, code)) {
        if (!preview.installed) {
            result.message = "eklenti klasöründe aynı adlı bir klasör var: " + utf8(target.filename());
            removeTemporary(staging);
            discard(preview);
            return result;
        }
        std::string error;
        if (!moveToTrash(target, error)) {
            result.message = "eski sürüm kaldırılamadı: " + error;
            removeTemporary(staging);
            discard(preview);
            return result;
        }
    }
    fs::rename(staging, target, code);
    if (code) {
        result.message = "paket yerine taşınamadı: " + code.message();
        removeTemporary(staging);
        discard(preview);
        return result;
    }
    discard(preview);

    const std::string name = manifest.nameTr + " " + manifest.version.text();
    if (preview.installed) {
        PluginRegistry::markUpdatePending(manifest.id);
        result.ok = true;
        result.restartNeeded = true;
        result.message = name + " kuruldu; yeniden başlatınca yüklenecek (" + preview.installed->manifest.version.text() +
                         " bu oturumda çalışmaya devam ediyor)";
        std::cout << "[Eklenti] Güncellendi: " << manifest.id << " " << manifest.version.text() << " (yeniden başlatınca)\n";
        return result;
    }

    const bool active = PluginRegistry::loadPackage(target, Origin::USER);
    result.ok = true;
    if (active) {
        result.message = name + " kuruldu ve yüklendi";
    } else {
        std::string reason;
        for (const PluginInfo& plugin : PluginRegistry::plugins()) {
            if (sameFolder(plugin.folder, target)) reason = plugin.message;
        }
        result.message = name + " kuruldu ama yüklenemedi: " + reason;
    }
    return result;
}

void PluginInstaller::discard(PackagePreview& preview) {
    removeTemporary(preview.extractedRoot);
    preview.extractedRoot.clear();
}

InstallResult PluginInstaller::uninstall(const std::string& id) {
    InstallResult result;
    std::optional<PluginInfo> target;
    for (const PluginInfo& plugin : PluginRegistry::plugins()) {
        if (plugin.manifest.id != id || plugin.removed) continue;
        if (plugin.origin == Origin::USER) {
            target = plugin;
        } else if (!target) {
            result.message = std::string(plugin.origin == Origin::BUILTIN ? "yerleşik" : "programla gelen") +
                             " eklentiler kaldırılamaz; kapatılabilir";
        }
    }
    if (!target) {
        if (result.message.empty()) result.message = "kurulu değil: " + id;
        return result;
    }
    std::string error;
    if (!moveToTrash(target->folder, error)) {
        result.message = error;
        return result;
    }
    PluginRegistry::markRemoved(id);
    // Yeniden kurulursa kapalı başlamasın.
    if (PluginRegistry::isSwitchedOff(id)) PluginRegistry::setSwitchedOff(id, false, error);
    result.ok = true;
    result.restartNeeded = target->status == Status::ACTIVE;
    result.message = target->manifest.nameTr + " kaldırıldı" +
                     (result.restartNeeded ? "; ayarları yeniden başlatınca kalkar" : "");
    std::cout << "[Eklenti] Kaldırıldı: " << id << "\n";
    return result;
}

InstallResult PluginInstaller::installFrom(const fs::path& source) {
    PackagePreview preview = inspect(source);
    if (!preview.valid) {
        InstallResult result;
        result.message = preview.error;
        discard(preview);
        return result;
    }
    return install(preview);
}

} // namespace Kplugin
