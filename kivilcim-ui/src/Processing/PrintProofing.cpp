#include "Processing/PrintProofing.h"

#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"

#include <filesystem>
#include <fstream>
#include <iterator>

namespace Kui {

namespace {

constexpr std::uintmax_t MAX_BYTES = 64u << 20;

bool readProfile(const std::string& path, Krender::PrintProfile& profile, std::string& error) {
    const std::filesystem::path file = FileDialogs::fromUtf8(path);
    std::error_code code;
    const std::uintmax_t size = std::filesystem::file_size(file, code);
    std::ifstream stream(file, std::ios::binary);
    if (code || !stream || size > MAX_BYTES) {
        error = "dosya okunamadı";
        return false;
    }
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    if (!Krender::PrintProfile::parse(bytes, profile, error)) return false;
    if (profile.name.empty()) profile.name = FileDialogs::toUtf8(file.stem());
    return true;
}

} // namespace

std::string PrintProofing::systemProfile() {
#ifdef _WIN32
    if (const wchar_t* root = _wgetenv(L"SystemRoot"); root != nullptr) {
        const std::filesystem::path path = std::filesystem::path(root) / L"System32" / L"spool" / L"drivers" / L"color" / L"RSWOP.icm";
        std::error_code code;
        if (std::filesystem::exists(path, code)) return FileDialogs::toUtf8(path);
    }
#endif
    return {};
}

const Krender::PrintProfile* PrintProofing::load(const std::string& path, Kdata::PrintProofState& state) {
    if (!tried) {
        tried = true;
        std::string error;
        // Seçilen profil silinmiş ya da bozulmuşsa sistemdekine dönülür.
        for (const std::string& candidate : {path, systemProfile()}) {
            Krender::PrintProfile loaded;
            if (candidate.empty() || !readProfile(candidate, loaded, error)) continue;
            profile = std::move(loaded);
            ++revision;
            break;
        }
    }
    state.profileName = profile ? profile->name : std::string();
    return profile ? &*profile : nullptr;
}

bool PrintProofing::choose(const std::string& path, Kdata::PrintProofState& state, std::string& error) {
    Krender::PrintProfile loaded;
    if (!readProfile(path, loaded, error)) return false;
    profile = std::move(loaded);
    tried = true;
    ++revision;
    state.profileName = profile->name;
    return true;
}

bool PrintProofing::update(const std::string& path, Kdata::PrintProofState& state) {
    if (!state.enabled) {
        if (table.empty()) return false;
        table.clear();
        return true;
    }
    const Krender::PrintProfile* current = load(path, state);
    if (current == nullptr) {
        state.enabled = false;
        state.chooseProfile = true;     // önce bir profil gerekir
        return false;
    }
    const float limit = state.warnGamut ? GAMUT_LIMIT : 0.0f;
    const bool rebuild = table.empty() || shownRevision != revision || shownPaper != state.paperColor;
    if (!rebuild && limit == warnAbove) return false;
    if (rebuild) table = Krender::PrintProof::table(*current, state.paperColor);
    shownRevision = revision;
    shownPaper = state.paperColor;
    warnAbove = limit;
    return true;
}

} // namespace Kui
