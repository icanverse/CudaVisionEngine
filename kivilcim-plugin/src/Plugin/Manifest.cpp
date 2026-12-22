#include "Plugin/Manifest.h"

#include <algorithm>
#include <array>
#include <filesystem>

namespace Kplugin {

namespace {

// Gövdesi SON satırına kadar süren katkılar.
constexpr std::array BLOCK_POINTS = {"AYAR", "PANEL", "GECIS"};

bool isBlockPoint(const std::string& word) {
    return std::any_of(BLOCK_POINTS.begin(), BLOCK_POINTS.end(), [&](const char* point) { return word == point; });
}

std::string at(int line, const std::string& message) {
    return std::to_string(line) + ". satır: " + message;
}

} // namespace

const char* tierKeyword(Tier tier) {
    switch (tier) {
        case Tier::CONTENT: return "icerik";
        case Tier::KERNEL:  return "cekirdek";
        case Tier::SCRIPT:  return "betik";
        case Tier::NATIVE:  return "yerel";
    }
    return "";
}

const char* tierName(Tier tier, bool english) {
    switch (tier) {
        case Tier::CONTENT: return english ? "Content pack" : "İçerik paketi";
        case Tier::KERNEL:  return english ? "Kernel plugin" : "Çekirdek eklentisi";
        case Tier::SCRIPT:  return english ? "Script plugin" : "Betik eklentisi";
        case Tier::NATIVE:  return english ? "Native plugin" : "Yerel eklenti";
    }
    return "";
}

bool Version::parse(const std::string& text, Version& out) {
    Version version;
    int* parts[] = {&version.major, &version.minor, &version.patch};
    std::size_t start = 0;
    int index = 0;
    while (true) {
        if (index >= 3) return false;
        const std::size_t dot = text.find('.', start);
        const std::string part = text.substr(start, dot == std::string::npos ? std::string::npos : dot - start);
        if (!parseInteger(part, *parts[index]) || *parts[index] < 0) return false;
        ++index;
        if (dot == std::string::npos) break;
        start = dot + 1;
    }
    out = version;
    return true;
}

std::string Version::text() const {
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

bool isValidLocalId(const std::string& id) {
    return !id.empty() && std::all_of(id.begin(), id.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
    });
}

bool isValidPluginId(const std::string& id) {
    if (id.empty() || id.front() == '.' || id.back() == '.' || id.find("..") != std::string::npos) return false;
    if (id.find('.') == std::string::npos) return false;
    return std::all_of(id.begin(), id.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.';
    });
}

bool isSafeRelativePath(const std::string& path) {
    if (path.empty() || path.find(':') != std::string::npos || path.front() == '/' || path.front() == '\\') return false;
    const std::filesystem::path value = std::filesystem::path(std::u8string(path.begin(), path.end()));
    if (value.is_absolute() || value.has_root_name() || value.has_root_directory()) return false;
    return std::none_of(value.begin(), value.end(), [](const std::filesystem::path& part) { return part == ".."; });
}

bool Manifest::parse(std::string_view text, Manifest& out, std::string& error) {
    std::vector<KvlcmLine> lines;
    if (!parseKvlcmLines(text, lines, error)) return false;
    if (lines.empty() || lines.front().tokens.front() != "KVLCM_EKLENTI" || lines.front().tokens.size() != 2 ||
        !parseInteger(lines.front().tokens[1], out.formatVersion)) {
        error = "ilk satır 'KVLCM_EKLENTI <biçim sürümü>' olmalı";
        return false;
    }
    if (out.formatVersion != 1) {
        error = "manifest biçim sürümü " + std::to_string(out.formatVersion) + " desteklenmiyor (bu sürüm: 1)";
        return false;
    }

    bool hasVersion = false;
    bool hasTier = false;
    bool hasApi = false;
    for (std::size_t i = 1; i < lines.size(); ++i) {
        const KvlcmLine& line = lines[i];
        const std::string& word = line.tokens.front();
        const std::size_t count = line.tokens.size();
        const auto need = [&](std::size_t minimum, std::size_t maximum) {
            if (count - 1 >= minimum && count - 1 <= maximum) return true;
            error = at(line.number, word + " için " + std::to_string(minimum) +
                                     (maximum != minimum ? "-" + std::to_string(maximum) : "") + " değer bekleniyor");
            return false;
        };

        if (word == "KIMLIK") {
            if (!need(1, 1)) return false;
            out.id = line.tokens[1];
        } else if (word == "AD") {
            if (!need(1, 2)) return false;
            out.nameTr = line.tokens[1];
            if (count > 2) out.nameEn = line.tokens[2];
        } else if (word == "ACIKLAMA") {
            if (!need(1, 2)) return false;
            out.descriptionTr = line.tokens[1];
            if (count > 2) out.descriptionEn = line.tokens[2];
        } else if (word == "SURUM") {
            if (!need(1, 1)) return false;
            if (!Version::parse(line.tokens[1], out.version)) {
                error = at(line.number, "geçersiz sürüm '" + line.tokens[1] + "' (ör. 1.0.0)");
                return false;
            }
            hasVersion = true;
        } else if (word == "MOTOR_API") {
            if (!need(1, 1)) return false;
            if (!parseInteger(line.tokens[1], out.engineApi)) {
                error = at(line.number, "MOTOR_API tam sayı olmalı");
                return false;
            }
            hasApi = true;
        } else if (word == "KADEME") {
            if (!need(1, 1)) return false;
            const std::string& value = line.tokens[1];
            if (value == "icerik") out.tier = Tier::CONTENT;
            else if (value == "cekirdek") out.tier = Tier::KERNEL;
            else if (value == "betik") out.tier = Tier::SCRIPT;
            else if (value == "yerel") out.tier = Tier::NATIVE;
            else {
                error = at(line.number, "KADEME icerik, cekirdek, betik ya da yerel olmalı");
                return false;
            }
            hasTier = true;
        } else if (word == "ARKA_UC") {
            if (!need(1, 1)) return false;
            out.backend = line.tokens[1];
        } else if (word == "YAYINCI") {
            if (!need(1, 1)) return false;
            out.publisher = line.tokens[1];
        } else if (word == "OZET") {
            if (!need(1, 1)) return false;
            out.digest = line.tokens[1];
            std::transform(out.digest.begin(), out.digest.end(), out.digest.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        } else if (word == "IMZA") {
            if (!need(1, 1)) return false;
            out.signature = line.tokens[1];
        } else if (word == "IKON") {
            if (!need(1, 1)) return false;
            if (!isSafeRelativePath(line.tokens[1])) {
                error = at(line.number, "IKON paket içinde göreli bir yol olmalı: " + line.tokens[1]);
                return false;
            }
            out.icon = line.tokens[1];
        } else if (word == "LISANS") {
            if (!need(1, 1)) return false;
            // SPDX kimliği: harf, rakam, '.', '-', '+' (ör. Apache-2.0, MIT, GPL-3.0-or-later, LicenseRef-Ozel)
            const std::string& value = line.tokens[1];
            if (value.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-+") != std::string::npos) {
                error = at(line.number, "LISANS bir SPDX kimliği olmalı (ör. Apache-2.0, MIT): " + value);
                return false;
            }
            out.license = value;
        } else if (word == "BETIK") {
            if (!need(1, 1)) return false;
            const std::string& value = line.tokens[1];
            const std::string extension = SCRIPT_EXTENSION;
            if (!isSafeRelativePath(value) || value.size() <= extension.size() ||
                value.compare(value.size() - extension.size(), extension.size(), extension) != 0) {
                error = at(line.number, "BETIK paket içinde göreli bir " + extension + " dosyası olmalı: " + value);
                return false;
            }
            out.script = value;
        } else if (word == "SON") {
            error = at(line.number, "açık blok olmadan SON");
            return false;
        } else {
            // Katkı: genişletme noktasının anlamını işleyicisi bilir.
            Contribution contribution;
            contribution.point = word;
            contribution.arguments.assign(line.tokens.begin() + 1, line.tokens.end());
            contribution.line = line.number;
            if (isBlockPoint(word)) {
                bool closed = false;
                for (++i; i < lines.size(); ++i) {
                    if (lines[i].tokens.front() == "SON") {
                        closed = true;
                        break;
                    }
                    contribution.body.push_back(lines[i]);
                }
                if (!closed) {
                    error = at(line.number, word + " bloğu SON ile kapanmadı");
                    return false;
                }
            }
            out.contributions.push_back(std::move(contribution));
        }
    }

    if (!isValidPluginId(out.id)) {
        error = out.id.empty() ? "KIMLIK eksik" : "geçersiz KIMLIK '" + out.id + "' (ör. com.ornek.film; küçük harf, rakam, _ ve .)";
        return false;
    }
    if (out.nameTr.empty()) {
        error = "AD eksik";
        return false;
    }
    if (!hasVersion) {
        error = "SURUM eksik";
        return false;
    }
    if (!hasApi) {
        error = "MOTOR_API eksik";
        return false;
    }
    if (!hasTier) {
        error = "KADEME eksik";
        return false;
    }
    if (out.tier == Tier::SCRIPT && out.script.empty()) {
        error = "betik kademesinde BETIK gerekli (ör. BETIK betik/ana.kvlcm-betik)";
        return false;
    }
    if (out.tier != Tier::SCRIPT && !out.script.empty()) {
        error = "BETIK yalnızca betik kademesinde kullanılır (KADEME betik)";
        return false;
    }
    if (!out.digest.empty() && (out.digest.size() != 64 ||
                                out.digest.find_first_not_of("0123456789abcdef") != std::string::npos)) {
        error = "OZET 64 karakterlik onaltılık SHA-256 olmalı";
        return false;
    }
    return true;
}

} // namespace Kplugin
