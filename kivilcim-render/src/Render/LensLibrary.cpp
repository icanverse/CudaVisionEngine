#include "Render/LensLibrary.h"

#include "Platform/Resources.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string_view>

namespace Krender {

namespace {

using Lens = LensLibrary::Lens;
using Camera = LensLibrary::Camera;
using Attributes = std::map<std::string, std::string, std::less<>>;

constexpr std::uintmax_t MAX_FILE_BYTES = 16u << 20;
constexpr float DEFAULT_DISTANCE = 1000.0f;        // bilinmeyen odak mesafesi: sonsuz sayılır
constexpr float CROP_TOLERANCE = 1.05f;

float parseFloat(const std::string& text) {
    float value = 0.0f;
    const char* begin = text.c_str();
    while (*begin == ' ' || *begin == '+') ++begin;
    std::from_chars(begin, text.c_str() + text.size(), value);
    return std::isfinite(value) ? value : 0.0f;
}

std::string decodeEntities(std::string_view text) {
    static constexpr std::pair<std::string_view, char> ENTITIES[] = {{"&amp;", '&'}, {"&lt;", '<'}, {"&gt;", '>'}, {"&quot;", '"'}, {"&apos;", '\''}};
    std::string result;
    for (std::size_t i = 0; i < text.size();) {
        bool replaced = false;
        if (text[i] == '&') {
            for (const auto& [name, value] : ENTITIES) {
                if (text.substr(i, name.size()) != name) continue;
                result += value;
                i += name.size();
                replaced = true;
                break;
            }
        }
        if (!replaced) result += text[i++];
    }
    const std::size_t first = result.find_first_not_of(" \t\r\n");
    return first == std::string::npos ? std::string() : result.substr(first, result.find_last_not_of(" \t\r\n") - first + 1);
}

// Veritabanının kullandığı XML alt kümesi: öğe, öznitelik, metin; açıklama ve bildirim atlanır.
template <typename Open, typename Close>
void scanXml(std::string_view text, const Open& open, const Close& close) {
    std::size_t at = 0;
    while ((at = text.find('<', at)) != std::string_view::npos) {
        if (text.substr(at, 4) == "<!--") {
            at = text.find("-->", at);
            if (at == std::string_view::npos) return;
            at += 3;
            continue;
        }
        const std::size_t end = text.find('>', at);
        if (end == std::string_view::npos) return;
        std::string_view tag = text.substr(at + 1, end - at - 1);
        at = end + 1;
        if (tag.empty() || tag[0] == '?' || tag[0] == '!') continue;
        if (tag[0] == '/') {
            close(std::string(tag.substr(1)));
            continue;
        }
        const bool selfClosing = tag.back() == '/';
        if (selfClosing) tag.remove_suffix(1);
        const std::size_t nameEnd = std::min(tag.find_first_of(" \t\r\n"), tag.size());
        const std::string name(tag.substr(0, nameEnd));
        Attributes attributes;
        std::size_t i = nameEnd;
        while (true) {
            const std::size_t equals = tag.find('=', i);
            if (equals == std::string_view::npos) break;
            const std::size_t quote = tag.find_first_of("\"'", equals);
            if (quote == std::string_view::npos) break;
            const std::size_t last = tag.find(tag[quote], quote + 1);
            if (last == std::string_view::npos) break;
            attributes[decodeEntities(tag.substr(i, equals - i))] = decodeEntities(tag.substr(quote + 1, last - quote - 1));
            i = last + 1;
        }
        const std::size_t next = std::min(text.find('<', at), text.size());
        open(name, attributes, selfClosing ? std::string() : decodeEntities(text.substr(at, next - at)));
        if (selfClosing) close(name);
    }
}

// "EF-S18-55mm f/3.5-5.6" → ef s 18 55 mm f 3.5 5.6 (harf / rakam sınırından bölünür).
std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    const auto isDigit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; };
    const auto flush = [&] {
        if (current.empty()) return;
        if (isDigit(current[0]) && current.find('.') != std::string::npos) {     // 2.80 = 2.8, 4.0 = 4
            while (current.back() == '0') current.pop_back();
            if (current.back() == '.') current.pop_back();
        }
        tokens.push_back(current);
        current.clear();
    };
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i])));
        const bool digit = isDigit(c);
        const bool point = c == '.' && !current.empty() && isDigit(current[0]) && i + 1 < text.size() && isDigit(text[i + 1]);
        if (!digit && !point && std::isalpha(static_cast<unsigned char>(c)) == 0) {
            flush();
            continue;
        }
        if (!current.empty() && isDigit(current[0]) != (digit || point)) flush();
        current += c;
    }
    flush();
    return tokens;
}

struct Database {
    std::vector<Camera> cameras;
    std::vector<Lens> lenses;
    std::map<std::string, std::vector<std::string>> compatible;    // yuva → takılabilen başka yuvalar

    Database() {
        const std::filesystem::path folder = Kcore::Resources::path("lensfun");
        std::error_code code;
        for (std::filesystem::directory_iterator it(folder, code), end; !code && it != end; it.increment(code)) {
            if (it->path().extension() != ".xml" || it->file_size(code) > MAX_FILE_BYTES) continue;
            std::ifstream file(it->path(), std::ios::binary);
            const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            read(text);
        }
        std::sort(lenses.begin(), lenses.end(), [](const Lens& a, const Lens& b) { return a.id < b.id; });
        std::cout << "[Lens] " << lenses.size() << " lens, " << cameras.size() << " makine okundu.\n";
    }

    void read(const std::string& text) {
        Camera camera;
        Lens lens;
        std::string mount, block;
        std::vector<std::string> compat;
        const auto open = [&](const std::string& name, const Attributes& attributes, const std::string& value) {
            const auto number = [&](const char* key, float fallback = 0.0f) {
                const auto it = attributes.find(key);
                return it == attributes.end() ? fallback : parseFloat(it->second);
            };
            const bool original = attributes.find("lang") == attributes.end();
            if (name == "camera" || name == "lens" || name == "mount") {
                if (name != "mount" || block.empty()) {
                    block = name;
                    if (name == "camera") camera = Camera{};
                    else if (name == "lens") lens = Lens{};
                    else { mount.clear(); compat.clear(); }
                    return;
                }
            }
            if (block == "mount") {
                if (name == "name" && original) mount = value;
                else if (name == "compat") compat.push_back(value);
            } else if (block == "camera") {
                if (name == "maker" && original) camera.maker = value;
                else if (name == "model" && original) camera.model = value;
                else if (name == "mount") camera.mount = value;
                else if (name == "cropfactor") camera.cropFactor = parseFloat(value);
            } else if (block == "lens") {
                if (name == "maker" && original) lens.maker = value;
                else if (name == "model" && original) lens.model = value;
                else if (name == "mount") lens.mounts.push_back(value);
                else if (name == "cropfactor") lens.cropFactor = parseFloat(value);
                else if (name == "aspect-ratio") {
                    const std::size_t colon = value.find(':');
                    const float ratio = colon == std::string::npos ? parseFloat(value)
                                                                   : parseFloat(value.substr(0, colon)) / std::max(parseFloat(value.substr(colon + 1)), 1.0e-3f);
                    if (ratio > 0.2f && ratio < 5.0f) lens.aspectRatio = std::max(ratio, 1.0f / ratio);
                } else if (name == "focal") {
                    lens.minFocal = number("min", number("value"));
                    lens.maxFocal = number("max", number("value"));
                } else if (name == "aperture") {
                    lens.minAperture = number("min", number("value"));
                } else if (name == "distortion") {
                    addDistortion(lens, attributes, number);
                } else if (name == "tca") {
                    const auto model = attributes.find("model");
                    if (model == attributes.end()) return;
                    if (model->second == "linear") lens.fringing.push_back({number("focal"), {number("kr", 1.0f), 0, 0}, {number("kb", 1.0f), 0, 0}});
                    else if (model->second == "poly3") {
                        lens.fringing.push_back({number("focal"), {number("vr", 1.0f), number("cr"), number("br")},
                                                 {number("vb", 1.0f), number("cb"), number("bb")}});
                    }
                } else if (name == "vignetting") {
                    lens.vignetting.push_back({number("focal"), number("aperture"), number("distance", DEFAULT_DISTANCE),
                                               {number("k1"), number("k2"), number("k3")}});
                }
            }
        };
        const auto close = [&](const std::string& name) {
            if (name != block) return;
            if (block == "camera" && !camera.model.empty() && camera.cropFactor > 0.0f) cameras.push_back(camera);
            else if (block == "mount" && !mount.empty()) compatible[mount] = compat;
            else if (block == "lens" && !lens.model.empty() && lens.cropFactor > 0.0f) {
                const auto byFocal = [](const auto& a, const auto& b) { return a.focal < b.focal; };
                std::sort(lens.distortion.begin(), lens.distortion.end(), byFocal);
                std::sort(lens.fringing.begin(), lens.fringing.end(), byFocal);
                if (lens.maxFocal <= 0.0f && !lens.distortion.empty()) {
                    lens.minFocal = lens.distortion.front().focal;
                    lens.maxFocal = lens.distortion.back().focal;
                }
                std::ostringstream id;
                id << lens.maker << '|' << lens.model << '|' << lens.cropFactor;
                lens.id = id.str();
                lenses.push_back(lens);
            }
            block.clear();
        };
        scanXml(text, open, close);
    }

    template <typename Number>
    static void addDistortion(Lens& lens, const Attributes& attributes, const Number& number) {
        const auto model = attributes.find("model");
        if (model == attributes.end()) return;
        LensLibrary::Distortion entry{number("focal"), {}};
        if (model->second == "ptlens") {
            const float a = number("a"), b = number("b"), c = number("c");
            entry.d[0] = 1.0f - a - b - c;
            entry.d[1] = c;
            entry.d[2] = b;
            entry.d[3] = a;
        } else if (model->second == "poly3") {
            entry.d[0] = 1.0f - number("k1");
            entry.d[2] = number("k1");
        } else if (model->second == "poly5") {
            entry.d[0] = 1.0f;
            entry.d[2] = number("k1");
            entry.d[4] = number("k2");
        } else {
            return;
        }
        lens.distortion.push_back(entry);
    }

    [[nodiscard]] bool fits(const Lens& lens, const Camera& camera) const {
        const auto has = [&](const std::string& mount) { return std::find(lens.mounts.begin(), lens.mounts.end(), mount) != lens.mounts.end(); };
        if (has(camera.mount)) return true;
        const auto it = compatible.find(camera.mount);
        return it != compatible.end() && std::any_of(it->second.begin(), it->second.end(), has);
    }
};

const Database& database() {
    static const Database instance;
    return instance;
}

// Ortak sözcük oranı (0-1). Sayılar (odak, diyafram) iki kat ağırlıklıdır; odak uzaklığı farklıysa 0.
float similarity(const std::vector<std::string>& wanted, const std::vector<std::string>& candidate, const Lens& lens) {
    const auto weight = [](const std::string& token) { return std::isdigit(static_cast<unsigned char>(token[0])) ? 2.0f : token == "mm" || token == "f" ? 0.0f : 1.0f; };
    const auto contains = [](const std::vector<std::string>& list, const std::string& token) { return std::find(list.begin(), list.end(), token) != list.end(); };
    for (const float focal : {lens.minFocal, lens.maxFocal}) {
        if (focal <= 0.0f) continue;
        std::ostringstream text;
        text << focal;
        if (contains(candidate, text.str()) && !contains(wanted, text.str())) return 0.0f;
    }
    float common = 0.0f, total = 0.0f;
    for (const std::string& token : wanted) {
        total += weight(token);
        if (contains(candidate, token)) common += 2.0f * weight(token);
    }
    for (const std::string& token : candidate) total += weight(token);
    return total > 0.0f ? common / total : 0.0f;
}

// Odak uzaklığına göre komşu iki ölçümün karışımı.
template <typename Entry, typename Mix>
void interpolate(const std::vector<Entry>& entries, float focal, const Mix& mix) {
    if (entries.empty()) return;
    const auto upper = std::find_if(entries.begin(), entries.end(), [&](const Entry& entry) { return entry.focal >= focal; });
    if (upper == entries.end()) mix(entries.back(), entries.back(), 0.0f);
    else if (upper == entries.begin()) mix(*upper, *upper, 0.0f);
    else {
        const Entry& low = *(upper - 1);
        mix(low, *upper, (focal - low.focal) / std::max(upper->focal - low.focal, 1.0e-4f));
    }
}

} // namespace

std::string LensLibrary::Lens::displayName() const {
    return model.find(maker) == 0 || maker.empty() ? model : maker + " " + model;
}

std::size_t LensLibrary::lensCount() { return database().lenses.size(); }

const Lens* LensLibrary::find(const std::string& id) {
    for (const Lens& lens : database().lenses) {
        if (lens.id == id) return &lens;
    }
    return nullptr;
}

LensLibrary::Match LensLibrary::match(const Shot& shot) {
    const Database& data = database();
    Match result;
    if (shot.focal > 0.0f && shot.focal35 > 0.0f) result.cropFactor = std::clamp(shot.focal35 / shot.focal, 0.5f, 20.0f);

    // Makine: model sözcükleri aynı olmalı ("NIKON D750" = "Nikon D750"; marka modelde yineleniyor olabilir).
    const auto modelTokens = [](const std::string& maker, const std::string& model) {
        std::vector<std::string> tokens = tokenize(model);
        const std::vector<std::string> makerTokens = tokenize(maker);
        std::erase_if(tokens, [&](const std::string& token) { return std::find(makerTokens.begin(), makerTokens.end(), token) != makerTokens.end(); });
        return tokens;
    };
    const std::vector<std::string> wantedModel = modelTokens(shot.cameraMaker, shot.cameraModel);
    const std::vector<std::string> wantedMaker = tokenize(shot.cameraMaker);
    if (!wantedModel.empty()) {
        for (const Camera& camera : data.cameras) {
            const std::vector<std::string> maker = tokenize(camera.maker);
            if (maker.empty() || std::find(wantedMaker.begin(), wantedMaker.end(), maker.front()) == wantedMaker.end()) continue;
            if (modelTokens(camera.maker, camera.model) != wantedModel) continue;
            result.camera = &camera;
            result.cropFactor = camera.cropFactor;
            break;
        }
    }

    const std::vector<std::string> wanted = tokenize(shot.lensModel);
    float best = 0.6f;
    for (const Lens& lens : data.lenses) {
        if (result.camera != nullptr && !data.fits(lens, *result.camera)) continue;
        if (lens.cropFactor > result.cropFactor * CROP_TOLERANCE) continue;        // ölçüm bu algılayıcının köşelerini kapsamaz
        float score = 0.0f;
        if (!wanted.empty()) score = similarity(wanted, tokenize(lens.displayName()), lens);
        // Değişmeyen lensli makine: yuvaya takılan tek lens.
        if (result.camera != nullptr && !result.camera->mount.empty() && std::islower(static_cast<unsigned char>(result.camera->mount[0]))) {
            score = std::max(score, 0.9f);
        }
        if (score <= 0.0f) continue;
        score -= 0.02f * std::fabs(lens.cropFactor - result.cropFactor);           // eşitlikte yakın algılayıcı
        if (score > best) {
            best = score;
            result.lens = &lens;
        }
    }
    return result;
}

std::vector<const Lens*> LensLibrary::search(const std::string& words, const Camera* camera, std::size_t limit) {
    const Database& data = database();
    const std::vector<std::string> tokens = tokenize(words);
    std::vector<const Lens*> result;
    for (const Lens& lens : data.lenses) {
        if (result.size() >= limit) break;
        if (camera != nullptr && (!data.fits(lens, *camera) || lens.cropFactor > camera->cropFactor * CROP_TOLERANCE)) continue;
        const std::vector<std::string> names = tokenize(lens.displayName());
        const bool matches = std::all_of(tokens.begin(), tokens.end(), [&](const std::string& token) {
            return std::any_of(names.begin(), names.end(), [&](const std::string& name) { return name.compare(0, token.size(), token) == 0; });
        });
        if (matches) result.push_back(&lens);
    }
    return result;
}

std::vector<std::pair<std::string, float>> LensLibrary::coefficients(const Lens& lens, float cropFactor, float focal, float aperture,
                                                                     float distance) {
    std::vector<std::pair<std::string, float>> result;
    for (const char* key : {"d0", "d1", "d2", "d3", "d4", "k0", "k1", "k2", "m0", "m1", "m2", "v1", "v2", "v3"}) result.emplace_back(key, 0.0f);
    const auto set = [&](std::size_t index, double value) { result[index].second = static_cast<float>(value); };
    if (cropFactor <= 0.0f) cropFactor = lens.cropFactor;
    if (focal <= 0.0f) focal = lens.minFocal;

    // Lensfun'da bozulma ve renk sapması yarıçapı kısa kenarın yarısına, köşe kararmasınınki yarım köşegene göredir
    // (ölçümün algılayıcısında). Kernel görüntünün yarım köşegenini 1 alır: katsayılar yarıçap oranının kuvvetleriyle çarpılır.
    const double sensor = lens.cropFactor / cropFactor;
    const double shortSide = sensor * std::sqrt(static_cast<double>(lens.aspectRatio) * lens.aspectRatio + 1.0);

    interpolate(lens.distortion, focal, [&](const Distortion& a, const Distortion& b, float t) {
        for (int i = 0; i < 5; ++i) {
            const double value = a.d[i] + (static_cast<double>(b.d[i]) - a.d[i]) * t;
            set(static_cast<std::size_t>(i), (value * std::pow(shortSide, i) - (i == 0 ? 1.0 : 0.0)) * 100.0);
        }
    });
    interpolate(lens.fringing, focal, [&](const Fringing& a, const Fringing& b, float t) {
        for (int i = 0; i < 3; ++i) {
            const double red = a.red[i] + (static_cast<double>(b.red[i]) - a.red[i]) * t;
            const double blue = a.blue[i] + (static_cast<double>(b.blue[i]) - a.blue[i]) * t;
            const double unit = i == 0 ? 1.0 : 0.0, power = std::pow(shortSide, i);
            set(static_cast<std::size_t>(5 + i), (red * power - unit) * 1000.0);
            set(static_cast<std::size_t>(8 + i), (blue * power - unit) * 1000.0);
        }
    });

    // Köşe kararması odak, diyafram ve mesafeye bağlıdır: ters uzaklık ağırlıklı ortalama. Diyafram bilinmiyorsa uygulanmaz.
    if (!lens.vignetting.empty() && aperture > 0.0f) {
        if (distance <= 0.0f) distance = DEFAULT_DISTANCE;
        const double range = std::max(lens.maxFocal - lens.minFocal, 1.0f);
        double sum[3] = {}, total = 0.0, nearest = 1.0e9;
        for (const Vignetting& entry : lens.vignetting) {
            if (entry.aperture <= 0.0f || entry.distance <= 0.0f) continue;
            const double df = (entry.focal - focal) / range;
            const double da = 4.0 / entry.aperture - 4.0 / aperture;
            const double dd = 0.1 / entry.distance - 0.1 / distance;
            const double gap = std::sqrt(df * df + da * da + dd * dd);
            nearest = std::min(nearest, gap);
            const double weight = 1.0 / std::pow(gap + 1.0e-4, 3.5);
            for (int i = 0; i < 3; ++i) sum[i] += entry.k[i] * weight;
            total += weight;
        }
        if (total > 0.0 && nearest < 1.0) {
            for (int i = 0; i < 3; ++i) set(static_cast<std::size_t>(11 + i), sum[i] / total * std::pow(sensor, 2 * (i + 1)));
        }
    }
    return result;
}

} // namespace Krender
