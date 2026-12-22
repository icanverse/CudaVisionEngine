#include "Plugin/UiContributionRegistry.h"

#include "Plugin/PluginRegistry.h"

#include <algorithm>
#include <cctype>
#include <mutex>
#include <system_error>

namespace Kplugin {

namespace {

struct UiState {
    std::mutex mutex;
    std::vector<UiItem> items;
};

UiState& state() {
    static UiState instance;
    return instance;
}

bool endsWith(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool isValidIconName(const std::string& name) {
    return !name.empty() && std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    });
}

bool isNumber(const std::string& text) {
    float value = 0.0f;
    return parseNumber(text, value);
}

// Arayüz katkıları betikteki işlemleri çağırır: yalnızca betik kademesi (ve yerleşik yerel eklentiler).
bool tierAllows(const PluginInfo& plugin, std::string& error) {
    if (plugin.manifest.tier == Tier::SCRIPT) return true;
    if (plugin.manifest.tier == Tier::NATIVE && plugin.origin == Origin::BUILTIN) return true;
    error = "arayüz katkıları yalnızca betik kademesinde (KADEME betik)";
    return false;
}

bool readIcon(const PluginInfo& plugin, const std::string& token, UiItem& item, std::string& error) {
    if (endsWith(token, ".png")) {
        if (!isSafeRelativePath(token)) {
            error = "ikon paketin içinde göreli bir yol olmalı: " + token;
            return false;
        }
        const std::filesystem::path file = plugin.file(token);
        std::error_code code;
        if (!plugin.folder.empty() && !std::filesystem::is_regular_file(file, code)) {
            error = "ikon bulunamadı: " + token;
            return false;
        }
        const std::u8string text = file.u8string();
        item.iconFile.assign(text.begin(), text.end());
        return true;
    }
    if (!isValidIconName(token)) {
        error = "ikon bir .png yolu ya da yerleşik ikon adı olmalı: " + token;
        return false;
    }
    item.iconName = token;
    return true;
}

bool readProcedure(const std::string& token, std::string& out, std::string& error) {
    if (!UiContributionRegistry::isValidProcedureName(token)) {
        error = "geçersiz işlem adı '" + token + "' (harf ya da _ ile başlar; harf, rakam, _)";
        return false;
    }
    out = token;
    return true;
}

// Başlık satırı: <yerel> <ara değerler...> "Ad" ["Name"] <işlem>. fixed: yerel kimlikten sonraki sabit değer sayısı.
bool readHeader(const PluginInfo& plugin, const Contribution& contribution, std::size_t fixed, bool hasProcedure,
                UiItem& item, std::string& error) {
    const std::vector<std::string>& args = contribution.arguments;
    const std::size_t minimum = 1 + fixed + 1 + (hasProcedure ? 1 : 0);
    if (args.size() < minimum || args.size() > minimum + 1) return false;
    if (!isValidLocalId(args[0])) {
        error = "geçersiz kimlik '" + args[0] + "' (küçük harf, rakam, _)";
        return false;
    }
    item.pluginId = plugin.manifest.id;
    item.id = plugin.manifest.id + "/" + args[0];
    const std::size_t nameAt = 1 + fixed;
    item.nameTr = args[nameAt];
    const std::size_t end = hasProcedure ? args.size() - 1 : args.size();
    if (end - nameAt == 2) item.nameEn = args[nameAt + 1];
    if (hasProcedure && !readProcedure(args.back(), item.procedure, error)) return false;
    return true;
}

bool usage(const std::string& format, std::string& error) {
    error = "biçim: " + format;
    return false;
}

// Denetim satırı: <TÜR> <k> "Ad" ["Name"] <sayılar...> [anahtar=değer ...]
bool readControl(const KvlcmLine& line, PanelControl& control, std::string& error) {
    const std::vector<std::string>& tokens = line.tokens;
    const std::string& kind = tokens.front();
    const std::string at = std::to_string(line.number) + ". satır: ";
    std::size_t numbers = 0;
    if (kind == "KAYDIRICI") {
        control.kind = ControlKind::SLIDER;
        numbers = 3;
    } else if (kind == "ANAHTAR") {
        control.kind = ControlKind::TOGGLE;
        numbers = 1;
    } else if (kind == "METIN") {
        control.kind = ControlKind::TEXT;
    } else if (kind == "DUGME") {
        control.kind = ControlKind::BUTTON;
    } else {
        error = at + "bilinmeyen panel denetimi '" + kind + "' (KAYDIRICI, ANAHTAR, METIN, DUGME)";
        return false;
    }
    if (tokens.size() < 3 || !isValidLocalId(tokens[1])) {
        error = at + kind + " <anahtar> \"Ad\" [\"Name\"] ...: anahtar küçük harf, rakam, _";
        return false;
    }
    control.key = tokens[1];

    std::size_t index = 2;
    std::vector<std::string> names;
    while (index < tokens.size() && tokens[index].find('=') == std::string::npos &&
           !(numbers > 0 && isNumber(tokens[index]))) {
        names.push_back(tokens[index++]);
    }
    if (names.empty() || names.size() > 2) {
        error = at + kind + " için bir ya da iki ad bekleniyor (\"Ad\" [\"Name\"])";
        return false;
    }
    control.nameTr = names[0];
    if (names.size() > 1) control.nameEn = names[1];

    std::vector<float> values;
    for (std::size_t i = 0; i < numbers; ++i, ++index) {
        float value = 0.0f;
        if (index >= tokens.size() || !parseNumber(tokens[index], value)) {
            error = at + kind + (numbers == 3 ? " için <varsayılan> <en az> <en çok> sayıları bekleniyor"
                                              : " için 0 ya da 1 bekleniyor");
            return false;
        }
        values.push_back(value);
    }
    if (control.kind == ControlKind::SLIDER) {
        control.defaultNumber = values[0];
        control.minimum = values[1];
        control.maximum = values[2];
        if (!(control.minimum < control.maximum) || control.defaultNumber < control.minimum ||
            control.defaultNumber > control.maximum) {
            error = at + "KAYDIRICI: en az < en çok olmalı ve varsayılan aralıkta kalmalı";
            return false;
        }
    } else if (control.kind == ControlKind::TOGGLE) {
        if (values[0] != 0.0f && values[0] != 1.0f) {
            error = at + "ANAHTAR varsayılanı 0 ya da 1 olmalı";
            return false;
        }
        control.defaultNumber = values[0];
    }

    for (; index < tokens.size(); ++index) {
        std::string key;
        std::string value;
        if (!splitKeyValue(tokens[index], key, value)) {
            error = at + "fazla değer '" + tokens[index] + "' (isteğe bağlı parçalar anahtar=değer: islem=, bicim=, varsayilan=)";
            return false;
        }
        if (key == "islem") {
            if (!readProcedure(value, control.procedure, error)) {
                error = at + error;
                return false;
            }
        } else if (key == "bicim" && control.kind == ControlKind::SLIDER) {
            if (value.find('%') == std::string::npos) {
                error = at + "bicim bir printf biçimi olmalı (ör. %.2f)";
                return false;
            }
            control.format = value;
        } else if (key == "varsayilan" && control.kind == ControlKind::TEXT) {
            control.defaultText = value;
        } else {
            error = at + kind + " için bilinmeyen '" + key + "='";
            return false;
        }
    }
    if (control.kind == ControlKind::BUTTON && control.procedure.empty()) {
        error = at + "DUGME için islem=<işlem> gerekli";
        return false;
    }
    return true;
}

bool add(UiItem item, std::string& error) {
    UiState& ui = state();
    std::lock_guard lock(ui.mutex);
    if (std::any_of(ui.items.begin(), ui.items.end(), [&](const UiItem& other) { return other.id == item.id; })) {
        error = "aynı arayüz kimliği iki kez: " + item.id.substr(item.pluginId.size() + 1);
        return false;
    }
    ui.items.push_back(std::move(item));
    return true;
}

bool applyMenu(const PluginInfo& plugin, const Contribution& contribution, std::string& error) {
    const char* format = "MENU <kimlik> <dosya|duzen|katmanlar|filtreler|araclar> \"Ad\" [\"Name\"] <işlem>";
    if (!tierAllows(plugin, error)) return false;
    UiItem item;
    item.point = UiPoint::MENU;
    if (!readHeader(plugin, contribution, 1, true, item, error)) return error.empty() ? usage(format, error) : false;
    const std::string& slot = contribution.arguments[1];
    if (slot == "dosya") item.menu = MenuSlot::FILE;
    else if (slot == "duzen") item.menu = MenuSlot::EDIT;
    else if (slot == "katmanlar") item.menu = MenuSlot::LAYERS;
    else if (slot == "filtreler") item.menu = MenuSlot::FILTERS;
    else if (slot == "araclar") item.menu = MenuSlot::TOOLS;
    else {
        error = "bilinmeyen menü '" + slot + "' (dosya, duzen, katmanlar, filtreler, araclar)";
        return false;
    }
    return add(std::move(item), error);
}

bool applyIconItem(const PluginInfo& plugin, const Contribution& contribution, UiPoint point, const char* format,
                   std::string& error) {
    if (!tierAllows(plugin, error)) return false;
    UiItem item;
    item.point = point;
    if (!readHeader(plugin, contribution, 1, true, item, error)) return error.empty() ? usage(format, error) : false;
    if (!readIcon(plugin, contribution.arguments[1], item, error)) return false;
    return add(std::move(item), error);
}

bool applyBottomBar(const PluginInfo& plugin, const Contribution& contribution, std::string& error) {
    return applyIconItem(plugin, contribution, UiPoint::BOTTOM_BAR, "ALT_BAR <kimlik> <ikon> \"İpucu\" [\"Tooltip\"] <işlem>",
                         error);
}

bool applyBetweenPages(const PluginInfo& plugin, const Contribution& contribution, std::string& error) {
    return applyIconItem(plugin, contribution, UiPoint::BETWEEN_PAGES, "SAYFA_ARASI <kimlik> <ikon> \"Ad\" [\"Name\"] <işlem>",
                         error);
}

bool applyExport(const PluginInfo& plugin, const Contribution& contribution, std::string& error) {
    const char* format = "DISA_AKTAR <kimlik> <uzantı> \"Ad\" [\"Name\"] <işlem>";
    if (!tierAllows(plugin, error)) return false;
    UiItem item;
    item.point = UiPoint::EXPORT;
    if (!readHeader(plugin, contribution, 1, true, item, error)) return error.empty() ? usage(format, error) : false;
    std::string extension = contribution.arguments[1];
    if (!extension.empty() && extension.front() == '.') extension.erase(0, 1);
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (extension.empty() || extension.size() > 12 || !isValidLocalId(extension)) {
        error = "geçersiz uzantı '" + contribution.arguments[1] + "' (ör. gif)";
        return false;
    }
    item.extension = extension;
    return add(std::move(item), error);
}

bool applyPanel(const PluginInfo& plugin, const Contribution& contribution, std::string& error) {
    const char* format = "PANEL <kimlik> \"Başlık\" [\"Title\"] ... SON";
    if (!tierAllows(plugin, error)) return false;
    UiItem item;
    item.point = UiPoint::PANEL;
    if (!readHeader(plugin, contribution, 0, false, item, error)) return error.empty() ? usage(format, error) : false;
    if (contribution.body.empty()) {
        error = "PANEL en az bir denetim içermeli (KAYDIRICI, ANAHTAR, METIN, DUGME)";
        return false;
    }
    for (const KvlcmLine& line : contribution.body) {
        PanelControl control;
        if (!readControl(line, control, error)) return false;
        if (std::any_of(item.controls.begin(), item.controls.end(), [&](const PanelControl& other) { return other.key == control.key; })) {
            error = std::to_string(line.number) + ". satır: aynı denetim anahtarı iki kez: " + control.key;
            return false;
        }
        item.controls.push_back(std::move(control));
    }
    return add(std::move(item), error);
}

void revertItem(const PluginInfo& plugin, const Contribution& contribution) {
    if (contribution.arguments.empty()) return;
    const std::string id = plugin.manifest.id + "/" + contribution.arguments[0];
    UiState& ui = state();
    std::lock_guard lock(ui.mutex);
    std::erase_if(ui.items, [&](const UiItem& item) { return item.id == id; });
}

} // namespace

void UiContributionRegistry::install() {
    PluginRegistry::registerHandler(UiPoints::MENU, {applyMenu, revertItem});
    PluginRegistry::registerHandler(UiPoints::BOTTOM_BAR, {applyBottomBar, revertItem});
    PluginRegistry::registerHandler(UiPoints::PANEL, {applyPanel, revertItem});
    PluginRegistry::registerHandler(UiPoints::BETWEEN_PAGES, {applyBetweenPages, revertItem});
    PluginRegistry::registerHandler(UiPoints::EXPORT, {applyExport, revertItem});
}

std::vector<UiItem> UiContributionRegistry::all() {
    UiState& ui = state();
    std::lock_guard lock(ui.mutex);
    return ui.items;
}

std::vector<UiItem> UiContributionRegistry::ofPoint(UiPoint point) {
    UiState& ui = state();
    std::lock_guard lock(ui.mutex);
    std::vector<UiItem> result;
    for (const UiItem& item : ui.items) {
        if (item.point == point) result.push_back(item);
    }
    return result;
}

bool UiContributionRegistry::isValidProcedureName(const std::string& name) {
    if (name.empty()) return false;
    const auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
    if (!letter(name.front())) return false;
    return std::all_of(name.begin(), name.end(), [&](char c) { return letter(c) || (c >= '0' && c <= '9'); });
}

} // namespace Kplugin
