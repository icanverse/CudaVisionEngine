#include "Plugin/ScriptHost.h"
#include "Plugin/KvlcmText.h"
#include "Plugin/PluginRegistry.h"
#include "Plugin/UiContributionRegistry.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

namespace Kplugin {

namespace {

namespace fs = std::filesystem;

constexpr const char* SETTINGS_HEADER = "KVLCM_EKLENTI_AYARLARI";
constexpr std::size_t MAX_MESSAGES = 200;

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

fs::path fromUtf8(const std::string& text) {
    return fs::path(std::u8string(text.begin(), text.end()));
}

std::string toUtf8(const fs::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

// İzin listesinde karşılaştırma için: mutlak, sadeleştirilmiş, Windows'ta küçük harf.
std::string pathKey(const std::string& pathUtf8) {
    std::error_code code;
    fs::path path = fs::absolute(fromUtf8(pathUtf8), code).lexically_normal();
    path.make_preferred();
    std::string key = toUtf8(path);
#ifdef _WIN32
    for (char& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
#endif
    return key;
}

bool isValidKey(const std::string& key) {
    if (key.empty() || key.size() > 64) return false;
    return std::all_of(key.begin(), key.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-';
    });
}

struct Task {
    enum class Kind { LOAD, CALL, FIRE };
    Kind kind = Kind::FIRE;
    std::string name;
    std::vector<Kscript::ScriptArgument> arguments;
    std::vector<std::string> allowed;
};

struct PendingChange {
    DocumentChange change;
    std::promise<ChangeResult> promise;
    bool waited = true;
};

struct Setting {
    double number = 0.0;
    std::string text;
    bool isText = false;
};

// Eklenti betiklerinde resim komutları yok: belge komutları ve ayarlar içindir.
class NoImages final : public Kscript::ImageBackend {
public:
    Kscript::ImageHandle load(const std::string&, std::string& error) override { return refuse(error); }
    bool save(Kscript::ImageHandle, const std::string&, const std::string&, int, const std::string&, std::string& error) override {
        refuse(error);
        return false;
    }
    Kscript::ImageHandle copy(Kscript::ImageHandle) override { return Kscript::NO_IMAGE; }
    void release(Kscript::ImageHandle) override {}
    Kscript::ImageHandle apply(Kscript::CommandId, Kscript::ImageHandle, const Kscript::CallArguments&, std::string& error) override {
        return refuse(error);
    }
    bool composeText(Kscript::ImageHandle, const Kscript::TextSpec&, const std::vector<Kscript::LayerTransformStep>&, std::string& error) override {
        refuse(error);
        return false;
    }
    bool illuminate(Kscript::ImageHandle, const Kscript::DepthSpec&, const std::vector<Kscript::LightSpec>&,
                    const Kscript::IlluminateSettings&, std::string& error) override {
        refuse(error);
        return false;
    }
    Kscript::ImageHandle depthToImage(const Kscript::DepthSpec&, Kscript::ImageHandle, std::string& error) override { return refuse(error); }

private:
    static Kscript::ImageHandle refuse(std::string& error) {
        error = "eklenti betiklerinde resim komutları kullanılamaz";
        return Kscript::NO_IMAGE;
    }
};

struct Runtime {
    PluginInfo info;
    std::string name;

    std::thread thread;
    std::mutex mutex;                  // tasks, quit
    std::condition_variable wake;
    std::deque<Task> tasks;
    bool quit = false;

    std::atomic<bool> loaded{false};
    std::atomic<bool> dead{false};     // yükleme hatası ya da yanıt vermiyor: görev almaz
    std::atomic<bool> busy{false};
    std::atomic<bool> waiting{false};  // ana iş parçacığını bekliyor (süreye sayılmaz)
    std::atomic<bool> cancel{false};
    std::atomic<bool> timedOut{false};
    std::atomic<double> started{0.0};
    bool reportedStuck = false;        // ana iş parçacığı

    // Yalnızca betik iş parçacığı:
    DocumentSnapshot view;
    std::set<std::string> allowedRead;
    std::set<std::string> allowedWrite;
    std::set<std::string> callAllowed;   // yalnızca çalışan çağrı için
};

struct HostState {
    std::mutex mutex;   // changes, snapshot, messages, settings, failures, stopping
    HostCallbacks callbacks;
    std::vector<std::unique_ptr<Runtime>> runtimes;
    std::deque<std::shared_ptr<PendingChange>> changes;
    DocumentSnapshot snapshot;
    std::vector<ScriptMessage> messages;
    std::map<std::string, std::map<std::string, Setting>> settings;
    std::set<std::string> settingsLoaded;
    std::vector<std::pair<std::string, std::string>> failures;   // (kimlik, ileti)
    bool running = false;
    bool stopping = false;
    double timeout = 5.0;
};

HostState& host() {
    static HostState state;
    return state;
}

void pushMessage(ScriptMessage::Kind kind, const Runtime& runtime, const std::string& text) {
    HostState& h = host();
    std::lock_guard lock(h.mutex);
    if (h.messages.size() >= MAX_MESSAGES) h.messages.erase(h.messages.begin());
    h.messages.push_back({kind, runtime.info.manifest.id, runtime.name, text});
}

DocumentSnapshot currentSnapshot() {
    HostState& h = host();
    std::lock_guard lock(h.mutex);
    return h.snapshot;
}

// --------------------------------------------------------------------- ayarlar (h.mutex tutulurken)

fs::path settingsFile(const std::string& pluginId) {
    return PluginRegistry::userFolder() / "eklenti_ayarlari" / fromUtf8(pluginId + ".kvlcm");
}

std::map<std::string, Setting>& settingsOf(HostState& h, const std::string& pluginId) {
    std::map<std::string, Setting>& values = h.settings[pluginId];
    if (!h.settingsLoaded.insert(pluginId).second) return values;

    // Panel denetimlerinin varsayılanları
    for (const UiItem& item : UiContributionRegistry::all()) {
        if (item.pluginId != pluginId) continue;
        for (const PanelControl& control : item.controls) {
            if (control.kind == ControlKind::BUTTON || control.key.empty()) continue;
            Setting setting;
            setting.isText = control.kind == ControlKind::TEXT;
            setting.number = control.defaultNumber;
            setting.text = control.defaultText;
            values[control.key] = setting;
        }
    }
    // Kayıtlı değerler
    std::ifstream in(settingsFile(pluginId), std::ios::binary);
    if (!in) return values;
    std::stringstream buffer;
    buffer << in.rdbuf();
    std::vector<KvlcmLine> lines;
    std::string error;
    if (!parseKvlcmLines(buffer.str(), lines, error)) return values;
    for (const KvlcmLine& line : lines) {
        if (line.tokens.size() != 4 || line.tokens[0] != "AYAR" || !isValidKey(line.tokens[1])) continue;
        Setting setting;
        if (line.tokens[2] == "yazi") {
            setting.isText = true;
            setting.text = line.tokens[3];
        } else if (line.tokens[2] == "sayi") {
            float number = 0.0f;
            if (!parseNumber(line.tokens[3], number)) continue;
            setting.number = std::strtod(line.tokens[3].c_str(), nullptr);
        } else {
            continue;
        }
        values[line.tokens[1]] = setting;
    }
    return values;
}

void saveSettings(const std::string& pluginId, const std::map<std::string, Setting>& values) {
    const fs::path file = settingsFile(pluginId);
    std::error_code code;
    fs::create_directories(file.parent_path(), code);
    std::string text = std::string(SETTINGS_HEADER) + " 1\n";
    for (const auto& [key, setting] : values) {
        if (setting.isText) {
            text += "AYAR " + key + " yazi " + quoteKvlcm(setting.text) + "\n";
        } else {
            char number[40];
            // En kısa gösterim (0.67 → "0.67"); geri okununca aynı sayı çıkar.
            const auto written = std::to_chars(number, number + sizeof(number) - 1, setting.number);
            *written.ptr = '\0';
            text += "AYAR " + key + " sayi " + number + "\n";
        }
    }
    const fs::path temporary = fs::path(file).concat(".yeni");
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) return;
        out << text;
    }
    fs::rename(temporary, file, code);
}

// --------------------------------------------------------------------- olaylar ve görevler

bool enqueue(Runtime& runtime, Task task) {
    if (runtime.dead) return false;
    {
        std::lock_guard lock(runtime.mutex);
        if (runtime.quit) return false;
        runtime.tasks.push_back(std::move(task));
    }
    runtime.wake.notify_one();
    return true;
}

void fireAll(const std::string& event, const std::vector<Kscript::ScriptArgument>& arguments, const std::string& except) {
    for (auto& runtime : host().runtimes) {
        if (runtime->info.manifest.id == except) continue;
        Task task;
        task.kind = Task::Kind::FIRE;
        task.name = event;
        task.arguments = arguments;
        enqueue(*runtime, std::move(task));
    }
}

// Belge değişikliklerinden olaylar. except: değişikliği yapan eklenti (kendine olay dönmez).
void dispatchDifference(const DocumentSnapshot& before, const DocumentSnapshot& after, const std::string& except) {
    if (!after.open) return;
    if (!before.open || before.documentId != after.documentId) {
        fireAll("acildi", {}, except);
        return;
    }
    for (const auto& [id, name] : after.pages) {
        const bool known = std::any_of(before.pages.begin(), before.pages.end(), [id = id](const auto& page) { return page.first == id; });
        if (!known) fireAll("sayfaEklendi", {Kscript::ScriptArgument::ofPage(id)}, except);
    }
    if (after.activePageId != before.activePageId && after.activePageId >= 0) {
        fireAll("sayfaDegisti", {Kscript::ScriptArgument::ofPage(after.activePageId)}, except);
    }
    // Gösterim olayları isteyen eklentiye de gelir: gösterim istekten sonraki karede başlar, bitişi de aynı yoldan duyulsun.
    if (after.showing != before.showing) fireAll(after.showing ? "gosterimBasladi" : "gosterimBitti", {}, {});
}

// --------------------------------------------------------------------- belge köprüsü (betik iş parçacığı)

ChangeResult request(Runtime& runtime, DocumentChange change, bool wait = true) {
    change.pluginId = runtime.info.manifest.id;
    change.pluginName = runtime.name;
    auto pending = std::make_shared<PendingChange>();
    pending->change = std::move(change);
    pending->waited = wait;
    std::future<ChangeResult> future = pending->promise.get_future();
    HostState& h = host();
    {
        std::lock_guard lock(h.mutex);
        if (h.stopping || !h.running) return {false, "uygulama kapanıyor", -1, {}};
        h.changes.push_back(pending);
    }
    if (!wait) return {};
    runtime.waiting = true;
    const double before = now();
    ChangeResult result = future.get();
    runtime.started = runtime.started.load() + (now() - before);
    runtime.waiting = false;
    runtime.view = currentSnapshot();
    return result;
}

class Bridge final : public Kscript::DocumentBackend {
public:
    explicit Bridge(Runtime& owner) : runtime(owner) {}

    int pageCount() override { return runtime.view.open ? static_cast<int>(runtime.view.pages.size()) : 0; }
    int activePageId() override { return runtime.view.open ? runtime.view.activePageId : -1; }
    int pageIdAt(int number) override {
        if (number < 1 || number > pageCount()) return -1;
        return runtime.view.pages[number - 1].first;
    }
    int pageNumber(int pageId) override {
        for (std::size_t i = 0; i < runtime.view.pages.size(); ++i) {
            if (runtime.view.pages[i].first == pageId) return static_cast<int>(i) + 1;
        }
        return 0;
    }
    std::string pageName(int pageId) override {
        for (const auto& [id, name] : runtime.view.pages) {
            if (id == pageId) return name;
        }
        return {};
    }

    int addPage(const std::string& imagePathUtf8, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::ADD_PAGE;
        change.text = imagePathUtf8;
        const ChangeResult result = request(runtime, std::move(change));
        if (!result.ok) {
            error = result.error;
            return -1;
        }
        return result.pageId;
    }
    bool goTo(int number, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::GO_TO;
        change.number = number;
        return finish(request(runtime, std::move(change)), error);
    }
    bool movePage(int pageId, int number, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::MOVE_PAGE;
        change.pageId = pageId;
        change.number = number;
        return finish(request(runtime, std::move(change)), error);
    }
    bool renamePage(int pageId, const std::string& name, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::RENAME_PAGE;
        change.pageId = pageId;
        change.text = name;
        return finish(request(runtime, std::move(change)), error);
    }
    bool exportDocument(const std::string& pathUtf8, const std::string& format, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::EXPORT;
        change.text = pathUtf8;
        change.extra = format;
        return finish(request(runtime, std::move(change)), error);
    }

    bool startShow(int number, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::SHOW_START;
        change.number = number;
        return finish(request(runtime, std::move(change)), error);
    }
    bool stopShow(std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::SHOW_STOP;
        return finish(request(runtime, std::move(change)), error);
    }
    bool showing() override { return runtime.view.open && runtime.view.showing; }
    bool setMusic(const std::string& pathUtf8, double volume, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::MUSIC;
        change.text = pathUtf8;
        change.value = volume;
        return finish(request(runtime, std::move(change)), error);
    }
    bool setPageSound(int pageId, const std::string& pathUtf8, double volume, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::PAGE_SOUND;
        change.pageId = pageId;
        change.text = pathUtf8;
        change.value = volume;
        return finish(request(runtime, std::move(change)), error);
    }
    bool setAutoAdvance(double seconds, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::AUTO_ADVANCE;
        change.value = seconds;
        return finish(request(runtime, std::move(change)), error);
    }
    bool setSlideSize(int width, int height, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::SLIDE_SIZE;
        change.number = width;
        change.second = height;
        return finish(request(runtime, std::move(change)), error);
    }
    bool setTransition(int pageId, const std::string& id, double seconds, const std::string& direction, std::string& error) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::TRANSITION;
        change.pageId = pageId;
        change.text = id;
        change.value = seconds;
        change.extra = direction;
        return finish(request(runtime, std::move(change)), error);
    }
    std::string transitionId(int pageId) override {
        const auto found = runtime.view.transitions.find(pageId);
        return found != runtime.view.transitions.end() ? found->second : std::string();
    }

    bool readSetting(const std::string& key, double& number, std::string& text, bool& isText) override {
        return ScriptHost::readSetting(runtime.info.manifest.id, key, number, text, isText);
    }
    void writeSetting(const std::string& key, double number, const std::string& text, bool isText) override {
        if (!isValidKey(key)) {
            pushMessage(ScriptMessage::Kind::ERROR, runtime, "Geçersiz ayar anahtarı: '" + key + "' (harf, rakam, _ . -)");
            return;
        }
        ScriptHost::writeSetting(runtime.info.manifest.id, key, number, text, isText, false);
    }
    void notify(const std::string& message) override {
        DocumentChange change;
        change.kind = DocumentChange::Kind::NOTIFY;
        change.text = message;
        request(runtime, std::move(change), false);
    }
    std::string pickFile(const std::string& title, const std::string& extensions, bool save) override {
        DocumentChange change;
        change.kind = save ? DocumentChange::Kind::PICK_SAVE : DocumentChange::Kind::PICK_OPEN;
        change.text = title;
        change.extra = extensions;
        const ChangeResult result = request(runtime, std::move(change));
        if (!result.ok || result.text.empty()) return {};
        // Seçilen dosya bu eklentiye izinli olur (kaydetme yeri okunabilir de).
        runtime.allowedRead.insert(pathKey(result.text));
        if (save) runtime.allowedWrite.insert(pathKey(result.text));
        return result.text;
    }

private:
    Runtime& runtime;

    static bool finish(const ChangeResult& result, std::string& error) {
        if (!result.ok) error = result.error;
        return result.ok;
    }
};

bool resolvePath(Runtime& runtime, const std::string& path, bool write, std::string& resolved, std::string& error) {
    if (path.empty()) {
        error = "Boş dosya yolu.";
        return false;
    }
    const fs::path candidate = fromUtf8(path);
    if (candidate.is_relative()) {
        if (write) {
            error = "Eklenti kendi klasörüne yazamaz: " + path;
            return false;
        }
        if (!isSafeRelativePath(path)) {
            error = "Geçersiz paket yolu: " + path;
            return false;
        }
        resolved = toUtf8(runtime.info.file(path));
        return true;
    }
    const std::string key = pathKey(path);
    const bool allowed = write ? (runtime.allowedWrite.count(key) > 0 || runtime.callAllowed.count(key) > 0)
                               : (runtime.allowedRead.count(key) > 0 || runtime.allowedWrite.count(key) > 0 ||
                                  runtime.callAllowed.count(key) > 0);
    if (!allowed) {
        error = std::string(write ? "Eklenti bu yere yazamaz" : "Eklenti bu dosyayı okuyamaz") +
                " (yalnızca kendi klasörü ve kullanıcının seçtiği dosyalar): " + path;
        return false;
    }
    resolved = path;
    return true;
}

std::string describeFailure(const Runtime& runtime, const Kscript::Interpreter::Result& result) {
    for (const Kscript::Diagnostic& diagnostic : result.diagnostics) {
        if (diagnostic.severity != Kscript::Severity::FAILURE) continue;
        // Konumu olan (betikteki) hatalar satırla: betik.kvlcm-betik:12: …
        if (diagnostic.range.length > 0 && !runtime.info.manifest.script.empty()) {
            return runtime.info.manifest.script + ":" + std::to_string(diagnostic.range.line + 1) + ": " + diagnostic.message;
        }
        return diagnostic.message;
    }
    return "bilinmeyen hata";
}

// Manifestteki arayüz öğelerinin işlemleri betikte var mı, parametre sayısı doğru mu.
std::string verifyProcedures(const Runtime& runtime, const Kscript::Interpreter& interpreter) {
    const auto check = [&](const std::string& procedure, int expected, const std::string& where) -> std::string {
        if (procedure.empty()) return {};
        const int count = interpreter.procedureParameterCount(procedure);
        if (count < 0) return "'" + procedure + "' işlemi betikte yok (" + where + ")";
        if (count != expected) {
            return "'" + procedure + "' " + std::to_string(expected) + " parametre almalı, " + std::to_string(count) + " alıyor (" +
                   where + ")";
        }
        return {};
    };
    for (const UiItem& item : UiContributionRegistry::all()) {
        if (item.pluginId != runtime.info.manifest.id) continue;
        int expected = 0;
        const char* point = "MENU";
        switch (item.point) {
            case UiPoint::MENU:          expected = 0; point = "MENU"; break;
            case UiPoint::BOTTOM_BAR:    expected = 0; point = "ALT_BAR"; break;
            case UiPoint::PANEL:         expected = 0; point = "PANEL"; break;
            case UiPoint::BETWEEN_PAGES: expected = 2; point = "SAYFA_ARASI"; break;   // (önceki, sonraki)
            case UiPoint::EXPORT:        expected = 1; point = "DISA_AKTAR"; break;    // (hedef yol)
        }
        std::string error = check(item.procedure, expected, std::string(point) + " " + item.id);
        if (!error.empty()) return error;
        for (const PanelControl& control : item.controls) {
            // Düğme parametresiz; diğer denetimler yeni değeri alır.
            error = check(control.procedure, control.kind == ControlKind::BUTTON ? 0 : 1, "PANEL " + item.id + " / " + control.key);
            if (!error.empty()) return error;
        }
    }
    return {};
}

bool readScript(const PluginInfo& info, std::string& text, std::string& error) {
    std::ifstream in(info.file(info.manifest.script), std::ios::binary);
    if (!in) {
        error = "betik dosyası okunamadı: " + info.manifest.script;
        return false;
    }
    std::stringstream buffer;
    buffer << in.rdbuf();
    text = buffer.str();
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF && static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }
    return true;
}

void workerLoop(Runtime& runtime) {
    Bridge bridge(runtime);
    NoImages images;
    Kscript::Interpreter::Callbacks callbacks;
    callbacks.print = [&runtime](const std::string& text) { pushMessage(ScriptMessage::Kind::LOG, runtime, text); };
    callbacks.cancelled = [&runtime] { return runtime.cancel.load(); };
    callbacks.resolvePath = [&runtime](const std::string& path, bool write, std::string& resolved, std::string& error) {
        return resolvePath(runtime, path, write, resolved, error);
    };
    Kscript::Interpreter interpreter(images, callbacks);
    interpreter.setDocument(&bridge);

    while (true) {
        Task task;
        {
            std::unique_lock lock(runtime.mutex);
            runtime.wake.wait(lock, [&runtime] { return runtime.quit || !runtime.tasks.empty(); });
            if (runtime.quit) break;
            task = std::move(runtime.tasks.front());
            runtime.tasks.pop_front();
            runtime.busy = true;   // kuyruk boşalırken idle() araya girmesin
        }
        if (runtime.dead || (task.kind != Task::Kind::LOAD && !runtime.loaded)) {
            runtime.busy = false;
            continue;
        }

        runtime.view = currentSnapshot();
        runtime.callAllowed.clear();
        for (const std::string& path : task.allowed) runtime.callAllowed.insert(pathKey(path));
        runtime.cancel = false;
        runtime.timedOut = false;
        runtime.started = now();

        Kscript::Interpreter::Result result;
        std::string label;
        switch (task.kind) {
            case Task::Kind::LOAD: {
                std::string text;
                std::string error;
                if (!readScript(runtime.info, text, error)) {
                    result.diagnostics.push_back({Kscript::Severity::FAILURE, {}, error});
                    break;
                }
                result = interpreter.load(text, Kscript::Language::TURKISH);
                if (result.success) {
                    const std::string missing = verifyProcedures(runtime, interpreter);
                    if (!missing.empty()) {
                        result.success = false;
                        result.diagnostics = {{Kscript::Severity::FAILURE, {}, missing}};
                    }
                }
                label = "yükleme";
                break;
            }
            case Task::Kind::CALL:
                result = interpreter.call(task.name, task.arguments);
                label = "'" + task.name + "' işlemi";
                break;
            case Task::Kind::FIRE:
                result = interpreter.fire(task.name, task.arguments);
                label = "'" + task.name + "' olayı";
                break;
        }
        runtime.busy = false;
        runtime.started = 0.0;
        runtime.callAllowed.clear();

        if (task.kind == Task::Kind::LOAD) {
            if (result.success) {
                runtime.loaded = true;
            } else {
                runtime.dead = true;
                const std::string message = runtime.timedOut ? "yükleme " + std::to_string(static_cast<int>(host().timeout)) +
                                                                   " sn içinde bitmedi"
                                                             : describeFailure(runtime, result);
                HostState& h = host();
                std::lock_guard lock(h.mutex);
                h.failures.emplace_back(runtime.info.manifest.id, message);
            }
            continue;
        }
        if (!result.success) {
            const std::string message = runtime.timedOut ? label + " " + std::to_string(static_cast<int>(host().timeout)) +
                                                               " sn içinde bitmedi, durduruldu."
                                                         : describeFailure(runtime, result);
            pushMessage(ScriptMessage::Kind::ERROR, runtime, message);
        }
    }
    interpreter.unload();
}

} // namespace

// =====================================================================

void ScriptHost::start(HostCallbacks callbacks) {
    HostState& h = host();
    if (h.running) return;
    h.callbacks = std::move(callbacks);
    {
        std::lock_guard lock(h.mutex);
        h.stopping = false;
        h.snapshot = DocumentSnapshot{};
    }
    h.running = true;
    for (const PluginInfo& info : PluginRegistry::plugins()) {
        if (info.status != Status::ACTIVE || info.manifest.tier != Tier::SCRIPT || info.folder.empty()) continue;
        auto runtime = std::make_unique<Runtime>();
        runtime->info = info;
        runtime->name = info.manifest.displayName();
        Task load;
        load.kind = Task::Kind::LOAD;
        runtime->tasks.push_back(std::move(load));
        Runtime& reference = *runtime;
        runtime->thread = std::thread([&reference] { workerLoop(reference); });
        h.runtimes.push_back(std::move(runtime));
    }
}

void ScriptHost::stop() {
    HostState& h = host();
    if (!h.running) return;
    {
        std::lock_guard lock(h.mutex);
        h.stopping = true;
        for (auto& pending : h.changes) pending->promise.set_value({false, "uygulama kapanıyor", -1, {}});
        h.changes.clear();
    }
    for (auto& runtime : h.runtimes) {
        {
            std::lock_guard lock(runtime->mutex);
            runtime->quit = true;
        }
        runtime->cancel = true;
        runtime->wake.notify_one();
    }
    for (auto& runtime : h.runtimes) {
        if (runtime->thread.joinable()) runtime->thread.join();
    }
    h.runtimes.clear();
    h.running = false;
    std::lock_guard lock(h.mutex);
    h.stopping = false;
    h.snapshot = DocumentSnapshot{};
}

bool ScriptHost::running() {
    return host().running;
}

void ScriptHost::update() {
    HostState& h = host();
    if (!h.running) return;

    // 1. Betiklerin istediği değişiklikler (geldikleri sırayla)
    std::deque<std::shared_ptr<PendingChange>> batch;
    {
        std::lock_guard lock(h.mutex);
        batch.swap(h.changes);
    }
    for (auto& pending : batch) {
        const DocumentSnapshot before = currentSnapshot();
        ChangeResult result = h.callbacks.apply ? h.callbacks.apply(pending->change) : ChangeResult{false, "belge yok", -1, {}};
        const DocumentSnapshot after = h.callbacks.snapshot ? h.callbacks.snapshot() : DocumentSnapshot{};
        {
            // Olaylardan önce: betik iş parçacığı görevi hemen alırsa yeni belgeyi görmeli.
            std::lock_guard lock(h.mutex);
            h.snapshot = after;
        }
        dispatchDifference(before, after, pending->change.pluginId);
        if (!result.ok && !pending->waited) {
            // Beklenmeyen istek (bildirim) başarısızsa ileti olarak düşer.
            std::lock_guard lock(h.mutex);
            h.messages.push_back({ScriptMessage::Kind::ERROR, pending->change.pluginId, pending->change.pluginName, result.error});
        }
        pending->promise.set_value(std::move(result));
    }

    // 2. Kullanıcının yaptığı değişiklikler: olaylar
    if (h.callbacks.snapshot) {
        const DocumentSnapshot current = h.callbacks.snapshot();
        const DocumentSnapshot previous = currentSnapshot();
        if (!(current == previous)) {
            {
                std::lock_guard lock(h.mutex);
                h.snapshot = current;
            }
            dispatchDifference(previous, current, {});
        }
    }

    // 3. Yükleme hataları
    std::vector<std::pair<std::string, std::string>> failures;
    {
        std::lock_guard lock(h.mutex);
        failures.swap(h.failures);
    }
    for (const auto& [id, message] : failures) {
        PluginRegistry::markFailed(id, message);
        for (auto& runtime : h.runtimes) {
            if (runtime->info.manifest.id == id) pushMessage(ScriptMessage::Kind::ERROR, *runtime, "Betik yüklenemedi: " + message);
        }
    }

    // 4. Süre denetimi
    const double time = now();
    for (auto& runtime : h.runtimes) {
        if (!runtime->busy || runtime->waiting) continue;
        const double started = runtime->started;
        if (started <= 0.0) continue;
        const double elapsed = time - started;
        if (elapsed > h.timeout && !runtime->cancel) {
            runtime->timedOut = true;
            runtime->cancel = true;
        }
        // Durdurma isteğine rağmen sürüyorsa (tek bir uzun komut): eklenti hatalı sayılır, görev almaz.
        if (elapsed > h.timeout * 3.0 && !runtime->reportedStuck) {
            runtime->reportedStuck = true;
            runtime->dead = true;
            const std::string message = "betik yanıt vermiyor; eklenti durduruldu";
            PluginRegistry::markFailed(runtime->info.manifest.id, message);
            pushMessage(ScriptMessage::Kind::ERROR, *runtime, message);
        }
    }
}

void ScriptHost::documentSaved() {
    if (!host().running) return;
    fireAll("kaydedildi", {}, {});
}

bool ScriptHost::call(const std::string& pluginId, const std::string& procedure, std::vector<Kscript::ScriptArgument> arguments,
                      std::vector<std::string> allowedPaths) {
    for (auto& runtime : host().runtimes) {
        if (runtime->info.manifest.id != pluginId) continue;
        if (!runtime->loaded || runtime->dead) return false;
        Task task;
        task.kind = Task::Kind::CALL;
        task.name = procedure;
        task.arguments = std::move(arguments);
        task.allowed = std::move(allowedPaths);
        return enqueue(*runtime, std::move(task));
    }
    return false;
}

bool ScriptHost::isLoaded(const std::string& pluginId) {
    for (auto& runtime : host().runtimes) {
        if (runtime->info.manifest.id == pluginId) return runtime->loaded && !runtime->dead;
    }
    return false;
}

bool ScriptHost::readSetting(const std::string& pluginId, const std::string& key, double& number, std::string& text, bool& isText) {
    if (!isValidKey(key)) return false;
    HostState& h = host();
    std::lock_guard lock(h.mutex);
    const std::map<std::string, Setting>& values = settingsOf(h, pluginId);
    const auto it = values.find(key);
    if (it == values.end()) return false;
    number = it->second.number;
    text = it->second.text;
    isText = it->second.isText;
    return true;
}

void ScriptHost::writeSetting(const std::string& pluginId, const std::string& key, double number, const std::string& text, bool isText,
                              bool fromUser) {
    if (!isValidKey(key)) return;
    HostState& h = host();
    {
        std::lock_guard lock(h.mutex);
        std::map<std::string, Setting>& values = settingsOf(h, pluginId);
        Setting& setting = values[key];
        setting.number = isText ? 0.0 : number;
        setting.text = isText ? text : std::string();
        setting.isText = isText;
        saveSettings(pluginId, values);
    }
    if (!fromUser) return;
    for (auto& runtime : h.runtimes) {
        if (runtime->info.manifest.id != pluginId) continue;
        Task task;
        task.kind = Task::Kind::FIRE;
        task.name = "ayarDegisti";
        task.arguments = {Kscript::ScriptArgument::ofText(key)};
        enqueue(*runtime, std::move(task));
    }
}

std::vector<ScriptMessage> ScriptHost::takeMessages() {
    HostState& h = host();
    std::lock_guard lock(h.mutex);
    std::vector<ScriptMessage> result;
    result.swap(h.messages);
    return result;
}

bool ScriptHost::idle() {
    HostState& h = host();
    // Önce işçiler, sonra kuyruklar: işçi mesajını bırakıp boşa düşerse mesaj ikinci adımda görülür.
    for (auto& runtime : h.runtimes) {
        if (runtime->busy) return false;
        std::lock_guard lock(runtime->mutex);
        if (!runtime->tasks.empty()) return false;
    }
    std::lock_guard lock(h.mutex);
    return h.changes.empty() && h.messages.empty();   // alınmamış mesaj da iş sayılır
}

void ScriptHost::setTimeoutSeconds(double seconds) {
    host().timeout = std::max(0.1, seconds);
}

} // namespace Kplugin
