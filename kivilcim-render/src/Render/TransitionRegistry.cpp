#include "Render/TransitionRegistry.h"

#include "ContributionParsing.h"
#include "KernelProgram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <mutex>
#include <optional>

namespace Krender {

namespace {

constexpr std::array DIRECTION_WORDS = {"sol", "sag", "yukari", "asagi"};

// PowerPoint'in standart geçişleri (p:transition alt öğeleri; fadeBlack = fade thruBlk).
constexpr std::array POWERPOINT_KINDS = {"fade", "fadeBlack", "push", "wipe", "cover", "pull", "dissolve",
                                         "circle", "zoom", "blinds", "checker", "split", "wedge", "wheel"};

// KvTransition'ın sunucu tarafındaki eşi (cihazdaki düzenle birebir).
struct KvTransitionHost {
    std::uint64_t from;
    std::uint64_t to;
    std::uint64_t out;
    int width;
    int height;
    float fromFrame[4];
    float fromSource[4];
    float toFrame[4];
    float toSource[4];
    float progress;
    float seconds;
    int direction;
};

struct RegistryState {
    std::mutex mutex;
    std::vector<std::unique_ptr<TransitionDefinition>> definitions;
    std::vector<std::unique_ptr<TransitionDefinition>> retired;   // yenilenenler: eski işaretçiler geçerli kalır
};

RegistryState& state() {
    static RegistryState instance;
    return instance;
}

bool renderFrame(KernelProgram& program, const TransitionFrame& frame, int parameterCount, const float* tables = nullptr) {
    if (frame.from == 0 || frame.to == 0 || frame.out == 0 || frame.width <= 0 || frame.height <= 0) return false;
    KvTransitionHost transition{};
    transition.from = frame.from;
    transition.to = frame.to;
    transition.out = frame.out;
    transition.width = frame.width;
    transition.height = frame.height;
    std::copy(std::begin(frame.fromFit.frame), std::end(frame.fromFit.frame), transition.fromFrame);
    std::copy(std::begin(frame.fromFit.source), std::end(frame.fromFit.source), transition.fromSource);
    std::copy(std::begin(frame.toFit.frame), std::end(frame.toFit.frame), transition.toFrame);
    std::copy(std::begin(frame.toFit.source), std::end(frame.toFit.source), transition.toSource);
    transition.progress = std::clamp(frame.progress, 0.0f, 1.0f);
    transition.seconds = frame.seconds;
    transition.direction = static_cast<int>(frame.direction);
    KvParamsHost params{};
    std::copy(frame.values.numbers.begin(), frame.values.numbers.end(), params.values);
    params.count = parameterCount;
    params.tables = tables;
    std::fill(std::begin(params.offsets), std::end(params.offsets), -1);
    void* arguments[] = {&transition, &params};
    return program.launch(frame.width, frame.height, arguments);
}

bool parseTransitionContribution(const Kplugin::PluginInfo& plugin, const Kplugin::Contribution& contribution,
                                 TransitionDefinition& definition, std::string& error) {
    const std::vector<std::string>& args = contribution.arguments;
    if (args.size() < 2 || args.size() > 3) {
        error = "biçim: GECIS <kimlik> \"Ad\" [\"Name\"]";
        return false;
    }
    if (plugin.manifest.tier != Kplugin::Tier::KERNEL) {
        error = "GECIS yalnızca çekirdek eklentisinde (KADEME cekirdek)";
        return false;
    }
    if (!Kplugin::isValidLocalId(args[0])) {
        error = "geçersiz geçiş kimliği '" + args[0] + "' (küçük harf, rakam, _)";
        return false;
    }

    definition.id = plugin.manifest.id + "/" + args[0];
    definition.nameTr = args[1];
    if (args.size() > 2) definition.nameEn = args[2];
    definition.pluginId = plugin.manifest.id;
    if (!plugin.manifest.icon.empty()) definition.iconFile = ContributionParsing::packageFile(plugin, plugin.manifest.icon);

    std::string sourcePath;
    std::string entry;
    for (const Kplugin::KvlcmLine& line : contribution.body) {
        const std::string& word = line.tokens.front();
        const std::size_t count = line.tokens.size();
        const std::string where = std::to_string(line.number) + ". satır: ";
        if (word == "ACIKLAMA" && (count == 2 || count == 3)) {
            definition.descriptionTr = line.tokens[1];
            if (count == 3) definition.descriptionEn = line.tokens[2];
        } else if (word == "KAYNAK" && count == 2) {
            sourcePath = line.tokens[1];
        } else if (word == "GIRIS" && count == 2) {
            entry = line.tokens[1];
        } else if (word == "YONLU" && count == 1) {
            definition.directional = true;
        } else if (word == "SURE" && count == 2) {
            if (!Kplugin::parseNumber(line.tokens[1], definition.duration) || definition.duration < 0.1f ||
                definition.duration > 10.0f) {
                error = where + "SURE 0.1 ile 10 saniye arasında olmalı";
                return false;
            }
        } else if (word == "PPTX" && count == 2) {
            const std::string& kind = line.tokens[1];
            if (std::none_of(POWERPOINT_KINDS.begin(), POWERPOINT_KINDS.end(), [&](const char* k) { return kind == k; })) {
                error = where + "bilinmeyen PPTX geçişi '" + kind + "' (";
                for (const char* known : POWERPOINT_KINDS) error += std::string(known == POWERPOINT_KINDS.front() ? "" : ", ") + known;
                error += ")";
                return false;
            }
            definition.powerPoint = kind;
        } else if (word == "IKON" && count == 2) {
            if (!Kplugin::isSafeRelativePath(line.tokens[1])) {
                error = where + "IKON paketin içinde ve göreli olmalı: " + line.tokens[1];
                return false;
            }
            definition.iconFile = ContributionParsing::packageFile(plugin, line.tokens[1]);
        } else if (word == "PARAMETRE") {
            ParameterDefinition parameter;
            if (!ContributionParsing::parseParameter(line.tokens, parameter, error)) {
                error = where + error;
                return false;
            }
            if (std::any_of(definition.parameters.begin(), definition.parameters.end(),
                            [&](const ParameterDefinition& p) { return p.key == parameter.key; })) {
                error = where + "aynı parametre iki kez: " + parameter.key;
                return false;
            }
            definition.parameters.push_back(std::move(parameter));
        } else {
            error = where + "GECIS bloğunda beklenmeyen satır '" + word +
                    "' (ACIKLAMA, KAYNAK, GIRIS, SURE, YONLU, PPTX, IKON, PARAMETRE)";
            return false;
        }
    }
    if (definition.parameters.size() > static_cast<std::size_t>(MAX_ADJUSTMENT_PARAMETERS)) {
        error = "en çok " + std::to_string(MAX_ADJUSTMENT_PARAMETERS) + " parametre olabilir";
        return false;
    }

    std::filesystem::path file;
    if (!ContributionParsing::resolveKernel(plugin, sourcePath, entry, file, error)) return false;
    auto program = std::make_shared<KernelProgram>(plugin.manifest.id, definition.id, file, entry);
    const int parameterCount = static_cast<int>(definition.parameters.size());
    definition.render = [program, parameterCount](const TransitionFrame& frame) {
        return renderFrame(*program, frame, parameterCount);
    };
    definition.prepare = [program] { return program->prepare(); };
    return true;
}

bool applyTransitionContribution(const Kplugin::PluginInfo& plugin, const Kplugin::Contribution& contribution,
                                 std::string& error) {
    TransitionDefinition definition;
    if (!parseTransitionContribution(plugin, contribution, definition, error)) return false;
    const std::string id = definition.id;
    if (!TransitionRegistry::add(std::move(definition))) {
        error = "aynı kimlikle bir geçiş zaten kayıtlı: " + id;
        return false;
    }
    return true;
}

void revertTransitionContribution(const Kplugin::PluginInfo& plugin, const Kplugin::Contribution& contribution) {
    if (!contribution.arguments.empty()) TransitionRegistry::remove(plugin.manifest.id + "/" + contribution.arguments[0]);
}

} // namespace

struct LiveTransition::Impl {
    struct Compiled {
        std::string key;
        std::vector<char> binary;
        std::string log;
        bool ok = false;
    };
    std::future<Compiled> job;
    std::string wanted;            // en son istenen kaynak
    std::string wantedEntry;
    std::string loaded;            // çizilen programın kaynağı
    std::shared_ptr<KernelProgram> program;
    std::string error;
    float* table = nullptr;
    std::size_t capacity = 0;
    std::vector<float> uploaded;

    ~Impl() {
        if (job.valid()) job.wait();
        if (table != nullptr) cudaFree(table);
    }
    void start() {
        int device = 0;
        cudaGetDevice(&device);
        job = std::async(std::launch::async, [source = wanted, device] {
            Compiled result{source, {}, {}, false};
            result.ok = KernelProgram::compileSource(source, "gecis.cu", device, result.binary, result.log);
            return result;
        });
    }
};

LiveTransition::LiveTransition() : impl(std::make_unique<Impl>()) {}
LiveTransition::~LiveTransition() = default;

void LiveTransition::request(const std::string& source, const std::string& entry) {
    if (source == impl->wanted) return;
    impl->wanted = source;
    impl->wantedEntry = entry;
    impl->error.clear();
    if (!impl->job.valid()) impl->start();          // süren derleme bitince en son istek derlenir
}

bool LiveTransition::update() {
    if (!impl->job.valid() || impl->job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
    Impl::Compiled result = impl->job.get();
    if (result.key != impl->wanted) {
        impl->start();
        return false;
    }
    if (!result.ok) {
        impl->error = result.log.empty() ? "derlenemedi" : result.log;
        return false;
    }
    auto program = std::make_shared<KernelProgram>("canlı geçiş", std::move(result.binary), impl->wantedEntry);
    if (!program->prepare()) {
        impl->error = program->errorText();
        return false;
    }
    impl->program = std::move(program);
    impl->loaded = std::move(result.key);
    return true;
}

bool LiveTransition::compiling() const { return impl->job.valid(); }
bool LiveTransition::ready() const { return impl->program != nullptr; }
bool LiveTransition::isCurrent() const { return impl->program != nullptr && impl->loaded == impl->wanted; }
const std::string& LiveTransition::errorText() const { return impl->error; }

bool LiveTransition::setParameters(const std::vector<float>& values) {
    if (values == impl->uploaded && impl->table != nullptr) return true;
    const std::size_t count = std::max<std::size_t>(values.size(), 1);
    if (impl->capacity < count) {
        if (impl->table != nullptr) cudaFree(impl->table);
        impl->table = nullptr;
        impl->capacity = 0;
        if (cudaMalloc(&impl->table, count * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            impl->table = nullptr;
            return false;
        }
        impl->capacity = count;
    }
    if (!values.empty() && cudaMemcpy(impl->table, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    impl->uploaded = values;
    return true;
}

TransitionDefinition LiveTransition::definition(int probe) const {
    TransitionDefinition definition;
    definition.id = "canli/gecis";
    definition.render = [this, probe](TransitionFrame frame) {
        if (impl->program == nullptr || impl->table == nullptr) return false;
        frame.values.numbers[0] = static_cast<float>(probe);
        return renderFrame(*impl->program, frame, 1, impl->table);
    };
    definition.prepare = [this] { return impl->program != nullptr; };
    return definition;
}

const char* directionKeyword(TransitionDirection direction) {
    return DIRECTION_WORDS[static_cast<std::size_t>(direction)];
}

bool parseDirection(const std::string& word, TransitionDirection& direction) {
    for (std::size_t i = 0; i < DIRECTION_WORDS.size(); ++i) {
        if (word != DIRECTION_WORDS[i]) continue;
        direction = static_cast<TransitionDirection>(i);
        return true;
    }
    return false;
}

TransitionFit TransitionFit::contain(float imageWidth, float imageHeight, float frameWidth, float frameHeight) {
    TransitionFit fit;
    if (imageWidth <= 0.0f || imageHeight <= 0.0f || frameWidth <= 0.0f || frameHeight <= 0.0f) return fit;
    const float scale = std::min(frameWidth / imageWidth, frameHeight / imageHeight);
    const float halfWidth = imageWidth * scale / frameWidth * 0.5f;
    const float halfHeight = imageHeight * scale / frameHeight * 0.5f;
    fit.frame[0] = 0.5f - halfWidth;
    fit.frame[1] = 0.5f - halfHeight;
    fit.frame[2] = 0.5f + halfWidth;
    fit.frame[3] = 0.5f + halfHeight;
    return fit;
}

AdjustmentValues TransitionDefinition::defaultValues() const {
    AdjustmentValues values{};
    for (std::size_t i = 0; i < parameters.size() && i < values.size(); ++i) values[i] = parameters[i].neutral;
    return values;
}

bool TransitionRegistry::add(TransitionDefinition definition) {
    if (definition.id.empty() || !definition.render) return false;
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    if (std::any_of(registry.definitions.begin(), registry.definitions.end(),
                    [&](const auto& d) { return d->id == definition.id; })) {
        return false;
    }
    registry.definitions.push_back(std::make_unique<TransitionDefinition>(std::move(definition)));
    return true;
}

void TransitionRegistry::remove(const std::string& id) {
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    std::erase_if(registry.definitions, [&](const auto& d) { return d->id == id; });
}

bool TransitionRegistry::reload(const std::string& pluginId, std::string& error) {
    std::optional<Kplugin::PluginInfo> plugin = Kplugin::PluginRegistry::find(pluginId);
    if (!plugin || plugin->folder.empty()) {
        error = "eklenti bulunamadı: " + pluginId;
        return false;
    }
    if (!Kplugin::PluginRegistry::validatePackage(plugin->folder, plugin->manifest, error)) return false;
    std::vector<std::unique_ptr<TransitionDefinition>> fresh;
    for (const Kplugin::Contribution& contribution : plugin->manifest.contributions) {
        if (contribution.point != "GECIS") continue;
        auto definition = std::make_unique<TransitionDefinition>();
        if (!parseTransitionContribution(*plugin, contribution, *definition, error)) return false;
        fresh.push_back(std::move(definition));
    }
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    for (std::unique_ptr<TransitionDefinition>& definition : fresh) {
        const auto old = std::find_if(registry.definitions.begin(), registry.definitions.end(),
                                      [&](const auto& d) { return d->id == definition->id; });
        if (old == registry.definitions.end()) {
            registry.definitions.push_back(std::move(definition));
        } else {
            registry.retired.push_back(std::move(*old));
            *old = std::move(definition);
        }
    }
    return true;
}

const TransitionDefinition* TransitionRegistry::find(const std::string& id) {
    installPluginSupport();
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    for (const auto& definition : registry.definitions) {
        if (definition->id == id) return definition.get();
    }
    return nullptr;
}

std::vector<const TransitionDefinition*> TransitionRegistry::all() {
    installPluginSupport();
    RegistryState& registry = state();
    std::lock_guard lock(registry.mutex);
    std::vector<const TransitionDefinition*> list;
    list.reserve(registry.definitions.size());
    for (const auto& definition : registry.definitions) list.push_back(definition.get());
    return list;
}

void registerTransitionHandler() {
    Kplugin::PluginRegistry::registerHandler("GECIS", {applyTransitionContribution, revertTransitionContribution});
}

} // namespace Krender
