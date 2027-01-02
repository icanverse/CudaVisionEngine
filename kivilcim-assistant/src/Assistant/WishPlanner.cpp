#include "Assistant/WishPlanner.h"

#include "Plugin/ContentRegistry.h"
#include "Render/AdjustmentAdvisor.h"
#include "Render/AdjustmentRegistry.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>

namespace Kassist {

namespace {

namespace Ids = Krender::AdjustmentIds;
using Result = Plan::Result;

constexpr const char* REPLACE_COLOR = "kivilcim.renk/renk_degistir";
constexpr float COLOR_STEP = 35.0f;         // renk aralığının doygunluğu, orta güç
constexpr float MEDIUM_PERCENT = 30.0f;     // yüzdesi verilen isteğin gücü bu orana göredir

float strengthOf(const Wish& wish) {
    return wish.percent > 0.0f ? std::clamp(wish.percent / MEDIUM_PERCENT, 0.1f, 3.0f) : wish.strength;
}

// Kaydırıcının sınırında tutar; ayar ya da parametre yoksa false.
bool put(Plan& plan, const std::string& adjustment, const std::string& key, float value, bool scalable = true) {
    const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(adjustment);
    const int index = definition != nullptr ? definition->parameterIndex(key) : -1;
    if (index < 0) return false;
    const Krender::ParameterDefinition& parameter = definition->parameters[index];
    value = std::clamp(value, parameter.minimum, parameter.maximum);

    // Aynı ayarın başka parametresi (gölgeler ve ışıklar) aynı adımda birleşir.
    for (Plan::Step& step : plan.steps) {
        if (step.adjustment.id != adjustment || step.scalable != scalable) continue;
        const bool taken = std::any_of(step.adjustment.values.begin(), step.adjustment.values.end(),
                                       [&](const Krender::PresetAdjustment::Value& existing) { return existing.key == key; });
        if (taken) continue;
        step.adjustment.values.push_back({key, value, ""});
        return true;
    }
    Plan::Step step;
    step.adjustment.id = adjustment;
    step.adjustment.values.push_back({key, value, ""});
    step.geometric = adjustment == Ids::PERSPECTIVE;
    step.scalable = scalable && !step.geometric;
    plan.steps.push_back(std::move(step));
    return true;
}

Result measured(Plan& plan, const Wish& wish, const Krender::ImageAnalysis& analysis) {
    const auto kind = Krender::AdjustmentAdvisor::parse(wish.feature);
    if (!kind) return Result::UNAVAILABLE;
    // Yüzde bu ayarlarda doğrudan değerdir.
    if (wish.percent > 0.0f) {
        const float ratio = 1.0f + std::min(wish.percent, 100.0f) / 100.0f * static_cast<float>(wish.direction);
        using Kind = Krender::AdjustmentAdvisor::Wish;
        if (*kind == Kind::CONTRAST || *kind == Kind::SATURATION) {
            const bool contrast = *kind == Kind::CONTRAST;
            return put(plan, contrast ? Ids::BRIGHTNESS_CONTRAST : Ids::HUE_SATURATION, contrast ? "kontrast" : "doygunluk", ratio)
                ? Result::APPLIED : Result::UNAVAILABLE;
        }
        if (*kind == Kind::EXPOSURE) {
            return put(plan, Ids::EXPOSURE_GAMMA, "pozlama", std::log2(std::max(ratio, 0.05f))) ? Result::APPLIED : Result::UNAVAILABLE;
        }
    }
    const auto values = Krender::AdjustmentAdvisor::advise(analysis, *kind, wish.direction, strengthOf(wish));
    if (values.empty()) return Result::NOT_NEEDED;
    bool any = false;
    for (const auto& value : values) any |= put(plan, value.adjustment, value.parameter, value.value);
    return any ? Result::APPLIED : Result::UNAVAILABLE;
}

Result preset(Plan& plan, const std::string& id) {
    for (const Kplugin::ContentItem& item : Kplugin::ContentRegistry::ofKind(Kplugin::ContentKinds::PRESET)) {
        if (item.id != id) continue;
        Krender::AdjustmentPreset loaded;
        std::string error;
        if (!Krender::AdjustmentPreset::load(item.file, loaded, error)) {
            std::cerr << "[Kus] " << id << " okunamadi: " << error << "\n";
            return Result::UNAVAILABLE;
        }
        bool any = false;
        for (Krender::PresetAdjustment& adjustment : loaded.adjustments) {
            if (Krender::AdjustmentRegistry::find(adjustment.id) == nullptr) continue;
            plan.steps.push_back({std::move(adjustment), false, false});
            any = true;
        }
        return any ? Result::APPLIED : Result::UNAVAILABLE;
    }
    return Result::UNAVAILABLE;
}

// "ayar <kimlik> [anahtar=değer ...]"
Result adjustment(Plan& plan, std::istringstream& action, const Wish& wish) {
    std::string id;
    action >> id;
    if (Krender::AdjustmentRegistry::find(id) == nullptr) return Result::UNAVAILABLE;
    bool any = false;
    for (std::string pair; action >> pair;) {
        const std::size_t equal = pair.find('=');
        if (equal == std::string::npos) continue;
        any |= put(plan, id, pair.substr(0, equal), static_cast<float>(std::atof(pair.c_str() + equal + 1)) * strengthOf(wish));
    }
    if (any) return Result::APPLIED;
    plan.openAdjustment = id;
    return Result::OPENED;
}

// Cümledeki ilk renk ikincisine çevrilir; iki renk yoksa ayar açılır, kullanıcı seçer.
Result replaceColor(Plan& plan, const Wish& wish, const FeatureCatalog& catalog) {
    if (Krender::AdjustmentRegistry::find(REPLACE_COLOR) == nullptr) return Result::UNAVAILABLE;
    const std::vector<FeatureCatalog::Paint> paints = catalog.paints(FeatureCatalog::split(wish.text));
    if (paints.size() < 2) {
        plan.openAdjustment = REPLACE_COLOR;
        return Result::OPENED;
    }
    Plan::Step step;
    step.adjustment.id = REPLACE_COLOR;
    step.adjustment.values.push_back({"kaynak", 0.0f, paints[0].code});
    step.adjustment.values.push_back({"hedef", 0.0f, paints[1].code});
    step.adjustment.values.push_back({"tolerans", paints[0].tolerance, ""});
    step.scalable = false;
    plan.steps.push_back(std::move(step));
    return Result::APPLIED;
}

Wish suggestion(const char* feature, int direction) {
    Wish wish;
    wish.feature = feature;
    wish.direction = direction;
    wish.question = Wish::Question::NONE;
    return wish;
}

} // namespace

bool Plan::has(Result result) const {
    return std::any_of(outcomes.begin(), outcomes.end(), [result](const Outcome& outcome) { return outcome.result == result; });
}

Plan WishPlanner::plan(const std::vector<Wish>& wishes, const FeatureCatalog& catalog, const Krender::ImageAnalysis& analysis) {
    Plan plan;
    for (const Wish& wish : wishes) {
        const Feature* feature = catalog.find(wish.feature);
        Result result = Result::UNSUPPORTED;
        if (feature != nullptr) {
            std::istringstream action(feature->action);
            std::string kind, argument;
            action >> kind;
            if (kind == "olcum") {
                result = measured(plan, wish, analysis);
            } else if (kind == "renk") {
                const float amount = wish.percent > 0.0f ? wish.percent : COLOR_STEP * wish.strength;
                result = put(plan, Ids::COLOR_RANGES, "doygunluk_" + wish.color, amount * static_cast<float>(wish.direction))
                    ? Result::APPLIED : Result::UNAVAILABLE;
            } else if (kind == "onayar" && action >> argument) {
                result = preset(plan, argument);
            } else if (kind == "ayar") {
                result = adjustment(plan, action, wish);
            } else if (kind == "renk_degistir") {
                result = replaceColor(plan, wish, catalog);
            } else if (kind == "isik") {
                plan.tool = "isik";
                plan.toolOption = feature->option(FeatureCatalog::split(wish.text));
                result = Result::OPENED;
            } else if (kind == "gecis") {
                const std::vector<std::string> words = FeatureCatalog::split(wish.text);
                const std::vector<FeatureCatalog::Paint> paints = catalog.paints(words);
                plan.tool = "gecis";
                plan.toolOption = feature->option(words);
                plan.toolSpeed = catalog.words("YAVAS").matches(words) ? 0.6f : catalog.words("HIZLI").matches(words) ? 1.7f : 1.0f;
                plan.toolColor = paints.empty() ? std::string() : paints.front().code;
                result = Result::OPENED;
            } else if (kind == "arac" && action >> argument) {
                plan.tool = argument;
                plan.toolOption = feature->option(FeatureCatalog::split(wish.text));
                result = Result::OPENED;
            }
        }
        plan.outcomes.push_back({wish, result});
    }
    return plan;
}

std::vector<Wish> WishPlanner::suggest(const Krender::ImageAnalysis& a) {
    // Eşikler AdjustmentAdvisor'ın otomatik düzeltmesiyle aynı ölçüdedir.
    std::vector<Wish> wishes;
    if (!a.valid) return wishes;
    if (a.median < 0.27f) wishes.push_back(suggestion("pozlama", 1));
    else if (a.median > 0.72f) wishes.push_back(suggestion("pozlama", -1));
    if (a.tiltConfidence > 0.5f && std::fabs(a.tilt) > 0.4f && std::fabs(a.tilt) < 8.0f) wishes.push_back(suggestion("ufuk", 1));
    if (a.noise > 0.012f) wishes.push_back(suggestion("gurultu", 1));
    if (a.neutralShare > 0.2f && std::fabs(a.warmth) > 0.05f) wishes.push_back(suggestion("sicaklik", a.warmth > 0.0f ? -1 : 1));
    if (a.neutralShare > 0.2f && std::fabs(a.green) > 0.02f) wishes.push_back(suggestion("yesil_macenta", a.green > 0.0f ? 1 : -1));
    if (a.clippedBright > 0.03f) wishes.push_back(suggestion("isiklar", -1));
    if (a.spread() < 0.42f) wishes.push_back(suggestion("kontrast", 1));
    if (a.saturation < 0.18f && a.saturation > 0.04f) wishes.push_back(suggestion("doygunluk", 1));
    if (a.sharpness > 0.0f && a.sharpness < 0.45f && a.noise < 0.012f) wishes.push_back(suggestion("netlik", 1));
    if (a.median >= 0.27f && a.shadows < 0.05f) wishes.push_back(suggestion("golgeler", 1));
    return wishes;
}

} // namespace Kassist
