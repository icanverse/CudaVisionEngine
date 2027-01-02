#include "Assistant/AssistantPanel.h"

#include "Dialogs/MergeDialog.h"
#include "Dialogs/SubjectDialog.h"
#include "Layers/LayerStylePanel.h"
#include "Processing/LightEffects.h"
#include "Assistant/AssistantTexts.h"
#include "Layers/BirdOutline.h"
#include "Platform/Locale.h"
#include "Platform/Resources.h"
#include "Presentation/PresentationFeature.h"
#include "Processing/LayerAdjustments.h"
#include "TextureUtility/TextureUtility.h"
#include "Theme/Neon.h"
#include "Theme/SircaTheme.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <utility>

using Kcore::tr;

namespace Kui {

namespace {

using Question = Kassist::Wish::Question;
using Result = Kassist::Plan::Result;

constexpr float PANEL_WIDTH = 480.0f;
constexpr float MIN_PANEL_WIDTH = 300.0f;
constexpr float PANEL_ROUNDING = 18.0f;
constexpr float BIRD_SPACE = 116.0f;            // panelin sağında kuşa kalan yer
constexpr float BIRD_SIDE = 104.0f;             // tıklanan alan
constexpr float PADDING = 18.0f;
constexpr double MIN_THINKING_SECONDS = 0.7;    // ışığın koştuğu görülsün
constexpr std::size_t MAX_SUGGESTIONS = 3;
constexpr float MORE = 1.4f;
constexpr float LESS = 0.6f;

std::string documentKey(const Kdata::WorkspaceStateData& state) {
    const Kdata::PagesData& pages = state.pages;
    const int page = pages.valid(pages.activeIndex) ? pages.pages[pages.activeIndex].id : -1;
    return std::to_string(state.project.id) + "/" + std::to_string(page);
}

bool animationsDisabled() {
#ifdef _WIN32
    BOOL enabled = TRUE;
    return SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &enabled, 0) != 0 && enabled == FALSE;
#else
    return false;
#endif
}

// Derinlik, ışık ve materyal katmanı ayar almaz: altındaki en yakın görüntü katmanı kullanılır.
// Seçili katman uygunsa (ya da yalnızca kilitliyse) -1.
int imageLayerFor(const Kdata::LayerData& layers) {
    const auto takesNoAdjustment = [](const Kdata::Layer& layer) {
        return layer.type == Kdata::LayerType::DEPTH || layer.type == Kdata::LayerType::LIGHT || layer.type == Kdata::LayerType::MATERIAL;
    };
    if (!layers.hasActiveLayer() || !takesNoAdjustment(layers.layers[layers.activeLayerIndex])) return -1;
    for (int i = layers.activeLayerIndex - 1; i >= 0; --i) {
        const Kdata::Layer& layer = layers.layers[i];
        if (!takesNoAdjustment(layer) && layer.isVisible && !layer.isLocked) return i;
    }
    return -1;
}

void mutedText(const std::string& text) {
    if (text.empty()) return;
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    SircaTheme::pushFont(FontRole::SMALL);
    ImGui::TextWrapped("%s", text.c_str());
    SircaTheme::popFont();
    ImGui::PopStyleColor();
}

void title(const std::string& text) {
    SircaTheme::pushFont(FontRole::TITLE);
    ImGui::TextWrapped("%s", text.c_str());
    SircaTheme::popFont();
}

} // namespace

void AssistantPanel::setMood(Mood value) {
    mood = value;
    moodSince = ImGui::GetTime();
}

void AssistantPanel::setOpen(bool value) {
    if (open == value) return;
    open = value;
    focusInput = value && mood == Mood::ASKING;
    if (value) measuredRevision = ~0ULL;   // görüntü değişmiş olabilir: öneriler yenilenir
}

void AssistantPanel::forget() {
    pending.clear();
    added.clear();
    note.clear();
    headline.clear();
    typed.clear();
    redirected.clear();
    awaitingStep = false;
    stepAfter = 0;
    measuredRevision = ~0ULL;
    // Süren çözümleme varsa sonucu atılır (update bekler).
    if (mood != Mood::THINKING) setMood(Mood::ASKING);
}

// ---------------------------------------------------------------- istek

void AssistantPanel::submit(Kdata::WorkspaceStateData& state, const std::string& text) {
    if (core == nullptr || answer.valid() || text.find_first_not_of(' ') == std::string::npos) return;
    question = text;
    typed = text;
    think(state, {});
    answer = std::async(std::launch::async, [core = core, text]() -> Answer {
        try {
            if (!core->model.loaded() && core->error.empty()) {
                if (core->model.load(Kcore::Resources::path("kus/kus.kvlcm-model"), core->error)) core->model.learn(core->catalog.newExamples());
                else std::cerr << "[Kus] " << core->error << "\n";
            }
            if (!core->error.empty()) return {{}, core->error};
            return {core->parser.parse(text), ""};
        } catch (const std::exception& error) {
            std::cerr << "[Kus] " << error.what() << "\n";
            return {{}, error.what()};
        }
    });
}

void AssistantPanel::askAgain(const std::string& reason) {
    note = reason;
    std::snprintf(input, sizeof(input), "%s", typed.c_str());
    typed.clear();
    focusInput = open;
    setMood(Mood::ASKING);
}

void AssistantPanel::think(Kdata::WorkspaceStateData& state, std::vector<Kassist::Wish> wishes) {
    pending = std::move(wishes);
    added.clear();
    note.clear();
    if (const int target = imageLayerFor(state.layers); target >= 0) {
        LayerAdjustments::selectLayer(state, target);
        redirected = state.layers.layers[target].name;
    }
    state.assistant.measured = false;
    state.assistant.measureRequested = true;
    setMood(Mood::THINKING);
}

void AssistantPanel::proceed(Kdata::WorkspaceStateData& state) {
    const auto unclear = std::find_if(pending.begin(), pending.end(), [](const Kassist::Wish& wish) { return !wish.certain(); });
    if (unclear != pending.end()) {
        headline = unclear->question == Question::COLOR ? tr("Hangi rengi değiştireyim?")
                 : unclear->question == Question::DIRECTION ? tr("Hangi yönde değiştireyim?")
                                                            : tr("Bunu tam anlayamadım. Hangisini istersin?");
        note = unclear->text.empty() ? "" : "\"" + unclear->text + "\"";
        setMood(Mood::UNSURE);
        return;
    }
    if (pending.empty()) {
        setMood(Mood::ASKING);
        focusInput = open;
        return;
    }
    apply(state);
}

void AssistantPanel::apply(Kdata::WorkspaceStateData& state) {
    const std::string redirected = std::exchange(this->redirected, {});
    const Kassist::Plan plan = Kassist::WishPlanner::plan(pending, core->catalog, state.assistant.analysis);
    pending.clear();
    added.clear();

    if (plan.has(Result::APPLIED) && !LayerAdjustments::canAdjust(state.layers)) {
        askAgain(tr("Seçili katmana ayar eklenemiyor. Kilitli olmayan bir görüntü katmanı seçip yeniden dene."));
        return;
    }
    if (plan.has(Result::NOT_NEEDED) && !state.assistant.analysis.valid) {
        askAgain(tr("Seçili katmanı ölçemedim. Görünen bir görüntü katmanı seçip yeniden dene."));
        return;
    }

    if (plan.tool == "gecis" && !PresentationFeature::available()) {
        askAgain(tr("Sayfa geçişleri için sunum eklentisi gerekir. Ayarlar'daki Eklentiler sekmesinden açabilirsin."));
        return;
    }

    const bool merging = plan.tool == "hdr" || plan.tool == "panorama" || plan.tool == "odak_birlestirme";
    if (merging && !MergeDialog::available()) {
        askAgain(tr("Kare birleştirme için Birleştirme eklentisi gerekir. Ayarlar'daki Eklentiler sekmesinden ekleyebilirsin."));
        return;
    }
    if (plan.tool == "katman_stili") {
        const int index = state.layers.activeLayerIndex, count = static_cast<int>(state.layers.layers.size());
        const Kdata::Layer* active = index >= 0 && index < count ? &state.layers.layers[index] : nullptr;
        if (active == nullptr || active->isLocked || !Kdata::canStyle(*active)) {
            askAgain(tr("Stil eklenecek katmanı seçip yeniden dene: yazı, şekil ya da kesilmiş bir görüntü olabilir. Arka plana stil verilemiyor."));
            return;
        }
    }

    const int layerIndex = state.layers.activeLayerIndex;
    for (const Kassist::Plan::Step& step : plan.steps) {
        const int id = LayerAdjustments::append(state, step.adjustment, !step.geometric);
        if (id >= 0) added.push_back({state.layers.layers[layerIndex].id, id, step.scalable});
    }
    if (!added.empty()) LayerAdjustments::select(state, layerIndex, added.back().adjustmentId);

    if (!plan.openAdjustment.empty() && LayerAdjustments::selectOrAdd(state, plan.openAdjustment)) {
        state.editors.toolbars.properties = true;
        if (plan.openAdjustment == Krender::AdjustmentIds::LUT) {
            state.colorTools.galleryOpen = true;
            state.colorTools.galleryAdjustmentId = state.layers.activeAdjustmentId;
            state.colorTools.galleryKey = "lut";
        }
    }
    if (plan.tool == "isik") {
        state.editors.lightingCtx.editingLayerId = -1;
        state.editors.lightingCtx.preset = plan.toolOption;
        state.editors.activeEditor = Kdata::ExclusiveEditor::LIGHTING;
    } else if (plan.tool == "gecis") {
        Kdata::NodeGraphContext& context = state.editors.nodeGraphCtx;
        context.request = Kdata::NodeGraphContext::Request::TRANSITION;
        context.transitionPluginId.clear();
        context.transitionWish = Kdata::NodeGraphContext::TransitionWish{plan.toolOption, plan.toolSpeed, plan.toolColor};
        state.editors.activeEditor = Kdata::ExclusiveEditor::NODE_GRAPH;
    } else if (plan.tool == "yazdir") {
        state.editors.activeEditor = Kdata::ExclusiveEditor::PRINT;
    } else if (plan.tool == "isik_efektleri") {
        LightEffects::open(state);
    } else if (plan.tool == "odak_vurgusu") {
        state.editors.lightEffects.request = Kdata::LightEffectRequest::FOCUS;
    } else if (plan.tool == "katman_stili") {
        if (plan.toolOption == "golge") LayerStylePanel::open(state, Kutil::StyleKind::SHADOW);
        else if (plan.toolOption == "kontur") LayerStylePanel::open(state, Kutil::StyleKind::STROKE);
        else if (plan.toolOption == "neon") LayerStylePanel::open(state, Kutil::StyleKind::NEON);
        else if (plan.toolOption == "isima") LayerStylePanel::open(state, Kutil::StyleKind::GLOW);
        else LayerStylePanel::open(state);
    } else if (merging) {
        MergeDialog::open(state, plan.tool == "hdr" ? Kdata::MergeKind::HDR : plan.tool == "panorama" ? Kdata::MergeKind::PANORAMA : Kdata::MergeKind::FOCUS);
    } else if (plan.tool == "baski_onizleme") {
        state.editors.printProof.enabled = true;
    } else if (plan.tool == "arka_plan_sil" || plan.tool == "konu_sec") {
        SubjectDialog::request(state, plan.tool == "konu_sec" ? Kdata::SubjectAction::SELECT : Kdata::SubjectAction::REMOVE_BACKGROUND);
    } else if (!plan.tool.empty()) {
        LayerAdjustments::deselect(state);   // aracın değerleri Özellikler'de görünsün
        state.tools.activeCanvasTool = plan.tool == "kirp" ? Kdata::CanvasTool::CROP
                                     : plan.tool == "metin" ? Kdata::CanvasTool::TEXT
                                     : plan.tool == "degrade" ? Kdata::CanvasTool::GRADIENT
                                     : plan.tool == "sivilastir" ? Kdata::CanvasTool::LIQUIFY : Kdata::CanvasTool::HEAL;
    }

    headline = AssistantTexts::summary(plan, core->catalog);
    if (added.empty() && !plan.has(Result::OPENED)) {
        typed.clear();   // istek anlaşıldı, yapılacak bir şey yok: kutu boş kalır
        askAgain(headline);
        return;
    }
    note.clear();
    if (!added.empty()) {
        note = state.selection.hasSelection() ? tr("Yalnızca seçili alana uyguladım.")
                                              : tr("Ayarlar katmanda duruyor, elle de değiştirebilirsin.");
        if (!redirected.empty()) note = tr("Uyguladığım katman: ") + redirected + ". " + note;
        markStep(state);
    }
    setMood(Mood::DONE);
}

Kdata::LayerAdjustment* AssistantPanel::find(Kdata::WorkspaceStateData& state, const Added& item) const {
    for (Kdata::Layer& layer : state.layers.layers) {
        if (layer.id != item.layerId) continue;
        for (Kdata::LayerAdjustment& adjustment : layer.adjustments) {
            if (adjustment.id == item.adjustmentId) return &adjustment;
        }
    }
    return nullptr;
}

// Kuşun değişikliği kare sonunda tek geri alma adımı olur; sürümü sonraki karelerde öğrenilir.
void AssistantPanel::markStep(const Kdata::WorkspaceStateData& state) {
    stepBefore = state.history.revision;
    awaitingStep = true;
}

void AssistantPanel::scale(Kdata::WorkspaceStateData& state, float factor) {
    bool changed = false;
    for (const Added& item : added) {
        Kdata::LayerAdjustment* adjustment = item.scalable ? find(state, item) : nullptr;
        const Krender::AdjustmentDefinition* definition = adjustment != nullptr ? LayerAdjustments::definition(*adjustment) : nullptr;
        if (definition == nullptr) continue;
        for (const Krender::ParameterDefinition& parameter : definition->parameters) {
            if (parameter.isText()) continue;
            const float value = adjustment->value(parameter.key, parameter.neutral);
            const float scaled = std::clamp(parameter.neutral + (value - parameter.neutral) * factor, parameter.minimum, parameter.maximum);
            if (scaled == value) continue;
            adjustment->setValue(parameter.key, scaled);
            changed = true;
        }
    }
    if (!changed) {
        note = tr("Ayar sınırında, daha fazla değişmiyor.");
        return;
    }
    headline = factor > 1.0f ? tr("Biraz daha artırdım.") : tr("Biraz hafiflettim.");
    markStep(state);
    moodSince = ImGui::GetTime();
}

std::vector<Kassist::Wish> AssistantPanel::suggestions(const Kdata::WorkspaceStateData& state) const {
    std::vector<Kassist::Wish> wishes;
    if (state.assistant.measured) wishes = Kassist::WishPlanner::suggest(state.assistant.analysis);
    if (wishes.size() > MAX_SUGGESTIONS) wishes.resize(MAX_SUGGESTIONS);
    for (const char* feature : {"otomatik", "siyah_beyaz"}) {
        if (wishes.size() >= MAX_SUGGESTIONS + 1) break;
        Kassist::Wish wish;
        wish.feature = feature;
        wish.direction = 1;
        wish.question = Question::NONE;
        wishes.push_back(std::move(wish));
    }
    return wishes;
}

void AssistantPanel::update(Kdata::WorkspaceStateData& state) {
    if (core == nullptr) {
        core = std::make_shared<Core>();
        if (!core->catalog.load(Kcore::Resources::path("kus/ozellikler.kvlcm-kus"), core->error)) std::cerr << "[Kus] " << core->error << "\n";
        else core->catalog.loadPlugins();
        reducedMotion = animationsDisabled();
    }
    if (state.assistant.openRequested) {
        state.assistant.openRequested = false;
        state.editors.toolbars.assistant = true;
        setOpen(true);
    }
    if (const std::string key = documentKey(state); key != document) {
        document = key;
        forget();
        question.clear();   // başka belge için yazılmış istek uygulanmaz
    }
    if (!state.assistant.featureRequest.empty()) {
        if (!answer.valid()) {      // süren çözümleme varken düşer
            Kassist::Wish wish;
            wish.feature = state.assistant.featureRequest;
            wish.direction = 1;
            wish.question = Question::NONE;
            think(state, {std::move(wish)});
        }
        state.assistant.featureRequest.clear();
    }
    if (!state.assistant.askRequest.empty()) {
        submit(state, state.assistant.askRequest);
        state.assistant.askRequest.clear();
    }
    if (awaitingStep && state.history.revision != stepBefore) {
        awaitingStep = false;
        stepAfter = state.history.revision;
    }

    if (mood == Mood::THINKING) {
        const bool solving = answer.valid() && answer.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
        if (solving || !state.assistant.measured || ImGui::GetTime() - moodSince < MIN_THINKING_SECONDS) return;
        if (answer.valid()) {
            Answer result = answer.get();
            if (question.empty()) {   // belge bu arada değişti
                setMood(Mood::ASKING);
                return;
            }
            if (!result.error.empty()) {
                askAgain(tr("Dil modeli yüklenemedi, yazılanı anlayamıyorum. Önerileri kullanabilirsin."));
                return;
            }
            pending = std::move(result.wishes);
        }
        proceed(state);
        return;
    }

    // Ayarları geri alındıysa ya da silindiyse yeniden sorar.
    if (mood == Mood::DONE && !added.empty() && !awaitingStep) {
        const bool any = std::any_of(added.begin(), added.end(), [&](const Added& item) { return find(state, item) != nullptr; });
        if (!any) {
            added.clear();
            note = tr("Geri aldım. Başka ne yapalım?");
            setMood(Mood::ASKING);
        }
    }
    // Öneriler görüntü değiştikçe yenilenir.
    const unsigned long long revision = state.history.revision * 1024 + static_cast<unsigned long long>(state.layers.activeLayerIndex + 1);
    if (open && mood == Mood::ASKING && measuredRevision != revision && !state.assistant.measureRequested) {
        measuredRevision = revision;
        state.assistant.measureRequested = true;
    }
}

// ---------------------------------------------------------------- çizim

bool AssistantPanel::chip(const std::string& label, float width) {
    const ThemePalette& palette = SircaTheme::palette();
    const float itemWidth = ImGui::CalcTextSize(label.c_str(), nullptr, true).x + 24.0f;
    if (chipX > 0.0f && chipX + itemWidth <= width) ImGui::SameLine(0.0f, 7.0f);
    else chipX = 0.0f;
    chipX += itemWidth + 7.0f;

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 14.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(12.0f, 5.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
    ImGui::PushStyleColor(ImGuiCol_Button, palette.frameBg);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.frameBgHovered);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, palette.frameBgActive);
    ImGui::PushStyleColor(ImGuiCol_Border, palette.border);
    const bool pressed = ImGui::Button(label.c_str());
    if (ImGui::IsItemHovered() || ImGui::IsItemFocused()) {
        ImGui::GetWindowDrawList()->AddRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), SircaTheme::u32(palette.accent), 14.0f);
    }
    ImGui::PopStyleColor(4);
    ImGui::PopStyleVar(3);
    return pressed;
}

void AssistantPanel::renderAsking(Kdata::WorkspaceStateData& state, float width) {
    title(tr("Bu görselle ne yapmak istiyorsun?"));
    ImGui::Spacing();
    if (focusInput && openness >= 0.75f) {   // açılırken panel girdi almaz
        ImGui::SetKeyboardFocusHere();
        focusInput = false;
    }
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(12.0f, 9.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 9.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
    ImGui::SetNextItemWidth(width);
    const bool entered = ImGui::InputTextWithHint("##KusIstek", tr("Örneğin: biraz aydınlat, gökyüzünü mavi yap"), input, sizeof(input),
                                                  ImGuiInputTextFlags_EnterReturnsTrue);
    if (ImGui::IsItemActive()) {
        ImGui::GetWindowDrawList()->AddRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), SircaTheme::u32(SircaTheme::palette().accent), 9.0f);
    }
    ImGui::PopStyleVar(3);
    ImGui::Spacing();

    chipX = 0.0f;
    int index = 0;
    for (const Kassist::Wish& wish : suggestions(state)) {
        const std::string label = AssistantTexts::option(core->catalog, wish.feature, wish.direction, wish.color);
        if (chip(label + "##oneri" + std::to_string(index++), width)) {
            question = label;
            typed.clear();
            think(state, {wish});
        }
    }
    if (mood == Mood::ASKING) mutedText(!note.empty() ? note : state.assistant.measured && !Kassist::WishPlanner::suggest(state.assistant.analysis).empty()
                                                                   ? tr("Öneriler bu görselin ölçümünden geldi.") : "");
    if (entered && mood == Mood::ASKING) {
        submit(state, input);
        if (mood == Mood::THINKING) input[0] = '\0';
        else focusInput = true;
    }
}

void AssistantPanel::renderDone(Kdata::WorkspaceStateData& state, float width) {
    title(headline);
    ImGui::Spacing();
    chipX = 0.0f;
    const bool scalable = std::any_of(added.begin(), added.end(), [](const Added& item) { return item.scalable; });
    if (scalable) {
        if (chip(tr("Biraz daha"), width)) scale(state, MORE);
        if (chip(tr("Daha az"), width)) scale(state, LESS);
    }
    // Kuştan sonra başka bir şey yapıldıysa geri alma o adımı geri alırdı; düğme gizlenir.
    if (!added.empty() && !awaitingStep && state.history.canUndo && state.history.revision == stepAfter && chip(tr("Geri al"), width)) {
        state.tools.lastFiredAction = Kdata::InstantAction::UNDO;
        markStep(state);
    }
    if (chip(tr("Başka bir şey iste"), width)) {
        added.clear();
        note.clear();
        setMood(Mood::ASKING);
        focusInput = true;
    }
    mutedText(note);
}

void AssistantPanel::renderUnsure(Kdata::WorkspaceStateData& state, float width) {
    const auto unclear = std::find_if(pending.begin(), pending.end(), [](const Kassist::Wish& wish) { return !wish.certain(); });
    if (unclear == pending.end()) return;
    title(headline);
    mutedText(note);
    ImGui::Spacing();
    chipX = 0.0f;

    bool answered = false;
    if (unclear->question == Question::COLOR) {
        for (const char* color : {"kirmizi", "turuncu", "sari", "yesil", "turkuaz", "mavi", "mor", "macenta"}) {
            if (answered || !chip(std::string(AssistantTexts::colorName(color)) + "##" + color, width)) continue;
            unclear->color = color;
            core->parser.choose(*unclear, {unclear->feature, unclear->direction});
            answered = true;
        }
    } else {
        std::vector<Kassist::Wish::Candidate> options = unclear->candidates;
        if (unclear->question == Question::DIRECTION) options = {{unclear->feature, 1}, {unclear->feature, -1}};
        for (std::size_t i = 0; i < options.size() && !answered; ++i) {
            const std::string label = AssistantTexts::option(core->catalog, options[i].feature, options[i].direction, unclear->color);
            if (!chip(label + "##secenek" + std::to_string(i), width)) continue;
            core->parser.choose(*unclear, options[i]);
            answered = true;
        }
    }
    if (!answered && chip(tr("Hiçbiri"), width)) {
        pending.erase(unclear);
        answered = true;
    }
    if (!answered) return;
    const bool more = std::any_of(pending.begin(), pending.end(), [](const Kassist::Wish& wish) { return !wish.certain(); });
    if (more || pending.empty()) {
        note.clear();
        proceed(state);
    } else {
        think(state, std::move(pending));   // görüntü bu arada değişmiş olabilir: yeniden ölçülür
    }
}

void AssistantPanel::renderPanel(Kdata::WorkspaceStateData& state, const ImVec2& areaMin, const ImVec2& areaMax) {
    const ThemePalette& palette = SircaTheme::palette();
    const bool light = SircaTheme::mode() == Kdata::UITheme::LIGHT;
    const float fullWidth = std::min(PANEL_WIDTH, areaMax.x - areaMin.x - 24.0f);
    if (openness < 0.02f || fullWidth < MIN_PANEL_WIDTH) return;

    if (height <= 0.0f) height = 130.0f;
    const float follow = reducedMotion ? 1.0f : 1.0f - std::exp(-ImGui::GetIO().DeltaTime * 16.0f);
    if (targetHeight > 0.0f) height += (targetHeight - height) * follow;

    // Köşeden büyüyerek açılır.
    const float grown = 0.25f + 0.75f * openness;
    const ImVec2 max(areaMax.x - 12.0f, areaMax.y - 12.0f);
    const ImVec2 min(max.x - fullWidth * grown, max.y - height * grown);
    const float opacity = std::clamp(openness * 1.6f, 0.0f, 1.0f);

    ImGui::SetCursorScreenPos(min);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(PADDING, 15.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 6.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ImGui::GetStyle().Alpha * opacity);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::BeginChild("Kus_Panel", ImVec2(max.x - min.x, max.y - min.y), ImGuiChildFlags_AlwaysUseWindowPadding,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const double now = ImGui::GetTime();
    const float since = static_cast<float>(now - moodSince);
    drawList->PushClipRect(ImVec2(min.x - 14.0f, min.y - 14.0f), ImVec2(max.x + 14.0f, max.y + 14.0f), false);
    drawList->AddRectFilled(min, max, ImGui::GetColorU32(palette.popupBg), PANEL_ROUNDING);
    Neon::Style neon;
    neon.closed = true;
    neon.scale = 0.75f;
    neon.onLight = light;
    // İş bitince bir kez parlar; düşünürken ışık hızla koşar.
    const float breath = reducedMotion ? 0.5f : 0.5f + 0.5f * std::sin(static_cast<float>(std::fmod(now * 1.7, 6.2831853)));
    neon.power = 0.72f + 0.12f * breath + (mood == Mood::DONE ? 0.8f * std::exp(-since * 2.0f) : 0.0f);
    if (!reducedMotion) neon.light = static_cast<float>(std::fmod(now * (mood == Mood::THINKING ? 0.75 : 0.11), 1.0));
    Neon::stroke(drawList, Neon::roundedRect(min, max, PANEL_ROUNDING), neon);
    drawList->PopClipRect();

    // İçerik panel açıldıktan sonra, hâl değişince de yumuşakça belirir.
    const float appear = reducedMotion ? 1.0f : std::clamp(since / 0.18f, 0.0f, 1.0f) * std::clamp((openness - 0.75f) * 4.0f, 0.0f, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ImGui::GetStyle().Alpha * std::max(appear, 0.001f));
    ImGui::BeginDisabled(openness < 0.75f);
    ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha, 1.0f);
    const float width = fullWidth - PADDING - BIRD_SPACE;
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
    ImGui::BeginGroup();
    switch (mood) {
        case Mood::ASKING: renderAsking(state, width); break;
        case Mood::THINKING:
            title(question);
            mutedText(tr("Görseli ölçüyorum..."));
            break;
        case Mood::DONE: renderDone(state, width); break;
        case Mood::UNSURE: renderUnsure(state, width); break;
    }
    ImGui::EndGroup();
    targetHeight = std::max(ImGui::GetItemRectSize().y + 30.0f, 112.0f);
    ImGui::PopTextWrapPos();
    ImGui::PopStyleVar();
    ImGui::EndDisabled();
    ImGui::PopStyleVar();

    // Yazı alanı etkinken Esc önce alandan çıkar, sonra paneli kapatır.
    state.assistant.focused = open && ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows);
    if (state.assistant.focused && !ImGui::GetIO().WantTextInput &&
        ImGui::IsKeyPressed(ImGuiKey_Escape, false)) setOpen(false);

    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(4);
}

void AssistantPanel::renderBird(const ImVec2& areaMax) {
    if (!headLoaded) {
        headLoaded = true;
        int width = 0, height = 0;
        headTexture = TextureUtility::loadMipmappedTextureFromFile(Kcore::Resources::pathUtf8("kus/bas.png").c_str(), width, height);
    }
    const ImVec2 center(areaMax.x - 52.0f, areaMax.y - 52.0f);
    ImGui::SetCursorScreenPos(ImVec2(center.x - BIRD_SIDE * 0.5f, center.y - BIRD_SIDE * 0.5f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::BeginChild("Kus_Bas", ImVec2(BIRD_SIDE, BIRD_SIDE), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    if (ImGui::InvisibleButton("##Kus", ImVec2(BIRD_SIDE, BIRD_SIDE))) setOpen(!open);
    const bool hovered = ImGui::IsItemHovered();
    ImGui::SetItemTooltip("%s", open ? tr("Kapat") : tr("Sırça'ya sor: ne istediğini yaz, uygulasın."));

    const bool thinking = mood == Mood::THINKING;
    const double now = reducedMotion ? 0.0 : ImGui::GetTime();
    const auto wave = [&](double speed) { return static_cast<float>(std::sin(std::fmod(now * speed, 6.283185307))); };
    const float breath = 0.5f + 0.5f * wave(1.7);
    float power = (0.5f + 0.28f * breath) * (1.0f - openness) + (0.85f + 0.15f * breath) * openness;
    if (hovered) power = std::max(power, 0.95f);
    const float scale = 0.34f + 0.12f * openness;
    const float tilt = mood == Mood::UNSURE && open ? -0.16f : thinking ? wave(3.0) * 0.04f : wave(0.8) * 0.025f;

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->PushClipRect(ImVec2(center.x - 90.0f, center.y - 90.0f), ImVec2(center.x + 90.0f, center.y + 90.0f), false);
    Neon::glow(drawList, center, 52.0f + 24.0f * openness, 0.36f * power);

    // Baş, boynunun dibinden hafifçe sallanır.
    const ImVec2 origin(center.x - 86.0f * scale, center.y - 108.0f * scale);
    const ImVec2 pivot(center.x, center.y + 34.0f);
    const float cosine = std::cos(tilt), sine = std::sin(tilt);
    const auto place = [&](float x, float y) {
        const float dx = origin.x + x * scale - pivot.x, dy = origin.y + y * scale - pivot.y;
        return ImVec2(pivot.x + dx * cosine - dy * sine, pivot.y + dx * sine + dy * cosine);
    };
    if (headTexture != 0) {
        drawList->AddImageQuad((ImTextureID)(intptr_t)headTexture, place(0.0f, 0.0f), place(BirdOutline::WIDTH, 0.0f),
                               place(BirdOutline::WIDTH, BirdOutline::HEIGHT), place(0.0f, BirdOutline::HEIGHT), ImVec2(0.0f, 0.0f), ImVec2(1.0f, 0.0f),
                               ImVec2(1.0f, 1.0f), ImVec2(0.0f, 1.0f), IM_COL32(255, 255, 255, open || hovered ? 255 : 230));
    }
    if (!reducedMotion && std::fmod(now, 5.2) < 0.13) {   // göz kırpar
        drawList->AddCircleFilled(place(BirdOutline::EYE.x, BirdOutline::EYE.y), BirdOutline::EYE_RADIUS * scale, IM_COL32(232, 131, 42, 255));
    }

    std::vector<ImVec2> outline;
    outline.reserve(std::size(BirdOutline::POINTS));
    for (const ImVec2& point : BirdOutline::POINTS) outline.push_back(place(point.x, point.y));
    Neon::Style neon;
    neon.scale = 0.58f + 0.2f * openness;
    neon.power = power;
    neon.tapered = true;
    neon.onLight = SircaTheme::mode() == Kdata::UITheme::LIGHT;
    if (!reducedMotion) neon.light = static_cast<float>(thinking ? std::fmod(now * 1.1, 1.0) : std::fmod(now * 0.17, 1.6));
    Neon::stroke(drawList, outline, neon);

    for (int i = 0; i < 4 && !reducedMotion; ++i) {
        const double clock = now * 0.31 + i * 0.27;
        const float phase = static_cast<float>(clock - std::floor(clock));
        const float strength = std::sin(phase * 3.14159265f);
        if (strength < 0.25f) continue;
        const std::size_t at = static_cast<std::size_t>(i * 29 + static_cast<long long>(std::floor(clock)) * 17) % outline.size();
        Neon::sparkle(drawList, outline[at], (2.0f + strength * 4.0f) * (0.7f + 0.3f * openness), strength * (0.65f + 0.3f * openness));
    }
    drawList->PopClipRect();
    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
}

void AssistantPanel::render(Kdata::WorkspaceStateData& state, const ImVec2& areaMin, const ImVec2& areaMax) {
    update(state);
    if (!state.editors.toolbars.assistant) {
        setOpen(false);
        openness = 0.0f;
        return;
    }
    const float target = open ? 1.0f : 0.0f;
    openness = reducedMotion ? target : openness + (target - openness) * (1.0f - std::exp(-ImGui::GetIO().DeltaTime * 14.0f));
    if (std::fabs(openness - target) < 0.004f) openness = target;
    renderPanel(state, areaMin, areaMax);
    renderBird(areaMax);
}

} // namespace Kui
