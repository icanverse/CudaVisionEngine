#include "Presentation/PresentationSettingsDialog.h"
#include "Platform/Locale.h"

#include "Audio/AudioPlayer.h"
#include "Data/WorkspaceStateData.h"
#include "Dialogs/DialogFrame.h"
#include "Presentation/PresentationAudio.h"
#include "Presentation/PresentationFeature.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include <algorithm>
#include <cfloat>
#include <cstdio>

using Kcore::tr;

namespace Kui {

namespace {

constexpr const char* POPUP_ID = "Sunum ayarları##SunumAyarlari";
constexpr float DIALOG_WIDTH = 560.0f;

struct SlidePreset {
    const char* label;
    int width;
    int height;
};
// 0: ilk sayfanın boyutu; son: özel.
constexpr SlidePreset SLIDE_PRESETS[] = {
    {"Sayfaya uy", 0, 0}, {"16:9", 1920, 1080}, {"4:3", 1440, 1080}, {"A4", 3508, 2480}, {"Kare", 1080, 1080}, {"Özel", -1, -1},
};
constexpr int PRESET_COUNT = static_cast<int>(sizeof(SLIDE_PRESETS) / sizeof(SLIDE_PRESETS[0]));

int presetIndex(const Kdata::PresentationSettings& settings) {
    for (int i = 0; i < PRESET_COUNT - 1; ++i) {
        if (SLIDE_PRESETS[i].width == settings.slideWidth && SLIDE_PRESETS[i].height == settings.slideHeight) return i;
    }
    return PRESET_COUNT - 1;
}

void faintText(const char* text) {
    SircaTheme::pushFont(FontRole::SMALL);
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textFaint);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    SircaTheme::popFont();
}

// Ses satırı: dosya adı, Seç / Dinle / Kaldır ve ses düzeyi. Değişince true.
bool audioRow(const char* id, Kdata::WorkspaceStateData& state, std::string& path, float& volume, const char* pickTitle,
              std::string& message, bool& messageError) {
    bool changed = false;
    ImGui::PushID(id);
    const float buttonWidth = 74.0f;
    const ImVec2 buttonSize(buttonWidth, 0.0f);
    const ImU32 iconColor = SircaTheme::u32(path.empty() ? SircaTheme::palette().textFaint : SircaTheme::palette().accent);
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    const float lineHeight = ImGui::GetFrameHeight();
    ImGui::Dummy(ImVec2(lineHeight, lineHeight));
    PresentationAudio::drawSpeaker(ImGui::GetWindowDrawList(), ImVec2(cursor.x + lineHeight * 0.5f, cursor.y + lineHeight * 0.5f),
                                   lineHeight * 0.62f, iconColor, path.empty());
    ImGui::SameLine();
    const float nameWidth = ImGui::GetContentRegionAvail().x - (buttonWidth + ImGui::GetStyle().ItemSpacing.x) * (path.empty() ? 1.0f : 3.0f);
    ImGui::AlignTextToFramePadding();
    const std::string name = path.empty() ? std::string(tr("Yok")) : PresentationAudio::fileName(path);
    ImGui::PushStyleColor(ImGuiCol_Text, path.empty() ? SircaTheme::palette().textFaint : SircaTheme::palette().text);
    ImGui::PushClipRect(ImGui::GetCursorScreenPos(), ImVec2(ImGui::GetCursorScreenPos().x + std::max(nameWidth, 20.0f),
                                                            ImGui::GetCursorScreenPos().y + lineHeight), true);
    ImGui::TextUnformatted(name.c_str());
    ImGui::PopClipRect();
    ImGui::PopStyleColor();
    if (!path.empty()) ImGui::SetItemTooltip("%s", path.c_str());
    ImGui::SameLine(ImGui::GetCursorPosX() + 0.0f);
    ImGui::SetCursorPosX(ImGui::GetWindowContentRegionMax().x - (buttonWidth + ImGui::GetStyle().ItemSpacing.x) * (path.empty() ? 1.0f : 3.0f) +
                         ImGui::GetStyle().ItemSpacing.x);
    if (ImGui::Button(path.empty() ? tr("Seç...") : tr("Değiştir"), buttonSize)) {
        std::string error;
        const std::string imported = PresentationAudio::pickAndImport(state.project, pickTitle, error);
        if (!imported.empty()) {
            if (AudioPlayer::instance().currentPath(AudioPlayer::Channel::PREVIEW) == path) {
                AudioPlayer::instance().stop(AudioPlayer::Channel::PREVIEW);
            }
            path = imported;
            changed = true;
            message = tr("Ses projenin sesler/ klasörüne kopyalandı.");
            messageError = false;
        } else if (!error.empty()) {
            message = error;
            messageError = true;
        }
    }
    if (!path.empty()) {
        ImGui::SameLine();
        PresentationAudio::previewButton("dinle", path, volume, buttonSize);
        ImGui::SameLine();
        if (ImGui::Button(tr("Kaldır"), buttonSize)) {
            if (AudioPlayer::instance().currentPath(AudioPlayer::Channel::PREVIEW) == path) {
                AudioPlayer::instance().stop(AudioPlayer::Channel::PREVIEW);
            }
            path.clear();
            changed = true;
        }
    }
    if (!path.empty()) {
        DialogFrame::fieldLabel(tr("Ses düzeyi"));
        ImGui::SetNextItemWidth(-1.0f);
        int percent = static_cast<int>(volume * 100.0f + 0.5f);
        if (ImGui::SliderInt("##duzey", &percent, 0, 100, tr("%%%d"))) {
            volume = std::clamp(percent / 100.0f, 0.0f, 1.0f);
            if (AudioPlayer::instance().currentPath(AudioPlayer::Channel::PREVIEW) == path) {
                AudioPlayer::instance().setVolume(AudioPlayer::Channel::PREVIEW, volume);
            }
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) changed = true;
    }
    ImGui::PopID();
    return changed;
}

} // namespace

void PresentationSettingsDialog::render(Kdata::WorkspaceStateData& state, ImGuiID viewportId) {
    Kdata::PagesData& pages = state.pages;
    if (!pages.settingsOpen || pages.pages.empty() || !PresentationFeature::available()) {
        if (opened) AudioPlayer::instance().stop(AudioPlayer::Channel::PREVIEW);
        opened = false;
        pages.settingsOpen = false;
        return;
    }
    if (!opened) {
        DialogFrame::open(tr(POPUP_ID));
        message.clear();
        opened = true;
    }
    if (!DialogFrame::begin(tr(POPUP_ID), viewportId, DIALOG_WIDTH)) return;

    Kdata::PresentationSettings& settings = pages.settings;
    const Kdata::PresentationSettings before = settings;
    bool changed = false;

    bool closeRequested = DialogFrame::header(Icon::Settings, tr("Sunum ayarları"),
                                              tr("Slayt boyutu, müzik, sayfa sesleri ve gösterim."), "##SunumAyarlariKapat");

    // İçerik kaydırılabilir: alçak pencerede alt çubuk (Kapat / Gösterimi başlat) ekranda kalır.
    const float maxContentHeight = std::max(160.0f, std::min(ImGui::GetWindowViewport()->Size.y - 360.0f,
                                                             ImGui::GetMainViewport()->Size.y - 190.0f));   // ImGui pencereyi ana pencerenin boyuyla sınırlar
    ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, 0.0f), ImVec2(FLT_MAX, maxContentHeight));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::BeginChild("##SunumAyarlariIcerik", ImVec2(0.0f, 0.0f), ImGuiChildFlags_AutoResizeY);

    // ------------------------------------------------ slayt boyutu
    DialogFrame::sectionHeader(tr("Slayt boyutu"));
    const char* labels[PRESET_COUNT];
    for (int i = 0; i < PRESET_COUNT; ++i) labels[i] = tr(SLIDE_PRESETS[i].label);
    int preset = presetIndex(settings);
    if (DialogFrame::segmented("##SlaytBoyutu", &preset, labels, PRESET_COUNT)) {
        if (SLIDE_PRESETS[preset].width >= 0) {
            settings.slideWidth = SLIDE_PRESETS[preset].width;
            settings.slideHeight = SLIDE_PRESETS[preset].height;
        } else if (settings.slideWidth <= 0) {
            settings.slideWidth = pages.pages.front().width;
            settings.slideHeight = pages.pages.front().height;
        }
    }
    if (presetIndex(settings) == PRESET_COUNT - 1) {
        int size[2] = {settings.slideWidth, settings.slideHeight};
        ImGui::SetNextItemWidth(220.0f);
        if (ImGui::InputInt2(tr("piksel##OzelBoyut"), size)) {
            settings.slideWidth = std::clamp(size[0], 16, 8192);
            settings.slideHeight = std::clamp(size[1], 16, 8192);
        }
    }
    {
        char info[160];
        if (settings.slideWidth > 0) {
            std::snprintf(info, sizeof(info), tr("Yeni boş sayfalar %d × %d açılır; PPTX slaytları bu orana göre yazılır."),
                          settings.slideWidth, settings.slideHeight);
        } else {
            std::snprintf(info, sizeof(info), tr("Yeni boş sayfalar etkin sayfanın boyutunda açılır; PPTX ilk sayfanın oranını kullanır (%d × %d)."),
                          pages.pages.front().width, pages.pages.front().height);
        }
        faintText(info);
    }

    // ------------------------------------------------ müzik
    DialogFrame::sectionHeader(tr("Arka plan müziği"));
    faintText(tr("Gösterim boyunca tüm sayfalarda çalar."));
    changed |= audioRow("muzik", state, settings.musicPath, settings.musicVolume, tr("Arka plan müziği seç"), message, messageError);
    if (!settings.musicPath.empty()) {
        SircaWidgets::toggle(tr("Bitince başa dön"), &settings.musicLoop);
        SircaWidgets::toggle(tr("Sayfa sesi çalarken müziği kıs"), &settings.duckMusic);
    }

    // ------------------------------------------------ sayfa sesi
    if (pages.valid(pages.activeIndex)) {
        Kdata::PageData& page = pages.pages[pages.activeIndex];
        char title[192];
        std::snprintf(title, sizeof(title), tr("Sayfa sesi · %d. %s"), pages.activeIndex + 1, page.name.c_str());
        DialogFrame::sectionHeader(title);
        faintText(tr("Gösterimde bu sayfa açılınca bir kez çalar (anlatım, efekt). Diğer sayfaların sesi şeritteki sağ tık menüsünden de eklenir."));
        changed |= audioRow("sayfa", state, page.audioPath, page.audioVolume, tr("Sayfa sesi seç"), message, messageError);
        int withAudio = 0;
        for (const Kdata::PageData& p : pages.pages) withAudio += p.audioPath.empty() ? 0 : 1;
        if (withAudio > 0) {
            char info[96];
            std::snprintf(info, sizeof(info), tr("Sesli sayfa: %d / %d"), withAudio, pages.count());
            faintText(info);
        }
    }

    // ------------------------------------------------ gösterim
    DialogFrame::sectionHeader(tr("Gösterim"));
    bool automatic = settings.autoAdvance > 0.0f;
    if (SircaWidgets::toggle(tr("Sayfaları otomatik geç"), &automatic)) settings.autoAdvance = automatic ? 5.0f : 0.0f;
    if (automatic) {
        ImGui::SetNextItemWidth(220.0f);
        ImGui::SliderFloat(tr("saniye##Sure"), &settings.autoAdvance, 1.0f, 60.0f, tr("%.0f sn"));
        settings.autoAdvance = std::clamp(settings.autoAdvance, 1.0f, 600.0f);
        SircaWidgets::toggle(tr("Sayfa sesinin bitmesini bekle"), &settings.advanceAfterAudio);
    }
    SircaWidgets::toggle(tr("Son sayfadan sonra başa dön"), &settings.loopShow);
    faintText(tr("Gösterim: F5 baştan, Shift+F5 bu sayfadan. Sağ ok / boşluk / tıklama ileri, sol ok geri, Esc çıkış."));

    if (!message.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, messageError ? SircaTheme::palette().danger : SircaTheme::palette().textFaint);
        ImGui::TextWrapped("%s", tr(message).c_str());
        ImGui::PopStyleColor();
    }

    ImGui::EndChild();
    ImGui::PopStyleColor();

    bool cancelled = false;
    const bool start = DialogFrame::footer(tr("Değişiklikler sunumla kaydedilir."), tr("Gösterimi başlat"), true, cancelled, tr("Kapat"));
    if (start) pages.showRequested = true;
    if (start || cancelled || closeRequested) {
        AudioPlayer::instance().stop(AudioPlayer::Channel::PREVIEW);
        pages.settingsOpen = false;
        opened = false;
        ImGui::CloseCurrentPopup();
    }
    DialogFrame::end();

    if (changed || !(settings == before)) pages.structureModified = true;
}

} // namespace Kui
