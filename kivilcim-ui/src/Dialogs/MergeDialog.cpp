#include "Dialogs/MergeDialog.h"

#include "Dialogs/DialogFrame.h"
#include "Persistence/FileDialogs.h"
#include "Platform/Locale.h"
#include "Plugin/FeatureRegistry.h"
#include "Plugins/PluginManagerView.h"
#include "PreferencesPanel.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include <algorithm>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DIALOG_WIDTH = 560.0f;
constexpr float LIST_HEIGHT = 200.0f;

} // namespace

bool MergeDialog::available() {
    return Kplugin::FeatureRegistry::enabled(Kplugin::Features::MERGE);
}

void MergeDialog::open(Kdata::WorkspaceStateData& state, Kdata::MergeKind kind) {
    state.editors.mergeKind = kind;
    state.editors.activeEditor = Kdata::ExclusiveEditor::MERGE;
}

void MergeDialog::openPluginPage(Kdata::WorkspaceStateData& state) {
    PluginManagerView::instance().showPlugin(PLUGIN_ID);
    Kivilcim::UI::PreferencesPanel::requestTab(Kivilcim::UI::PreferencesPanel::PLUGINS_TAB);
    state.showPreferences = true;
}

void MergeDialog::setFiles(std::vector<std::string> paths) {
    std::erase_if(paths, [](const std::string& path) { return !FileDialogs::isSupportedImage(path); });
    for (std::string& path : paths) {
        if (std::find(files.begin(), files.end(), path) == files.end()) files.push_back(std::move(path));
    }
    std::sort(files.begin(), files.end());      // çekim sırası: fotoğraf makineleri sırayla numaralar
}

bool MergeDialog::pickFiles() {
    const std::vector<std::string> picked = FileDialogs::openFiles(files.empty() ? std::string() : files.front(), tr("Birleştirilecek kareleri seçin"),
                                                                   tr("Görseller"), FileDialogs::imageExtensions());
    if (picked.empty()) return false;
    setFiles(picked);
    return true;
}

void MergeDialog::renderFiles() {
    int removed = -1;
    ImGui::BeginChild("##StackFiles", ImVec2(0.0f, LIST_HEIGHT), ImGuiChildFlags_Borders);
    for (int i = 0; i < static_cast<int>(files.size()); ++i) {
        ImGui::PushID(i);
        ImGui::AlignTextToFramePadding();
        ImGui::Text("%d. %s", i + 1, FileDialogs::toUtf8(FileDialogs::fromUtf8(files[i]).filename()).c_str());
        ImGui::SetItemTooltip("%s", files[i].c_str());
        ImGui::SameLine(ImGui::GetContentRegionMax().x - 76.0f);
        if (ImGui::SmallButton(tr("Çıkar##Kare"))) removed = i;
        ImGui::PopID();
    }
    ImGui::EndChild();
    if (removed >= 0) files.erase(files.begin() + removed);
}

std::string MergeDialog::render(Kdata::WorkspaceStateData& state, ImGuiID viewportId) {
    if (state.editors.activeEditor != Kdata::ExclusiveEditor::MERGE) {
        opened = false;
        return {};
    }
    const auto close = [&] {
        job.cancel();
        files.clear();
        opened = false;
        state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
    };
    if (!opened) {
        if (files.empty() && !pickFiles()) {
            close();
            return {};
        }
        DialogFrame::open(POPUP_ID);
        opened = true;
    }

    std::string result;
    if (job.update() && !job.outputPath().empty()) {
        result = job.outputPath();
        if (const std::vector<std::string>& skipped = job.skippedFiles(); !skipped.empty()) {
            std::string names;
            for (const std::string& path : skipped) names += (names.empty() ? "" : ", ") + FileDialogs::toUtf8(FileDialogs::fromUtf8(path).filename());
            state.documents.message = tr("Hizalanamayan kareler kullanılmadı: ") + names;
            state.documents.messageError = true;
            state.documents.messageUntil = ImGui::GetTime() + 10.0;
        } else if (job.wasReduced()) {
            state.documents.message = tr("Panorama ekran kartının belleğine sığması için küçültüldü.");
            state.documents.messageError = false;
            state.documents.messageUntil = ImGui::GetTime() + 10.0;
        }
    }

    if (!DialogFrame::begin(POPUP_ID, viewportId, DIALOG_WIDTH)) return result;
    const Kdata::MergeKind kind = state.editors.mergeKind;
    const bool panorama = kind == Kdata::MergeKind::PANORAMA;
    if (kind == Kdata::MergeKind::HDR) {
        DialogFrame::header(Icon::Exposure, tr("HDR birleştirme"), tr("Farklı pozlanmış karelerden hem gölgesi hem ışığı görünen tek görüntü."));
    } else if (panorama) {
        DialogFrame::header(Icon::Panel_Right, tr("Panorama"), tr("Yan yana ya da alt alta çekilmiş karelerden tek geniş görüntü."));
    } else {
        DialogFrame::header(Icon::Layer_Merge, tr("Odak birleştirme"), tr("Farklı yerlere odaklanmış karelerden her yeri net tek görüntü."));
    }
    const ThemePalette& palette = SircaTheme::palette();
    const bool running = job.isRunning();
    ImGui::BeginDisabled(running);
    renderFiles();
    if (DialogFrame::secondaryButton(tr("Kare ekle…"), ImVec2(110.0f, 28.0f))) pickFiles();
    ImGui::SameLine(0.0f, 16.0f);
    SircaWidgets::toggle(panorama ? tr("Boş kenarları kırp") : tr("Kareleri hizala"), &option);
    ImGui::SetItemTooltip("%s", panorama ? tr("Kapalıyken karelerin yetişmediği kenarlar saydam kalır.")
                                : kind == Kdata::MergeKind::HDR ? tr("Elde çekilen kareleri üst üste getirir.")
                                                                : tr("Elde çekilen ve odak değişince büyüyen kareleri üst üste getirir."));
    ImGui::EndDisabled();

    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    if (panorama) {
        ImGui::TextWrapped("%s", tr("En iyi sonuç için olduğunuz yerden makineyi çevirerek çekin; kareler birbirine en az beşte bir binsin."));
    } else if (kind == Kdata::MergeKind::HDR) {
        ImGui::TextWrapped("%s", tr("Hareket edenler tek kareden alınır; sonuç normal bir görüntüdür, ayrıca ton eşleme gerekmez."));
    }
    ImGui::TextWrapped("%s", tr("Karelerinize dokunulmaz. Sonuç ilk karenin yanına 16 bit PNG olarak kaydedilir ve yeni belge olarak açılır."));
    ImGui::PopStyleColor();
    if (running) ImGui::ProgressBar(job.progress(), ImVec2(-1.0f, 6.0f), "");
    if (!job.errorText().empty() && !running) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
        ImGui::TextWrapped("%s", job.errorText().c_str());
        ImGui::PopStyleColor();
    }

    const std::string info = std::to_string(files.size()) + tr(" kare");
    bool cancelled = false;
    if (DialogFrame::footer(info.c_str(), running ? tr("Birleştiriliyor…") : tr("Birleştir"), !running && files.size() >= 2, cancelled)) {
        job.start(kind, files, option);
    }
    if (cancelled || !result.empty()) {
        ImGui::CloseCurrentPopup();
        close();
    }
    DialogFrame::end();
    return result;
}

} // namespace Kui
