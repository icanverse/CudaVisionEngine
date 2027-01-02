#include "Layers/ModelDownloadCard.h"

#include "Dialogs/DialogFrame.h"
#include "Dialogs/SubjectDialog.h"
#include "Inference/ModelStore.h"
#include "Platform/Locale.h"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <chrono>
#include <exception>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float WIDTH = 300.0f;
constexpr float HEIGHT = 92.0f;
constexpr float MARGIN = 12.0f;
constexpr float ROUNDING = 14.0f;
constexpr float PADDING = 14.0f;
constexpr float CLOSE_SIDE = 22.0f;

} // namespace

ModelDownloadCard::~ModelDownloadCard() {
    progress.cancel = true;
    if (future.valid()) future.wait();
}

void ModelDownloadCard::start() {
    if (future.valid()) future.wait();      // vazgeçilen indirme hemen biter
    progress.received = 0;
    progress.total = 0;
    progress.cancel = false;
    error.clear();
    phase = Phase::DOWNLOADING;
    const Kinfer::ModelInfo& model = SubjectDialog::modelFor(action);
    future = std::async(std::launch::async, [this, &model]() -> std::string {
        std::string message;
        try {
            if (Kinfer::ModelStore::install(model, progress, message)) return {};
        } catch (const std::exception& exception) {
            message = exception.what();
        }
        return message.empty() ? tr("Model indirilemedi.") : message;
    });
}

void ModelDownloadCard::update(Kdata::WorkspaceStateData& state) {
    if (state.editors.modelDownloadRequested) {
        state.editors.modelDownloadRequested = false;
        if (phase != Phase::DOWNLOADING) {
            action = state.editors.subjectAction;
            start();
        }
    }
    if (phase == Phase::DOWNLOADING && future.valid() && future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        error = future.get();
        phase = error.empty() ? Phase::READY : Phase::FAILED;
    }
    state.editors.modelDownloading = phase == Phase::DOWNLOADING;
    state.editors.modelDownloadAction = action;
    state.editors.modelDownloadProgress = static_cast<float>(std::min(1.0, static_cast<double>(progress.received.load()) / static_cast<double>(SubjectDialog::modelFor(action).bytes)));
    // Fiziksel katman penceresi açıksa işi oradaki düğme başlatır.
    if (phase == Phase::READY && action == Kdata::SubjectAction::SCENE_DEPTH && state.editors.activeEditor == Kdata::ExclusiveEditor::ISO_DEPTH) phase = Phase::HIDDEN;
}

void ModelDownloadCard::render(Kdata::WorkspaceStateData& state, const ImVec2& areaMin, const ImVec2& areaMax) {
    update(state);
    if (phase == Phase::HIDDEN) return;

    const ThemePalette& palette = SircaTheme::palette();
    const float width = std::min(WIDTH, areaMax.x - areaMin.x - MARGIN * 2.0f);
    if (width < 160.0f) return;
    const ImVec2 min(areaMin.x + MARGIN, areaMax.y - MARGIN - HEIGHT);
    const ImVec2 max(min.x + width, min.y + HEIGHT);

    ImGui::SetCursorScreenPos(min);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(PADDING, 12.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 7.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 6.0f));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::BeginChild("ModelDownload", ImVec2(width, HEIGHT), ImGuiChildFlags_AlwaysUseWindowPadding,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    DialogFrame::drawBackdrop(ImGui::GetWindowDrawList(), min, max, ROUNDING);

    const Kinfer::ModelInfo& model = SubjectDialog::modelFor(action);
    ImGui::TextUnformatted(phase == Phase::DOWNLOADING ? tr("Model indiriliyor…") : phase == Phase::READY ? tr("Model hazır") : tr("Model indirilemedi."));

    SircaTheme::pushFont(FontRole::SMALL);
    if (phase == Phase::DOWNLOADING) {
        const double received = static_cast<double>(progress.received.load()), total = static_cast<double>(model.bytes);
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::Text("%.0f / %.0f MB", received / 1e6, total / 1e6);
        ImGui::PopStyleColor();
        ImGui::ProgressBar(static_cast<float>(std::min(1.0, received / total)), ImVec2(-1.0f, 6.0f), "");
    } else if (phase == Phase::READY) {
        ImGui::Dummy(ImVec2(0.0f, 0.0f));
        ImGui::BeginDisabled(state.editors.activeEditor != Kdata::ExclusiveEditor::NONE);       // açık düzenleyici kapanmasın
        ImGui::PushStyleColor(ImGuiCol_Button, palette.accent);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.accentHover);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, palette.accentActive);
        ImGui::PushStyleColor(ImGuiCol_Text, palette.onAccent);
        if (ImGui::Button(action == Kdata::SubjectAction::SCENE_DEPTH ? tr("Derinliği çıkar##ModelCard")
                          : action == Kdata::SubjectAction::SELECT    ? tr("Konuyu seç##ModelCard") : tr("Arka planı sil##ModelCard"))) {
            SubjectDialog::request(state, action);
        }
        ImGui::PopStyleColor(4);
        ImGui::EndDisabled();
        if (state.editors.activeEditor == Kdata::ExclusiveEditor::SUBJECT) phase = Phase::HIDDEN;   // buradan ya da menüden başladı
    } else {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
        ImGui::PushClipRect(ImGui::GetCursorScreenPos(), ImVec2(max.x - PADDING, max.y), true);
        ImGui::TextUnformatted(error.c_str());
        ImGui::PopClipRect();
        ImGui::PopStyleColor();
        ImGui::SetItemTooltip("%s", error.c_str());
        if (ImGui::Button(tr("Yeniden dene##ModelCard"))) start();
    }
    SircaTheme::popFont();

    // Sağ üstteki çarpı: indirirken vazgeçer, sonra kartı kapatır.
    const ImVec2 closeMin(max.x - CLOSE_SIDE - 8.0f, min.y + 8.0f);
    ImGui::SetCursorScreenPos(closeMin);
    if (ImGui::InvisibleButton("##ModelCardClose", ImVec2(CLOSE_SIDE, CLOSE_SIDE))) {
        progress.cancel = true;
        phase = Phase::HIDDEN;
        state.editors.modelDownloading = false;
    }
    const bool hovered = ImGui::IsItemHovered();
    ImGui::SetItemTooltip("%s", phase == Phase::DOWNLOADING ? tr("İndirmeden vazgeç") : tr("Kapat"));
    const ImVec2 center(closeMin.x + CLOSE_SIDE * 0.5f, closeMin.y + CLOSE_SIDE * 0.5f);
    const ImU32 cross = SircaTheme::u32(hovered ? palette.text : palette.textMuted);
    ImGui::GetWindowDrawList()->AddLine(ImVec2(center.x - 4.0f, center.y - 4.0f), ImVec2(center.x + 4.0f, center.y + 4.0f), cross, 1.5f);
    ImGui::GetWindowDrawList()->AddLine(ImVec2(center.x + 4.0f, center.y - 4.0f), ImVec2(center.x - 4.0f, center.y + 4.0f), cross, 1.5f);

    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(4);
}

} // namespace Kui
