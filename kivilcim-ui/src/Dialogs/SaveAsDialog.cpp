#include "Dialogs/SaveAsDialog.h"
#include "Platform/Locale.h"

#include "Dialogs/DialogFrame.h"
#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include <cstdio>
#include <string>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DIALOG_WIDTH = 560.0f;
constexpr float PREVIEW_SIDE = 170.0f;

// Uzun yolu baştan kısaltır ("…\Belgeler\Projeler").
std::string ellipsizeFront(const std::string& text, float width) {
    if (ImGui::CalcTextSize(text.c_str()).x <= width) return text;
    std::string result = text;
    while (result.size() > 4 && ImGui::CalcTextSize(("…" + result).c_str()).x > width) {
        result.erase(0, 1);
        while (!result.empty() && (static_cast<unsigned char>(result[0]) & 0xC0) == 0x80) result.erase(0, 1);   // UTF-8 ortası
    }
    return "…" + result;
}

} // namespace

void SaveAsDialog::close(Kdata::WorkspaceStateData& state) {
    if (ImGui::IsPopupOpen(POPUP_ID)) ImGui::CloseCurrentPopup();
    state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
    opened = false;
    error.clear();
}

bool SaveAsDialog::render(Kdata::WorkspaceStateData& state, ImGuiID viewportId, unsigned int previewTexture) {
    if (state.editors.activeEditor != Kdata::ExclusiveEditor::SAVE_AS_DIALOG) {
        opened = false;
        return false;
    }

    Kdata::SaveAsContext& context = state.editors.saveAsCtx;
    if (!opened) {
        // Varsayılanlar: "<ad> kopyası", projenin bulunduğu klasör.
        context.name = state.project.name + tr(" kopyası");
        context.folder = FileDialogs::toUtf8(state.project.kvlcmDir.empty()
                                                 ? FileDialogs::fromUtf8(AppPaths::defaultProjectsDirectory())
                                                 : FileDialogs::fromUtf8(state.project.kvlcmDir));
        std::snprintf(nameBuffer, sizeof(nameBuffer), "%s", context.name.c_str());
        error.clear();
        DialogFrame::open(POPUP_ID);
        opened = true;
    }

    bool confirmed = false;
    if (!DialogFrame::begin(POPUP_ID, viewportId, DIALOG_WIDTH)) {
        return false;
    }
    const ThemePalette& palette = SircaTheme::palette();

    DialogFrame::header(Icon::Oversave, tr("Farklı kaydet"), tr("Projenin bir kopyası oluşturulur ve kütüphaneye eklenir."));

    // Sol: önizleme, sağ: alanlar
    const float aspect = state.project.projectHeight > 0
                             ? static_cast<float>(state.project.projectWidth) / state.project.projectHeight
                             : 1.0f;
    DialogFrame::preview(previewTexture, aspect, ImVec2(PREVIEW_SIDE, PREVIEW_SIDE * 0.78f));
    ImGui::SameLine(0.0f, 18.0f);

    ImGui::BeginGroup();
    const float fieldWidth = ImGui::GetContentRegionAvail().x;

    DialogFrame::fieldLabel(tr("Proje adı"));
    ImGui::SetNextItemWidth(fieldWidth);
    if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
    const bool enterPressed = ImGui::InputText("##SaveAsName", nameBuffer, sizeof(nameBuffer),
                                               ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
    context.name = nameBuffer;

    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    DialogFrame::fieldLabel(tr("Konum"));
    const float buttonWidth = 92.0f;
    const float pathWidth = fieldWidth - buttonWidth - ImGui::GetStyle().ItemSpacing.x;
    {
        // Salt okunur yol kutusu
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImVec2 min = ImGui::GetCursorScreenPos();
        const float height = ImGui::GetFrameHeight();
        drawList->AddRectFilled(min, ImVec2(min.x + pathWidth, min.y + height), SircaTheme::u32(palette.frameBg), 8.0f);
        const std::string shown = ellipsizeFront(context.folder, pathWidth - 20.0f);
        drawList->AddText(ImVec2(min.x + 10.0f, min.y + (height - ImGui::GetTextLineHeight()) * 0.5f),
                          SircaTheme::u32(palette.text), shown.c_str());
        ImGui::Dummy(ImVec2(pathWidth, height));
        if (ImGui::IsItemHovered() && shown != context.folder) ImGui::SetTooltip("%s", context.folder.c_str());
    }
    ImGui::SameLine();
    if (DialogFrame::secondaryButton(tr("Değiştir…"), ImVec2(buttonWidth, ImGui::GetFrameHeight()))) {
        const std::string picked = FileDialogs::pickFolder(context.folder, tr("Kayıt klasörünü seçin"));
        if (!picked.empty()) context.folder = picked;
    }

    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    SircaWidgets::toggle(tr("Kopyayla çalışmaya devam et"), &context.continueWithCopy);
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + fieldWidth);
    ImGui::TextUnformatted(context.continueWithCopy
                               ? tr("Çalışma alanı kopyaya geçer; özgün proje olduğu gibi kalır.")
                               : tr("Kopya kaydedilir; çalışma alanında özgün proje açık kalır."));
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    ImGui::EndGroup();

    if (!error.empty()) {
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
        ImGui::TextWrapped("%s", tr(error).c_str());
        ImGui::PopStyleColor();
    }

    const bool valid = !context.name.empty() && !context.folder.empty();
    bool cancelled = false;
    const std::string info = state.project.projectWidth > 0
                                 ? std::to_string(state.project.projectWidth) + " × " +
                                       std::to_string(state.project.projectHeight) + " px"
                                 : std::string();
    confirmed = DialogFrame::footer(info.c_str(), tr("Kaydet"), valid, cancelled) || (enterPressed && valid);
    DialogFrame::end();

    if (cancelled) close(state);
    return confirmed;
}

} // namespace Kui
