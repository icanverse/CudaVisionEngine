#include "Dialogs/RecoveryDialog.h"
#include "Platform/Locale.h"

#include "Dialogs/DialogFrame.h"
#include "TextureUtility/TextureUtility.h"
#include "Theme/SircaTheme.h"

#include <ctime>
#include <string>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DIALOG_WIDTH = 560.0f;
constexpr float PREVIEW_WIDTH = 170.0f;
constexpr float PREVIEW_HEIGHT = 133.0f;

std::string dateText(long long seconds) {
    const std::time_t time = static_cast<std::time_t>(seconds);
    std::tm local{};
#ifdef _WIN32
    if (localtime_s(&local, &time) != 0) return "";
#else
    if (localtime_r(&time, &local) == nullptr) return "";
#endif
    char text[32];
    std::strftime(text, sizeof(text), "%d.%m.%Y %H:%M", &local);
    return text;
}

} // namespace

void RecoveryDialog::release() {
    if (previewTexture != 0) TextureUtility::deleteTexture(previewTexture);
    previewTexture = 0;
}

void RecoveryDialog::open(const RecoveryStore::Entry& entry) {
    release();
    current = entry;
    shown = true;
    openRequested = true;
    discardAsked = false;

    Kdata::PagesData pages;
    ProjectStore::loadPages(entry.stored, pages);
    pageCount = pages.count();
    if (pages.valid(pages.activeIndex)) {
        int width = 0, height = 0;
        const std::vector<unsigned char> pixels =
            ProjectStore::loadPreview(ProjectStore::pageFolder(entry.stored, pages.pages[pages.activeIndex].id), width, height);
        if (!pixels.empty() && height > 0) {
            previewTexture = TextureUtility::createTextureFromPixels(pixels.data(), width, height);
            previewAspect = static_cast<float>(width) / height;
        }
    }
}

RecoveryDialog::Choice RecoveryDialog::render(ImGuiID viewportId) {
    if (!shown) {
        if (previewTexture != 0) release();   // son çizildiği karede bırakılmaz
        return Choice::NONE;
    }
    if (openRequested) {
        DialogFrame::open(POPUP_ID);
        openRequested = false;
    }
    if (!DialogFrame::begin(POPUP_ID, viewportId, DIALOG_WIDTH)) return Choice::NONE;
    const ThemePalette& palette = SircaTheme::palette();

    DialogFrame::header(Icon::Recently, tr("Kaydedilmemiş çalışma bulundu"), tr("Sırça geçen sefer beklenmedik biçimde kapandı."));

    if (previewTexture != 0) {
        DialogFrame::preview(previewTexture, previewAspect, ImVec2(PREVIEW_WIDTH, PREVIEW_HEIGHT));
        ImGui::SameLine(0.0f, 18.0f);
    }
    ImGui::BeginGroup();
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x);
    DialogFrame::fieldLabel(tr("Proje"));
    ImGui::TextUnformatted(current.project.name.c_str());
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    DialogFrame::fieldLabel(tr("Kurtarılan hâl"));
    std::string saved = dateText(current.savedAt);
    if (pageCount > 1) saved += " · " + std::to_string(pageCount) + tr(" sayfa");
    ImGui::TextUnformatted(saved.c_str());
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    DialogFrame::fieldLabel(tr("Projenin son kaydı"));
    ImGui::TextUnformatted(current.projectSavedAt > 0 ? dateText(current.projectSavedAt).c_str() : tr("Henüz kaydedilmemiş"));
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();

    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::TextWrapped(tr("Kurtarılan hâli açmak projenin kaydını hemen değiştirmez. Kaydettiğinizde ya da çalışma alanını "
                       "kapattığınızda son kaydın yerine geçer; ikisini de saklamak için Farklı kaydet'i kullanın."));
    ImGui::PopStyleColor();

    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    Choice choice = Choice::NONE;
    if (!discardAsked) {
        if (DialogFrame::secondaryButton(tr("Kurtarılan hâli sil…"), ImVec2(170.0f, 30.0f))) discardAsked = true;
    } else {
        if (DialogFrame::dangerButton(tr("Kalıcı olarak sil"), ImVec2(170.0f, 30.0f))) choice = Choice::DISCARD;
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::TextUnformatted(tr("Geri alınamaz; proje son kaydıyla kalır."));
        ImGui::PopStyleColor();
    }

    bool cancelled = false;
    if (DialogFrame::footer("", tr("Kurtarılanı aç"), true, cancelled, tr("Daha sonra"))) choice = Choice::OPEN;
    else if (cancelled) choice = Choice::LATER;

    if (choice != Choice::NONE) {
        ImGui::CloseCurrentPopup();
        shown = false;
    }
    DialogFrame::end();
    return choice;
}

} // namespace Kui
