#include "Dialogs/ImportDialog.h"
#include "Platform/Locale.h"

#include "Dialogs/DialogFrame.h"
#include "Persistence/FileDialogs.h"
#include "TextureUtility/TextureUtility.h"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DIALOG_WIDTH = 540.0f;
constexpr float PREVIEW_WIDTH = 170.0f;
constexpr float PREVIEW_HEIGHT = 133.0f;
constexpr int PREVIEW_TEXTURE_SIDE = 360;
constexpr std::size_t LISTED_NAMES = 3;

std::string fileName(const std::string& pathUtf8) {
    return FileDialogs::toUtf8(FileDialogs::fromUtf8(pathUtf8).filename());
}

// Uzun adı sondan kısaltır (UTF-8 karakter ortasından bölmez).
std::string ellipsize(const std::string& text, float width) {
    if (ImGui::CalcTextSize(text.c_str()).x <= width) return text;
    std::string result = text;
    while (!result.empty() && ImGui::CalcTextSize((result + "…").c_str()).x > width) {
        while (!result.empty() && (static_cast<unsigned char>(result.back()) & 0xC0) == 0x80) result.pop_back();
        if (!result.empty()) result.pop_back();
    }
    return result + "…";
}

} // namespace

void ImportDialog::releasePreview() {
    if (previewTexture != 0) TextureUtility::deleteTexture(previewTexture);
    previewTexture = 0;
    previewWidth = 0;
    previewHeight = 0;
}

void ImportDialog::loadPreview(const std::string& path) {
    releasePreview();
    int width = 0, height = 0;
    unsigned char* pixels = TextureUtility::loadFittedPixels(path, PREVIEW_TEXTURE_SIDE, 4, width, height, previewWidth, previewHeight);
    if (pixels == nullptr) return;
    previewTexture = TextureUtility::createTextureFromPixels(pixels, width, height);
    std::free(pixels);
}

bool ImportDialog::pickFiles(Kdata::WorkspaceStateData& state) {
    std::vector<std::string> picked = FileDialogs::openFiles(state.project.imagePath, tr("Görsel içe aktar"), tr("Görseller"),
                                                             FileDialogs::imageExtensions());
    picked.erase(std::remove_if(picked.begin(), picked.end(),
                                [](const std::string& path) { return !FileDialogs::isSupportedImage(path); }),
                 picked.end());
    if (picked.empty()) return false;
    state.editors.importCtx.paths = std::move(picked);
    error.clear();
    loadPreview(state.editors.importCtx.paths.front());
    state.editors.importCtx.asSmartObject = previewWidth > state.project.projectWidth || previewHeight > state.project.projectHeight;
    return true;
}

void ImportDialog::close(Kdata::WorkspaceStateData& state) {
    if (ImGui::IsPopupOpen(POPUP_ID)) ImGui::CloseCurrentPopup();
    state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
    state.editors.importCtx.paths.clear();
    opened = false;
    error.clear();   // önizleme dokusu bu karede çizildi; sonraki karede bırakılır
}

bool ImportDialog::render(Kdata::WorkspaceStateData& state, ImGuiID viewportId) {
    if (state.editors.activeEditor != Kdata::ExclusiveEditor::IMPORT_DIALOG) {
        if (previewTexture != 0) releasePreview();
        opened = false;
        return false;
    }

    Kdata::ImportContext& context = state.editors.importCtx;
    if (!opened) {
        if (!pickFiles(state)) {
            state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
            return false;
        }
        DialogFrame::open(POPUP_ID);
        opened = true;
    }

    if (!DialogFrame::begin(POPUP_ID, viewportId, DIALOG_WIDTH)) return false;
    const ThemePalette& palette = SircaTheme::palette();
    const std::size_t count = context.paths.size();
    const bool several = count > 1;

    DialogFrame::header(Icon::Import, tr("İçe aktar"), several ? tr("Seçilen görseller belgeye nasıl eklensin?")
                                                           : tr("Görsel belgeye nasıl eklensin?"));

    const float aspect = previewHeight > 0 ? static_cast<float>(previewWidth) / previewHeight : 1.0f;
    DialogFrame::preview(previewTexture, aspect, ImVec2(PREVIEW_WIDTH, PREVIEW_HEIGHT));
    ImGui::SameLine(0.0f, 18.0f);

    ImGui::BeginGroup();
    const float fieldWidth = ImGui::GetContentRegionAvail().x;

    DialogFrame::fieldLabel(several ? tr("Dosyalar") : tr("Dosya"));
    for (std::size_t i = 0; i < std::min(count, LISTED_NAMES); ++i) {
        const std::string name = fileName(context.paths[i]);
        const std::string shown = ellipsize(name, fieldWidth);
        ImGui::TextUnformatted(shown.c_str());
        if (shown != name) ImGui::SetItemTooltip("%s", name.c_str());
    }
    if (count > LISTED_NAMES) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
        ImGui::Text(tr("ve %d dosya daha"), static_cast<int>(count - LISTED_NAMES));
        ImGui::PopStyleColor();
    }
    if (DialogFrame::secondaryButton(tr("Değiştir…"), ImVec2(92.0f, ImGui::GetFrameHeight()))) pickFiles(state);

    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    DialogFrame::fieldLabel(tr("Eklenecek yer"));
    const char* const targets[] = {tr("Katman"), tr("Yeni sayfa")};
    DialogFrame::segmented("##ImportTarget", &context.target, targets, 2, fieldWidth);
    if (context.target == Kdata::ImportContext::AS_LAYER) {
        ImGui::Checkbox(tr("Akıllı nesne olarak ekle"), &context.asSmartObject);
        ImGui::SetItemTooltip(tr("Görsel kendi boyutunda saklanır: küçültüp yeniden büyütünce bozulmaz, içeriği sonradan değiştirilebilir. Üstüne boyanamaz."));
    }

    std::string hint;
    if (context.target == Kdata::ImportContext::AS_LAYER) {
        hint = several ? tr("Her görsel, bu sayfada ayrı bir katman olur.") : tr("Görsel, bu sayfada yeni bir katman olur.");
        hint += tr(" Sayfadan büyükse sığacak kadar küçültülür.");
    } else {
        hint = several ? tr("Her görsel, bu sayfadan sonra ayrı bir sayfa olur.") : tr("Görsel, bu sayfadan sonra yeni bir sayfa olur.");
        if (!state.pages.presentation) hint += tr(" Belge sunuma çevrilir, sayfa şeridi açılır.");
    }
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + fieldWidth);
    ImGui::TextUnformatted(hint.c_str());
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    ImGui::EndGroup();

    if (!error.empty()) {
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
        ImGui::TextWrapped("%s", tr(error).c_str());
        ImGui::PopStyleColor();
    }

    std::string info;
    if (several) info = std::to_string(count) + tr(" görsel");
    else if (previewWidth > 0) info = std::to_string(previewWidth) + " × " + std::to_string(previewHeight) + " px";
    bool cancelled = false;
    const bool confirmed = DialogFrame::footer(info.c_str(), tr("İçe aktar"), !context.paths.empty(), cancelled);
    DialogFrame::end();

    if (cancelled) close(state);
    return confirmed;
}

} // namespace Kui
