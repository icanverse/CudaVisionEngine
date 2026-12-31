#include "Dialogs/FoundProjectsDialog.h"
#include "Platform/Locale.h"

#include "Dialogs/DialogFrame.h"
#include "Persistence/ProjectStore.h"
#include "TextureUtility/TextureUtility.h"
#include "Theme/SircaTheme.h"
#include "imgui_internal.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DIALOG_WIDTH = 600.0f;
constexpr float ROW_HEIGHT = 58.0f;
constexpr float ROW_GAP = 6.0f;
constexpr int VISIBLE_ROWS = 5;
constexpr ImVec2 PREVIEW_SIZE(84.0f, 50.0f);

} // namespace

void FoundProjectsDialog::release() {
    for (Row& row : rows) {
        if (row.texture != 0) TextureUtility::deleteTexture(row.texture);
    }
    rows.clear();
}

void FoundProjectsDialog::open(std::vector<FoundProject> projects) {
    release();
    for (FoundProject& found : projects) {
        Row row;
        row.selected = !found.dismissed;
        row.found = std::move(found);
        rows.push_back(std::move(row));
    }
    shown = !rows.empty();
    openRequested = shown;
}

std::vector<FoundProject> FoundProjectsDialog::chosen(bool selected) const {
    std::vector<FoundProject> result;
    for (const Row& row : rows) {
        if (row.selected == selected) result.push_back(row.found);
    }
    return result;
}

void FoundProjectsDialog::readPreview(Row& row) {
    row.previewRead = true;
    int width = 0, height = 0;
    const std::vector<unsigned char> pixels = ProjectStore::loadPreview(row.found.previewFolder, width, height);
    if (pixels.empty() || height <= 0) return;
    row.texture = TextureUtility::createTextureFromPixels(pixels.data(), width, height);
    row.aspect = static_cast<float>(width) / static_cast<float>(height);
}

void FoundProjectsDialog::renderRow(Row& row, bool& previewReadThisFrame) {
    const ThemePalette& palette = SircaTheme::palette();
    const ImVec2 min = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const ImVec2 max(min.x + width, min.y + ROW_HEIGHT);
    if (!ImGui::IsRectVisible(min, max)) {
        ImGui::Dummy(ImVec2(width, ROW_HEIGHT));
        return;
    }
    const bool hovered = ImGui::IsWindowHovered() && ImGui::IsMouseHoveringRect(min, max);

    // Küçük resimler karede bir tane okunur; pencere açılırken takılmaz.
    if (!row.previewRead && !previewReadThisFrame) {
        readPreview(row);
        previewReadThisFrame = true;
    }

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(min, max, ImGui::GetColorU32(SircaTheme::withAlpha(palette.text, hovered ? 0.09f : 0.04f)), 8.0f);
    const ImVec2 box(min.x + 14.0f, min.y + (ROW_HEIGHT - 18.0f) * 0.5f);
    const ImVec2 boxEnd(box.x + 18.0f, box.y + 18.0f);
    if (row.selected) {
        drawList->AddRectFilled(box, boxEnd, ImGui::GetColorU32(palette.accent), 4.0f);
        ImGui::RenderCheckMark(drawList, ImVec2(box.x + 4.0f, box.y + 4.0f), IM_COL32_WHITE, 10.0f);
    } else {
        drawList->AddRect(box, boxEnd, ImGui::GetColorU32(SircaTheme::withAlpha(palette.text, 0.35f)), 4.0f);
    }

    const ImVec2 previewMin(box.x + 32.0f, min.y + (ROW_HEIGHT - PREVIEW_SIZE.y) * 0.5f);
    ImGui::SetCursorScreenPos(previewMin);
    if (row.texture != 0) {
        DialogFrame::preview(row.texture, row.aspect, PREVIEW_SIZE);
    } else {
        drawList->AddRect(previewMin, ImVec2(previewMin.x + PREVIEW_SIZE.x, previewMin.y + PREVIEW_SIZE.y),
                          ImGui::GetColorU32(SircaTheme::withAlpha(palette.text, 0.12f)), 8.0f);
    }

    const float textX = box.x + 32.0f + PREVIEW_SIZE.x + 14.0f;
    const Kdata::ProjectData& project = row.found.project;
    ImGui::RenderTextEllipsis(drawList, ImVec2(textX, min.y + 11.0f), ImVec2(max.x - 12.0f, max.y), max.x - 12.0f,
                              project.name.c_str(), nullptr, nullptr);
    std::string detail = DialogFrame::dateText(row.found.savedAt) + " · " + std::to_string(project.projectWidth) + "×" +
                         std::to_string(project.projectHeight);
    if (project.pageCount > 1) detail += " · " + std::to_string(project.pageCount) + tr(" sayfa");
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::RenderTextEllipsis(drawList, ImVec2(textX, min.y + 31.0f), ImVec2(max.x - 12.0f, max.y), max.x - 12.0f,
                              detail.c_str(), nullptr, nullptr);
    ImGui::PopStyleColor();

    // Satırın tamamı tıklanır; kutu görünüşü taşır.
    ImGui::SetCursorScreenPos(min);
    if (ImGui::InvisibleButton("##Row", ImVec2(width, ROW_HEIGHT))) row.selected = !row.selected;
}

FoundProjectsDialog::Choice FoundProjectsDialog::render(ImGuiID viewportId) {
    if (!shown) {
        if (!rows.empty()) release();   // son çizildiği karede bırakılmaz
        return Choice::NONE;
    }
    if (openRequested) {
        DialogFrame::open(POPUP_ID);
        openRequested = false;
    }
    if (!DialogFrame::begin(POPUP_ID, viewportId, DIALOG_WIDTH)) return Choice::NONE;

    DialogFrame::header(Icon::Recently, tr("Eski projelerin bulundu"),
                        tr("Bu projeler bilgisayarında duruyor ama listede yok. Eklensin mi?"));

    const int count = static_cast<int>(rows.size());
    int selected = static_cast<int>(std::count_if(rows.begin(), rows.end(), [](const Row& row) { return row.selected; }));
    if (count > 1) {
        const bool all = selected == count;
        if (DialogFrame::secondaryButton(all ? tr("Hiçbirini seçme") : tr("Tümünü seç"), ImVec2(150.0f, 28.0f))) {
            for (Row& row : rows) row.selected = !all;
        }
    }

    const float listHeight = static_cast<float>(std::min(count, VISIBLE_ROWS)) * (ROW_HEIGHT + ROW_GAP) - ROW_GAP;
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, ROW_GAP));
    ImGui::BeginChild("##FoundList", ImVec2(0.0f, listHeight), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    bool previewReadThisFrame = false;
    for (int i = 0; i < count; ++i) {
        ImGui::PushID(i);
        renderRow(rows[i], previewReadThisFrame);
        ImGui::PopID();
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();

    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    ImGui::TextWrapped("%s", tr("Seçmediklerinin dosyaları silinmez ve bir daha sorulmaz. "
                                "Sonradan eklemek için kütüphanede çöp kutusunu açıp \"Listede olmayanları bul\"a bas."));
    ImGui::PopStyleColor();

    selected = static_cast<int>(std::count_if(rows.begin(), rows.end(), [](const Row& row) { return row.selected; }));
    char info[64];
    std::snprintf(info, sizeof(info), tr("%d / %d seçili"), selected, count);
    Choice choice = Choice::NONE;
    bool cancelled = false;
    if (DialogFrame::footer(info, selected > 0 ? tr("Listeye ekle") : tr("Hiçbirini ekleme"), true, cancelled, tr("Daha sonra"))) {
        choice = Choice::CONFIRM;
    } else if (cancelled) {
        choice = Choice::LATER;
    }
    if (choice != Choice::NONE) {
        ImGui::CloseCurrentPopup();
        shown = false;
    }
    DialogFrame::end();
    return choice;
}

} // namespace Kui
