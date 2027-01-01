#include "Dialogs/PrintDialog.h"

#include "Dialogs/DialogFrame.h"
#include "Persistence/FileDialogs.h"
#include "Platform/Locale.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DIALOG_WIDTH = 720.0f;
constexpr float PREVIEW_WIDTH = 290.0f;
constexpr float CONTENT_HEIGHT = 408.0f;
constexpr float LOW_DPI = 150.0f;           // altında baskı yumuşak görünür
constexpr int PER_SHEET[] = {1, 2, 4, 6};

// Sayfanın basılan boyutu (piksel). Kapalı sayfanın kırpması bilinmez, oranı küçük resminden alınır.
ImVec2 pageSize(const Kdata::WorkspaceStateData& state, int index) {
    const Kdata::PagesData& pages = state.pages;
    if (!pages.valid(index) || index == pages.activeIndex) {
        return ImVec2(std::max(state.project.projectWidth * state.crop.width(), 1.0f), std::max(state.project.projectHeight * state.crop.height(), 1.0f));
    }
    const Kdata::PageData& page = pages.pages[index];
    const float width = static_cast<float>(std::max(page.width, 1)), height = static_cast<float>(std::max(page.height, 1));
    return page.thumbWidth > 0 && page.thumbHeight > 0 ? ImVec2(width, width * page.thumbHeight / page.thumbWidth) : ImVec2(width, height);
}

float millimeters(float pixels, const Kdata::WorkspaceStateData& state) {
    return pixels * 25.4f / static_cast<float>(std::max(state.project.resolution, 1));
}

} // namespace

std::vector<int> PrintDialog::pages(const Kdata::WorkspaceStateData& state) const {
    if (!allPages || state.pages.count() <= 1) return {state.pages.activeIndex};
    std::vector<int> result(state.pages.count());
    for (int i = 0; i < state.pages.count(); ++i) result[i] = i;
    return result;
}

void PrintDialog::readPapers() {
    for (int i = 0; i < 2; ++i) papers[i] = printer != nullptr ? printer->paper(i == 1) : Kio::PrintPaper{};
}

bool PrintDialog::choosePrinter(const std::string& name) {
    if (printers.empty()) printers = Kio::Printer::list();
    printer = std::make_unique<Kio::Printer>(name);
    const auto found = std::find_if(printers.begin(), printers.end(), [&](const Kio::PrinterInfo& info) { return info.name == name; });
    printerAsksFile = found != printers.end() && found->asksFile;
    error = printer->isValid() ? "" : tr("Yazıcı açılamadı.");
    settings.copies = std::max(settings.copies, printer->chosenCopies());
    readPapers();
    return printer->isValid();
}

Kio::PrintSheet PrintDialog::plan(const Kdata::WorkspaceStateData& state) const {
    Kio::PrintSettings chosen = settings;
    if (pages(state).size() <= 1) chosen.perSheet = 1;
    const ImVec2 size = pageSize(state, pages(state).front());
    return Kio::PrintLayout::plan(papers[0], papers[1], chosen, size.x, size.y);
}

bool PrintDialog::start(Kdata::WorkspaceStateData& state, const std::string& outputUtf8) {
    if (printing || printer == nullptr) return false;
    sheet = plan(state);
    int copies = 1;
    error.clear();
    if (!printer->begin(state.project.name.empty() ? "Sırça" : state.project.name, outputUtf8, sheet.landscape, settings.copies, copies)) {
        error = printer->errorText();
        return false;
    }
    const std::vector<int> once = pages(state);
    queue.clear();
    for (int i = 0; i < copies; ++i) queue.insert(queue.end(), once.begin(), once.end());
    perCopy = once.size();
    next = 0;
    sheetOpen = false;
    printing = true;
    return true;
}

bool PrintDialog::step(Kdata::WorkspaceStateData& state, const PageSource& source) {
    if (!printing) return false;
    const auto stop = [&](const std::string& text) {
        error = text;
        printer->cancel();
        printing = false;
        return false;
    };
    std::vector<float> rgba;
    int width = 0, height = 0;
    Kdata::CropData crop;
    const int page = queue[next];
    if (!source(page, rgba, width, height, crop)) return stop(tr("Sayfa ") + std::to_string(page + 1) + tr(" üretilemedi."));

    const int cell = static_cast<int>(next % perCopy) % (sheet.columns * sheet.rows);
    if (!sheetOpen && !printer->beginSheet()) return stop(printer->errorText());
    sheetOpen = true;
    // Önizleme çözünürlüğünde üretilmiş olabilir: gerçek boyut belgeden hesaplanır.
    const Kdata::PagesData& all = state.pages;
    const bool stored = all.valid(page) && page != all.activeIndex && all.pages[page].width > 0;
    const float fullWidth = static_cast<float>(stored ? all.pages[page].width : state.project.projectWidth);
    const float fullHeight = static_cast<float>(stored ? all.pages[page].height : state.project.projectHeight);
    const Kio::PrintPlacement placement = Kio::PrintLayout::place(sheet, cell, settings.fit, millimeters(fullWidth * crop.width(), state),
                                                                  millimeters(fullHeight * crop.height(), state));
    if (!printer->draw(rgba, width, height, {crop.left, crop.top, crop.right, crop.bottom}, placement)) return stop(printer->errorText());

    ++next;
    const bool sheetFull = cell + 1 == sheet.columns * sheet.rows || next % perCopy == 0;
    if (sheetFull) {
        if (!printer->endSheet()) return stop(printer->errorText());
        sheetOpen = false;
    }
    if (next < queue.size()) return true;
    if (!printer->finish()) return stop(printer->errorText());
    printing = false;
    return false;
}

void PrintDialog::cancel() {
    if (printing && printer != nullptr) printer->cancel();
    printing = false;
}

void PrintDialog::renderPreview(const Kdata::WorkspaceStateData& state, const ImVec2& size) const {
    const ThemePalette& palette = SircaTheme::palette();
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::Dummy(size);
    const Kio::PrintSheet shown = printing ? sheet : plan(state);
    const float scale = std::min((size.x - 12.0f) / shown.paper.width, (size.y - 12.0f) / shown.paper.height);
    const ImVec2 corner(origin.x + (size.x - shown.paper.width * scale) * 0.5f, origin.y + (size.y - shown.paper.height * scale) * 0.5f);
    const auto at = [&](float x, float y) { return ImVec2(corner.x + x * scale, corner.y + y * scale); };
    drawList->AddRectFilled(ImVec2(corner.x + 3.0f, corner.y + 4.0f), ImVec2(corner.x + shown.paper.width * scale + 3.0f, corner.y + shown.paper.height * scale + 4.0f),
                            IM_COL32(0, 0, 0, 90), 3.0f);
    drawList->AddRectFilled(corner, at(shown.paper.width, shown.paper.height), IM_COL32(255, 255, 255, 255), 2.0f);

    const std::vector<int> order = pages(state);
    const int cells = shown.columns * shown.rows;
    const std::size_t first = printing ? next % std::max<std::size_t>(perCopy, 1) / cells * cells : 0;
    for (int cell = 0; cell < cells && first + cell < order.size(); ++cell) {
        const int index = order[first + cell];
        const bool active = index == state.pages.activeIndex;
        const ImVec2 pixels = pageSize(state, index);
        const Kio::PrintPlacement place = Kio::PrintLayout::place(shown, cell, settings.fit, millimeters(pixels.x, state), millimeters(pixels.y, state));
        const unsigned int texture = active ? state.project.proxyID : state.pages.pages[index].thumbnail;
        const ImVec2 from = at(place.x, place.y), to = at(place.x + place.width, place.y + place.height);
        if (texture == 0) {
            drawList->AddRect(from, to, IM_COL32(0, 0, 0, 60));
            continue;
        }
        const Kdata::CropData crop = active ? state.crop : Kdata::CropData{};
        const auto u = [&](float x) { return crop.left + x * crop.width(); };
        const auto v = [&](float y) { return 1.0f - (crop.top + y * crop.height()); };      // doku dikey çevrik
        drawList->AddImage((ImTextureID)(intptr_t)texture, from, to, ImVec2(u(place.left), v(place.top)), ImVec2(u(place.right), v(place.bottom)));
    }
    drawList->AddRect(corner, at(shown.paper.width, shown.paper.height), SircaTheme::u32(palette.border), 2.0f);
}

void PrintDialog::renderOptions(Kdata::WorkspaceStateData& state) {
    DialogFrame::fieldLabel(tr("Yazıcı"));
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::BeginCombo("##Printer", printer != nullptr ? printer->getName().c_str() : "")) {
        for (const Kio::PrinterInfo& info : printers) {
            const bool selected = printer != nullptr && printer->getName() == info.name;
            if (ImGui::Selectable(info.name.c_str(), selected) && !selected) choosePrinter(info.name);
        }
        ImGui::EndCombo();
    }
    const Kio::PrintSheet shown = plan(state);
    char text[160];
    std::snprintf(text, sizeof(text), tr("Kâğıt: %.0f × %.0f mm"), std::min(shown.paper.width, shown.paper.height), std::max(shown.paper.width, shown.paper.height));
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(text);
    ImGui::SameLine();
    const float buttonWidth = 168.0f;
    ImGui::SetCursorPosX(ImGui::GetContentRegionMax().x - buttonWidth);
    if (DialogFrame::secondaryButton(tr("Kâğıt ve yazıcı ayarı..."), ImVec2(buttonWidth, 28.0f)) && printer != nullptr && printer->openSettings()) {
        settings.copies = printer->chosenCopies();
        readPapers();
    }

    if (state.pages.presentation && state.pages.count() > 1) {
        DialogFrame::fieldLabel(tr("Sayfalar"));
        const char* scopes[] = {tr("Bu sayfa"), tr("Tüm sayfalar")};
        int scope = allPages ? 1 : 0;
        if (DialogFrame::segmented("##PrintScope", &scope, scopes, 2)) allPages = scope == 1;
        if (allPages) {
            DialogFrame::fieldLabel(tr("Kâğıt başına sayfa"));
            const char* counts[] = {"1", "2", "4", "6"};
            int chosen = static_cast<int>(std::find(std::begin(PER_SHEET), std::end(PER_SHEET), settings.perSheet) - std::begin(PER_SHEET)) % 4;
            if (DialogFrame::segmented("##PerSheet", &chosen, counts, 4)) settings.perSheet = PER_SHEET[chosen];
        }
    }

    DialogFrame::fieldLabel(tr("Boyut"));
    const char* fits[] = {tr("Sığdır"), tr("Doldur"), tr("Gerçek boyut")};
    int fit = static_cast<int>(settings.fit);
    if (DialogFrame::segmented("##PrintFit", &fit, fits, 3)) settings.fit = static_cast<Kio::PrintFit>(fit);
    DialogFrame::fieldLabel(tr("Kâğıdın yönü"));
    const char* directions[] = {tr("Otomatik"), tr("Dikey"), tr("Yatay")};
    int direction = static_cast<int>(settings.orientation);
    if (DialogFrame::segmented("##PrintDirection", &direction, directions, 3)) settings.orientation = static_cast<Kio::PrintOrientation>(direction);

    SircaWidgets::propertySlider(tr("Kenar boşluğu"), "##PrintMargin", &settings.margin, 0.0f, 40.0f, "%.0f mm");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(tr("Kopya"));
    ImGui::SameLine();
    ImGui::SetCursorPosX(ImGui::GetContentRegionMax().x - 110.0f);
    ImGui::SetNextItemWidth(110.0f);
    if (ImGui::InputInt("##Copies", &settings.copies)) settings.copies = std::clamp(settings.copies, 1, 99);
}

void PrintDialog::renderInfo(const Kdata::WorkspaceStateData& state) const {
    const ThemePalette& palette = SircaTheme::palette();
    const int index = pages(state).front();
    const ImVec2 pixels = pageSize(state, index);
    const Kio::PrintPlacement place = Kio::PrintLayout::place(plan(state), 0, settings.fit, millimeters(pixels.x, state), millimeters(pixels.y, state));
    const float dpi = pixels.x * (place.right - place.left) / std::max(place.width / 25.4f, 1e-3f);
    char text[256];
    std::snprintf(text, sizeof(text), tr("Basılacak boyut %.1f × %.1f cm, %.0f dpi"), place.width / 10.0f, place.height / 10.0f, dpi);
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
    const char* warning = !error.empty() ? error.c_str()
                          : place.clipped ? tr("Gerçek boyutta kâğıda sığmıyor; kenarları basılmaz.")
                          : dpi < LOW_DPI ? tr("Görüntü bu boyut için küçük; baskı yumuşak görünebilir.") : nullptr;
    if (warning == nullptr) return;
    ImGui::PushStyleColor(ImGuiCol_Text, error.empty() ? palette.accent : palette.danger);
    ImGui::TextWrapped("%s", warning);
    ImGui::PopStyleColor();
}

void PrintDialog::render(Kdata::WorkspaceStateData& state, ImGuiID viewportId, const PageSource& source) {
    if (state.editors.activeEditor != Kdata::ExclusiveEditor::PRINT) {
        if (opened) cancel();
        opened = false;
        return;
    }
    if (!opened) {
        printers = Kio::Printer::list();
        error.clear();
        const std::string wanted = printer != nullptr ? printer->getName() : std::string();
        const bool still = std::any_of(printers.begin(), printers.end(), [&](const Kio::PrinterInfo& info) { return info.name == wanted; });
        if (!still) {
            printer.reset();
            if (!printers.empty()) choosePrinter(printers.front().name);     // varsayılan yazıcı başta
        }
        DialogFrame::open(POPUP_ID);
        opened = true;
    }
    bool finished = false;
    if (printing && !step(state, source)) finished = error.empty();

    if (!DialogFrame::begin(POPUP_ID, viewportId, DIALOG_WIDTH)) return;
    DialogFrame::header(Icon::Print, tr("Yazdır"), tr("Görüntüyü ya da sunum sayfalarını kâğıda basar."));
    bool cancelled = false, confirmed = false;
    if (printers.empty()) {
        ImGui::TextWrapped("%s", tr("Bu bilgisayarda yazıcı bulunamadı. Windows Ayarlar › Bluetooth ve cihazlar › Yazıcılar bölümünden ekleyebilirsiniz."));
        DialogFrame::footer("", tr("Yazdır"), false, cancelled);
    } else {
        renderPreview(state, ImVec2(PREVIEW_WIDTH, CONTENT_HEIGHT));
        ImGui::SameLine(0.0f, 20.0f);
        ImGui::BeginGroup();
        ImGui::BeginDisabled(printing);
        ImGui::BeginChild("##PrintOptions", ImVec2(0.0f, CONTENT_HEIGHT));
        renderOptions(state);
        ImGui::EndChild();
        ImGui::EndDisabled();
        ImGui::EndGroup();
        renderInfo(state);
        const Kio::PrintSheet shown = plan(state);
        const int cells = shown.columns * shown.rows, count = static_cast<int>(pages(state).size());
        char info[96];
        if (printing) std::snprintf(info, sizeof(info), tr("%d / %d sayfa gönderildi"), static_cast<int>(next), static_cast<int>(queue.size()));
        else std::snprintf(info, sizeof(info), tr("%d kâğıt"), (count + cells - 1) / cells * settings.copies);
        confirmed = DialogFrame::footer(info, printing ? tr("Gönderiliyor…") : tr("Yazdır"), !printing && printer != nullptr && printer->isValid(), cancelled);
    }
    if (confirmed) {
        std::string output;
        bool ready = true;
        if (printerAsksFile) {
            const std::string name = FileDialogs::sanitizeFileName(state.project.name) + ".pdf";
            output = FileDialogs::saveFile(FileDialogs::toUtf8(FileDialogs::fromUtf8(state.editors.exportCtx.folder) / FileDialogs::fromUtf8(name)),
                                           tr("Çıktıyı kaydet"), "PDF", ".pdf");
            ready = !output.empty();
        }
        if (ready) start(state, output);
    }
    if (cancelled || finished) {
        if (finished) {
            state.documents.message = tr("Yazıcıya gönderildi: ") + printer->getName();
            state.documents.messageError = false;
            state.documents.messageUntil = ImGui::GetTime() + 5.0;
        }
        cancel();
        ImGui::CloseCurrentPopup();
        state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
    }
    DialogFrame::end();
}

} // namespace Kui
