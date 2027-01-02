#include "Dialogs/ExportDialog.h"
#include "Platform/Locale.h"

#include "Dialogs/DialogFrame.h"
#include "Layers/ToolboxIconButton.h"
#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"
#include "Plugins/PluginUi.h"
#include "Export/ImageExporter.h"
#include "Presentation/PresentationFeature.h"
#include "Render/TransitionRegistry.h"
#include "Theme/SircaTheme.h"
#include "Theme/SircaWidgets.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DIALOG_WIDTH = 600.0f;
constexpr float PREVIEW_WIDTH = 190.0f;
constexpr float SCALE_PRESETS[] = {0.25f, 0.5f, 1.0f, 2.0f};

std::string preferredFolder;   // Ayarlar › Konumlar

std::string defaultExportFolder(const Kdata::ProjectData& project) {
    std::error_code preferredError;
    if (!preferredFolder.empty() && std::filesystem::is_directory(FileDialogs::fromUtf8(preferredFolder), preferredError)) return preferredFolder;
#ifdef _WIN32
    const std::filesystem::path pictures = AppPaths::homeDirectory() / "Pictures";
    std::error_code error;
    if (std::filesystem::is_directory(pictures, error)) return FileDialogs::toUtf8(pictures);
#endif
    return FileDialogs::toUtf8(project.kvlcmDir.empty() ? FileDialogs::fromUtf8(AppPaths::defaultProjectsDirectory())
                                                        : FileDialogs::fromUtf8(project.kvlcmDir));
}

// Kırpma uygulanmış proje boyutu.
void baseSize(const Kdata::WorkspaceStateData& state, int& width, int& height) {
    width = std::max(1, static_cast<int>(std::lround(state.project.projectWidth * state.crop.width())));
    height = std::max(1, static_cast<int>(std::lround(state.project.projectHeight * state.crop.height())));
}

} // namespace

void ExportDialog::outputSize(const Kdata::WorkspaceStateData& state, int& width, int& height) {
    const Kdata::ExportContext& context = state.editors.exportCtx;
    if (context.customSize) {
        width = std::max(1, context.customWidth);
        height = std::max(1, context.customHeight);
        return;
    }
    baseSize(state, width, height);
    width = std::max(1, static_cast<int>(std::lround(width * context.scale)));
    height = std::max(1, static_cast<int>(std::lround(height * context.scale)));
}

std::string ExportDialog::outputPath(const Kdata::WorkspaceStateData& state, int pageNumber) {
    const Kdata::ExportContext& context = state.editors.exportCtx;
    std::string name = FileDialogs::sanitizeFileName(context.fileName);
    if (pageNumber > 0) {
        char suffix[16];
        std::snprintf(suffix, sizeof(suffix), "_%02d", pageNumber);
        name += suffix;
    }
    // Eklenti biçimi: uzantı eklentinin, tek dosya (sayfa eki yok).
    if (const Kplugin::UiItem* plugin = PluginUi::find(context.pluginFormat)) {
        const std::filesystem::path path = FileDialogs::fromUtf8(context.folder) /
                                           FileDialogs::fromUtf8(FileDialogs::sanitizeFileName(context.fileName) + "." + plugin->extension);
        return FileDialogs::toUtf8(path);
    }
    const std::filesystem::path path = FileDialogs::fromUtf8(context.folder) /
                                       FileDialogs::fromUtf8(name + Kio::ImageExporter::extension(context.format));
    return FileDialogs::toUtf8(path);
}

bool ExportDialog::exportsAllPages(const Kdata::WorkspaceStateData& state) {
    return state.editors.exportCtx.allPages && state.pages.count() > 1;
}

void ExportDialog::reportResult(bool success, const std::string& message) {
    lastSuccess = success;
    lastMessage = message;
}

void ExportDialog::close(Kdata::WorkspaceStateData& state) {
    if (ImGui::IsPopupOpen(POPUP_ID)) ImGui::CloseCurrentPopup();
    state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
    opened = false;
    lastMessage.clear();
}

void ExportDialog::setDefaultFolder(const std::string& folderUtf8) {
    preferredFolder = folderUtf8;
}

bool ExportDialog::render(Kdata::WorkspaceStateData& state, ImGuiID viewportId, unsigned int previewTexture,
                          int workingWidth, int workingHeight) {
    if (state.editors.activeEditor != Kdata::ExclusiveEditor::EXPORT_SETTINGS) {
        opened = false;
        return false;
    }

    Kdata::ExportContext& context = state.editors.exportCtx;
    if (!opened) {
        if (context.folder.empty()) context.folder = defaultExportFolder(state.project);
        context.fileName = state.project.name;
        if (context.customWidth <= 0) baseSize(state, context.customWidth, context.customHeight);
        std::snprintf(nameBuffer, sizeof(nameBuffer), "%s", context.fileName.c_str());
        lastMessage.clear();
        DialogFrame::open(POPUP_ID);
        opened = true;
    }

    if (!DialogFrame::begin(POPUP_ID, viewportId, DIALOG_WIDTH)) return false;
    const ThemePalette& palette = SircaTheme::palette();

    DialogFrame::header(Icon::Export, tr("Dışa aktar"), tr("Birleştirilmiş görüntü seçilen formatta dosyaya yazılır."));

    // ---------------------------------------------------------------- önizleme
    int baseWidth = 0, baseHeight = 0;
    baseSize(state, baseWidth, baseHeight);
    ImGui::BeginGroup();
    DialogFrame::preview(previewTexture, static_cast<float>(baseWidth) / baseHeight, ImVec2(PREVIEW_WIDTH, PREVIEW_WIDTH * 0.8f),
                         state.crop.left, state.crop.top, state.crop.right, state.crop.bottom);
    SircaTheme::pushFont(FontRole::SMALL);
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + PREVIEW_WIDTH);
    if (state.crop.isCropped()) ImGui::TextUnformatted(tr("Kırpma uygulanır."));
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    SircaTheme::popFont();
    ImGui::EndGroup();
    ImGui::SameLine(0.0f, 18.0f);

    // ---------------------------------------------------------------- ayarlar
    ImGui::BeginGroup();
    const float fieldWidth = ImGui::GetContentRegionAvail().x;

    // Format: üstte görsel, altta belge / sunum (seçili olmayan satırda seçim görünmez).
    DialogFrame::fieldLabel(tr("Görsel"));
    static const char* const imageFormats[] = {"PNG", "JPEG", "WebP", "TIFF", "BMP", "TGA"};
    static const Kdata::ExportFormat imageValues[] = {Kdata::ExportFormat::PNG, Kdata::ExportFormat::JPEG,
                                                      Kdata::ExportFormat::WEBP, Kdata::ExportFormat::TIFF,
                                                      Kdata::ExportFormat::BMP, Kdata::ExportFormat::TGA};
    constexpr int IMAGE_FORMATS = static_cast<int>(std::size(imageValues));
    static const char* const documentFormats[] = {"PDF", "PPTX", "ODP"};
    static const Kdata::ExportFormat documentValues[] = {Kdata::ExportFormat::PDF, Kdata::ExportFormat::PPTX,
                                                         Kdata::ExportFormat::ODP};
    // Eklenti biçimleri (DISA_AKTAR): seçiliyse yerleşik biçimler seçili görünmez.
    const std::vector<Kplugin::UiItem>& pluginFormats = PluginUi::visible(Kplugin::UiPoint::EXPORT);
    const Kplugin::UiItem* pluginFormat = PluginUi::find(context.pluginFormat);
    if (pluginFormat == nullptr) context.pluginFormat.clear();
    int imageFormat = -1;
    if (pluginFormat == nullptr) for (int i = 0; i < IMAGE_FORMATS; ++i) if (context.format == imageValues[i]) imageFormat = i;
    if (DialogFrame::segmented("##ExportImageFormat", &imageFormat, imageFormats, IMAGE_FORMATS, fieldWidth)) {
        context.format = imageValues[imageFormat];
        context.pluginFormat.clear();
        pluginFormat = nullptr;
    }
    DialogFrame::fieldLabel(tr("Belge ve sunum"));
    int documentFormat = -1;
    if (pluginFormat == nullptr) for (int i = 0; i < 3; ++i) if (context.format == documentValues[i]) documentFormat = i;
    if (DialogFrame::segmented("##ExportDocumentFormat", &documentFormat, documentFormats, 3, fieldWidth)) {
        context.format = documentValues[documentFormat];
        context.pluginFormat.clear();
        pluginFormat = nullptr;
    }
    if (!pluginFormats.empty()) {
        DialogFrame::fieldLabel(tr("Eklentiler"));
        std::vector<std::string> names;
        std::vector<const char*> labels;
        int selected = -1;
        for (std::size_t i = 0; i < pluginFormats.size(); ++i) {
            names.push_back(pluginFormats[i].displayName());
            if (pluginFormat != nullptr && pluginFormats[i].id == pluginFormat->id) selected = static_cast<int>(i);
        }
        for (const std::string& name : names) labels.push_back(name.c_str());
        if (DialogFrame::segmented("##ExportPluginFormat", &selected, labels.data(), static_cast<int>(labels.size()), fieldWidth)) {
            context.pluginFormat = pluginFormats[selected].id;
            pluginFormat = &pluginFormats[selected];
        }
    }
    const bool pluginSelected = pluginFormat != nullptr;
    if (pluginSelected) {
        // Eklenti kendi biçimini yazar: boyut / kalite seçenekleri ona aittir.
        SircaTheme::pushFont(FontRole::SMALL);
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + fieldWidth);
        ImGui::TextWrapped(tr("Dosyayı eklenti yazar; yalnızca seçilen dosyaya yazabilir."));
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
        SircaTheme::popFont();
    }
    if (!pluginSelected && Kio::ImageExporter::supportsHighBitDepth(context.format)) {
        DialogFrame::fieldLabel(tr("Bit derinliği"));
        static const char* const depths[] = {"8 bit", "16 bit"};
        int depth = context.bitDepth == 16 ? 1 : 0;
        if (DialogFrame::segmented("##ExportBitDepth", &depth, depths, 2, fieldWidth)) context.bitDepth = depth == 1 ? 16 : 8;
    }
    if (!pluginSelected && Kio::ImageExporter::supportsIcc(context.format)) {
        DialogFrame::fieldLabel(tr("Renk profili"));
        static const char* const profiles[] = {"sRGB", "Display P3", "Adobe RGB", "CMYK"};
        const bool printable = context.format == Kio::ExportFormat::TIFF;      // CMYK yalnızca TIFF'e yazılır
        int profile = std::clamp(context.outputProfile, 0, 3);
        if (profile == Kdata::ExportContext::CMYK && !printable) profile = 0;
        if (DialogFrame::segmented("##ExportProfile", &profile, profiles, printable ? 4 : 3, fieldWidth)) context.outputProfile = profile;
        if (profile == Kdata::ExportContext::CMYK) {
            SircaTheme::pushFont(FontRole::SMALL);
            ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + fieldWidth);
            ImGui::TextWrapped("%s", tr("Matbaa için. Profil: Görünüm › Baskı önizlemesi. Saydam yerler beyaz kâğıt olur."));
            ImGui::PopTextWrapPos();
            ImGui::PopStyleColor();
            SircaTheme::popFont();
        }
    }
    // Sayfalar: birden çok sayfa varsa hepsi tek seferde aktarılabilir.
    const int pageCount = state.pages.count();
    const bool allPages = exportsAllPages(state);
    if (pageCount > 1 && !pluginSelected) {
        char label[48];
        std::snprintf(label, sizeof(label), tr("Tüm sayfalar (%d)"), pageCount);
        SircaWidgets::toggle(label, &context.allPages);
    }
    const bool document = Kio::ImageExporter::isDocumentFormat(context.format);
    if (!pluginSelected) {
    const char* note = nullptr;
    char noteBuffer[384];
    if (context.format == Kdata::ExportFormat::PPTX || context.format == Kdata::ExportFormat::ODP) {
        const char* reader = context.format == Kdata::ExportFormat::PPTX ? tr("PowerPoint, Google Slaytlar ve Keynote açar.")
                                                                         : tr("LibreOffice Impress açar.");
        if (allPages) {
            std::snprintf(noteBuffer, sizeof(noteBuffer), tr("%d slaytlık sunum (slayt boyutu ilk sayfadan): %s"), pageCount, reader);
            const bool tools = PresentationFeature::available();
            // Geçişler: PowerPoint'te karşılığı olmayanlar Solma olur, eklentisi kurulu olmayanlar yazılmaz.
            int transitions = 0, replaced = 0, missing = 0;
            for (const Kdata::PageData& page : state.pages.pages) {
                if (!tools || page.transition.id.empty()) continue;
                ++transitions;
                const Krender::TransitionDefinition* definition = Krender::TransitionRegistry::find(page.transition.id);
                if (definition == nullptr) ++missing;
                else if (definition->powerPoint.empty()) ++replaced;
            }
            const auto moving = std::count_if(state.pages.pages.begin(), state.pages.pages.end(),
                                              [](const Kdata::PageData& page) { return page.motion.kind != Kdata::PageMotionKind::NONE; });
            const auto append = [&noteBuffer](const char* format, int count) {
                const std::size_t used = std::strlen(noteBuffer);
                std::snprintf(noteBuffer + used, sizeof(noteBuffer) - used, format, count);
            };
            if (!tools) {
                if (state.pages.presentation && PresentationFeature::hasData(state.pages)) {
                    const std::size_t used = std::strlen(noteBuffer);
                    std::snprintf(noteBuffer + used, sizeof(noteBuffer) - used,
                                  tr(" Sunum eklentisi kurulu olmadığı için müzik, sesler ve geçişler yazılmaz."));
                }
            } else if (context.format == Kdata::ExportFormat::ODP) {
                if (transitions > 0) append(tr(" Geçişler (%d) yalnızca PPTX'e yazılır."), transitions);
                if (moving > 0) append(tr(" %d hareketli fotoğraf durağan yazılır."), static_cast<int>(moving));
            } else {
                if (moving > 0) append(tr(" %d hareketli fotoğraf durağan yazılır."), static_cast<int>(moving));
                if (replaced > 0) append(tr(" PowerPoint'te karşılığı olmayan %d geçiş Solma olarak yazılır."), replaced);
                if (missing > 0) append(tr(" Eklentisi kurulu olmayan %d geçiş yazılmaz."), missing);
            }
        } else {
            std::snprintf(noteBuffer, sizeof(noteBuffer), tr("Tek slaytlık sunum: %s"), reader);
        }
        note = noteBuffer;
    } else if (allPages && document) {
        std::snprintf(noteBuffer, sizeof(noteBuffer), tr("%d sayfalık PDF; her sayfa kendi boyutunda."), pageCount);
        note = noteBuffer;
    } else if (allPages) {
        note = tr("Her sayfa ayrı dosyaya yazılır: ad_01, ad_02…");
    }
    if (note != nullptr) {
        SircaTheme::pushFont(FontRole::SMALL);
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + fieldWidth);
        ImGui::TextUnformatted(note);
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
        SircaTheme::popFont();
    }

    const bool webp = context.format == Kdata::ExportFormat::WEBP;
    if (webp) {
        DialogFrame::fieldLabel(tr("Sıkıştırma"));
        const char* const modes[] = {tr("Kayıplı"), tr("Kayıpsız")};
        int mode = context.lossless ? 1 : 0;
        if (DialogFrame::segmented("##ExportCompression", &mode, modes, 2, fieldWidth)) context.lossless = mode == 1;
    }
    const bool lossy = context.format == Kdata::ExportFormat::JPEG || context.format == Kdata::ExportFormat::PDF || (webp && !context.lossless);
    if (lossy) {
        DialogFrame::fieldLabel(tr("Kalite"));
        float quality = static_cast<float>(context.quality);
        ImGui::SetNextItemWidth(fieldWidth);
        if (SircaWidgets::slider("##ExportQuality", &quality, 1.0f, 100.0f, "%.0f", SircaWidgets::SliderOptions{false, 92.0f})) {
            context.quality = static_cast<int>(std::lround(quality));
        }
    }
    const bool inkOutput = context.format == Kio::ExportFormat::TIFF && context.outputProfile == Kdata::ExportContext::CMYK;
    if (Kio::ImageExporter::supportsTransparency(context.format)) {
        if (!inkOutput) SircaWidgets::toggle(tr("Şeffaflığı koru"), &context.keepTransparency);
    } else if (!lossy) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
        ImGui::TextUnformatted(tr("BMP şeffaflık taşımaz; beyaz zemine düzleştirilir."));
        ImGui::PopStyleColor();
    }

    // Boyut
    DialogFrame::fieldLabel(tr("Boyut"));
    const char* const scales[] = {tr("%25"), tr("%50"), tr("%100"), tr("%200"), tr("Özel")};
    int scaleIndex = 4;
    if (!context.customSize) {
        for (int i = 0; i < 4; ++i) {
            if (std::fabs(context.scale - SCALE_PRESETS[i]) < 1e-4f) scaleIndex = i;
        }
    }
    if (DialogFrame::segmented("##ExportScale", &scaleIndex, scales, 5, fieldWidth)) {
        if (scaleIndex < 4) {
            context.customSize = false;
            context.scale = SCALE_PRESETS[scaleIndex];
        } else {
            int width = 0, height = 0;
            outputSize(state, width, height);
            context.customSize = true;
            context.customWidth = width;
            context.customHeight = height;
        }
    }
    if (context.customSize) {
        const float lockWidth = 34.0f;
        const float inputWidth = (fieldWidth - lockWidth - ImGui::GetStyle().ItemSpacing.x * 2.0f) * 0.5f;
        const float aspect = static_cast<float>(baseWidth) / baseHeight;
        ImGui::SetNextItemWidth(inputWidth);
        if (ImGui::InputInt("##ExportWidth", &context.customWidth, 0, 0)) {
            context.customWidth = std::clamp(context.customWidth, 1, 30000);
            if (context.lockAspect) context.customHeight = std::max(1, static_cast<int>(std::lround(context.customWidth / aspect)));
        }
        ImGui::SameLine();
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2((lockWidth - 18.0f) * 0.5f, (ImGui::GetFrameHeight() - 18.0f) * 0.5f));
        if (ToolboxUI::toolButton("##ExportLock", context.lockAspect ? Icon::Link : Icon::Unlink, 18.0f, context.lockAspect,
                                  context.lockAspect ? tr("En-boy oranı kilitli") : tr("En-boy oranı serbest"))) {
            context.lockAspect = !context.lockAspect;
        }
        ImGui::PopStyleVar();
        ImGui::SameLine();
        ImGui::SetNextItemWidth(inputWidth);
        if (ImGui::InputInt("##ExportHeight", &context.customHeight, 0, 0)) {
            context.customHeight = std::clamp(context.customHeight, 1, 30000);
            if (context.lockAspect) context.customWidth = std::max(1, static_cast<int>(std::lround(context.customHeight * aspect)));
        }
    }
    }   // eklenti biçimi değilse

    int outputWidth = 0, outputHeight = 0;
    outputSize(state, outputWidth, outputHeight);
    const int workingCropWidth = std::max(1, static_cast<int>(std::lround(workingWidth * state.crop.width())));
    const int workingCropHeight = std::max(1, static_cast<int>(std::lround(workingHeight * state.crop.height())));
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + fieldWidth);
    if (outputWidth > workingCropWidth || outputHeight > workingCropHeight) {
        ImGui::Text(tr("Çalışma çözünürlüğü %d × %d; daha büyük çıktı büyütülerek üretilir."), workingCropWidth, workingCropHeight);
    }
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();

    // Dosya
    DialogFrame::fieldLabel(tr("Dosya adı"));
    const float extensionWidth = ImGui::CalcTextSize(".webp").x + 8.0f;
    ImGui::SetNextItemWidth(fieldWidth - extensionWidth);
    const bool enterPressed = ImGui::InputText("##ExportName", nameBuffer, sizeof(nameBuffer),
                                               ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
    context.fileName = nameBuffer;
    ImGui::SameLine(0.0f, 6.0f);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(palette.textMuted, "%s", pluginSelected ? ("." + pluginFormat->extension).c_str()
                                                                : Kio::ImageExporter::extension(context.format));

    DialogFrame::fieldLabel(tr("Klasör"));
    const float buttonWidth = 92.0f;
    const float pathWidth = fieldWidth - buttonWidth - ImGui::GetStyle().ItemSpacing.x;
    {
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImVec2 min = ImGui::GetCursorScreenPos();
        const float height = ImGui::GetFrameHeight();
        drawList->AddRectFilled(min, ImVec2(min.x + pathWidth, min.y + height), SircaTheme::u32(palette.frameBg), 8.0f);
        ImGui::PushClipRect(min, ImVec2(min.x + pathWidth - 8.0f, min.y + height), true);
        drawList->AddText(ImVec2(min.x + 10.0f, min.y + (height - ImGui::GetTextLineHeight()) * 0.5f),
                          SircaTheme::u32(palette.text), context.folder.c_str());
        ImGui::PopClipRect();
        ImGui::Dummy(ImVec2(pathWidth, height));
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", context.folder.c_str());
    }
    ImGui::SameLine();
    if (DialogFrame::secondaryButton(tr("Değiştir…##ExportFolder"), ImVec2(buttonWidth, ImGui::GetFrameHeight()))) {
        const std::string picked = FileDialogs::pickFolder(context.folder, tr("Dışa aktarma klasörünü seçin"));
        if (!picked.empty()) context.folder = picked;
    }
    ImGui::EndGroup();

    // ---------------------------------------------------------------- sonuç
    if (!lastMessage.empty()) {
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, lastSuccess ? palette.accent : palette.danger);
        ImGui::TextWrapped("%s", tr(lastMessage).c_str());
        ImGui::PopStyleColor();
        if (lastSuccess) {
            ImGui::SameLine();
            if (ImGui::SmallButton(tr("Klasörde göster"))) FileDialogs::revealInExplorer(lastPath);
        }
    }

    const bool valid = !context.fileName.empty() && !context.folder.empty();
    char info[64];
    if (pluginSelected) std::snprintf(info, sizeof(info), tr("Eklenti: %s"), pluginFormat->displayName().c_str());
    else if (allPages) std::snprintf(info, sizeof(info), tr("%d sayfa · %d × %d px"), pageCount, outputWidth, outputHeight);
    else std::snprintf(info, sizeof(info), "%d × %d px", outputWidth, outputHeight);
    bool cancelled = false;
    const bool confirmed = DialogFrame::footer(info, tr("Dışa aktar"), valid, cancelled, lastSuccess ? tr("Kapat") : tr("Vazgeç")) ||
                           (enterPressed && valid);
    DialogFrame::end();

    if (confirmed) lastPath = outputPath(state, allPages && !document ? 1 : 0);
    if (cancelled) close(state);
    return confirmed;
}

} // namespace Kui
